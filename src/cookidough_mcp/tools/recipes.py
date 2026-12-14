"""Recipe tools: lookup, custom-recipe lifecycle, and web import.

Combines public catalogue recipes (``get_recipe_details``) with the full
custom-recipe workflow (``generate`` → ``validate`` → ``upload``, plus list /
delete and the recipe-scrapers-backed ``import_web_recipe``). All tools in
this module live under the "Recipes" section in the README's tool reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ..constants import DEFAULT_DEVICE_MODELS, MAX_RECIPE_DETAILS_PER_CALL, DeviceModel
from ..context import AppContext, ToolContext, get_context
from ..editor_format import strip_step_list_marker
from ..editor_rules import editor_variant
from ..errors import QualityGateError
from ..mode_catalog import available_modes
from ..models import (
    AvailableModes,
    CustomRecipeDetails,
    CustomRecipeDraft,
    CustomRecipeImageResult,
    CustomRecipeSummary,
    QualityReport,
    RecipeDetailsResult,
    RecipeStep,
    StepUpdateResult,
    UploadResult,
    WebImportResult,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    async def get_recipe_details(
        ctx: ToolContext,
        recipe_ids: Annotated[
            list[Annotated[str, Field(min_length=1)]],
            Field(min_length=1, max_length=MAX_RECIPE_DETAILS_PER_CALL),
        ],
        include_interactions: bool = False,
        include_images: bool = False,
    ) -> list[RecipeDetailsResult]:
        """Fetch full details of one or more catalogue recipes by ID.

        Pass every recipe you need in one call. Each entry carries either
        ``details`` or an ``error`` (e.g. unknown ID), so one missing recipe
        does not fail the others.

        ``instructions`` holds the cooking steps in their original groups
        (dough, filling, ...) as plain text, with the appliance icons spelled
        out ("30 sec/sens inverse/vitesse 5").

        With ``include_interactions=true`` each recipe also carries the
        user's own rating, the community rating and the personal note.
        With ``include_images=true`` it lists every photo of the recipe
        (``images``, each in square/portrait/landscape variants). Both
        flags cost extra upstream calls — request them only when needed.
        """
        return await get_context(ctx).session.get_recipe_details_batch(
            recipe_ids,
            include_interactions=include_interactions,
            include_images=include_images,
        )

    @mcp.tool()
    async def get_custom_recipe_details(ctx: ToolContext, recipe_id: str) -> CustomRecipeDetails:
        """Fetch full details of the authenticated user's custom recipe by its ID.

        Steps come back as plain text in upload-ready notation (reverse/soft
        icons spelled out, mode glyphs stripped). Includes ``hints`` and
        ``tools`` so a fetch-edit-resubmit cycle preserves every field.
        """
        return await get_context(ctx).session.get_custom_recipe_details(recipe_id)

    @mcp.tool()
    async def get_thermomix_modes(
        ctx: ToolContext, tools: list[DeviceModel] | None = None
    ) -> AvailableModes:
        """List the appliance modes usable in a recipe and how to write them in step text.

        Read live from the platform's recipe editor, so added or removed modes show
        up. ``tools`` are the recipe's device generations (default: all three); with
        'TM7' the TM7 editor rules apply. Normal settings such as
        '3 Min./120°C/Stufe 1' always work in addition.
        """
        catalog = await get_context(ctx).session.get_mode_catalog()
        return available_modes(catalog, editor_variant(tools or DEFAULT_DEVICE_MODELS))

    @mcp.tool()
    async def generate_recipe_structure(
        ctx: ToolContext,
        name: str,
        ingredients: list[str],
        steps: list[str | RecipeStep],
        servings: int = 4,
        prep_minutes: int = 30,
        total_minutes: int = 60,
        tools: list[DeviceModel] | None = None,
        hints: list[str] | None = None,
    ) -> CustomRecipeDraft:
        """Build a validated custom-recipe draft ready for quality check and upload.

        ``tools`` lists the device generations the recipe is compatible with —
        allowed values are ``"TM5"``, ``"TM6"``, ``"TM7"`` and nothing else.
        It is NOT a list of bowl accessories (Mixtopf, Spatel, Varoma,
        Schmetterling, ...). As soon as ``"TM7"`` is included, TM7 editor rules
        apply (``browning`` and ``steaming`` available; Varoma is ``steaming``).
        Without ``"TM7"``, TM6 editor rules apply (Varoma is a TTS temperature;
        ``dough``, ``turbo``, ``blend``, ``warm_up`` and ``rice_cooker`` are all
        available in both editors). Default: all three.

        Each step may be either a plain string or a ``RecipeStep`` carrying
        explicit ``annotations``. Leading list markers (``1.``, ``-``) on plain
        step strings are stripped automatically.

        Plain strings are rewritten on upload into Cookidoo's canonical editor
        format with icon glyphs and inferred annotations for ``TTS`` (incl.
        ``Sanftrührstufe`` / ``Stufe Sanftrühren`` / ``Stufe sanft`` /
        ``Linkslauf``), ``INGREDIENT`` (verbatim lines preferred, head-noun
        fallback) and all seven ``MODE`` variants (``Teig kneten/2 Min.``,
        ``Turbo/1 Sek.``, ``Pürieren/1 Min./Stufe 8``, ``Erwärmen/65°C/Stufe 1``,
        ``[Reis kochen]``, ``Dampfgaren/20 Min./Stufe 1/im Varoma``,
        ``Anbraten/10 Min./160°C/Leicht``). Call ``validate_recipe_quality``
        afterwards to preview every detected setting, mode, ingredient link
        and warning before uploading.
        """
        del ctx  # required-but-unused MCP tool argument
        cleaned_steps: list[str | RecipeStep] = [
            strip_step_list_marker(step) if isinstance(step, str) else step for step in steps
        ]
        payload: dict[str, Any] = {
            "name": name,
            "ingredients": ingredients,
            "steps": cleaned_steps,
            "servings": servings,
            "prep_minutes": prep_minutes,
            "total_minutes": total_minutes,
            "hints": hints or [],
        }
        if tools is not None:
            payload["tools"] = tools
        return CustomRecipeDraft.model_validate(payload)

    @mcp.tool()
    async def validate_recipe_quality(ctx: ToolContext, draft: CustomRecipeDraft) -> QualityReport:
        """Score a draft against the quality bar and preview all detected annotations.

        Uses the live mode catalog (falling back to the built-in snapshot) so
        the returned ``annotations_preview`` shows the exact guided-cooking
        settings, modes, linked/unlinked ingredients and warnings that upload
        will produce.
        """
        app = get_context(ctx)
        catalog = await app.session.get_mode_catalog()
        return app.scorer.score(draft, catalog=catalog)

    @mcp.tool()
    async def upload_custom_recipe(
        ctx: ToolContext,
        draft: CustomRecipeDraft,
        force: bool = False,
        recipe_id: str | None = None,
    ) -> UploadResult:
        """Upload a custom recipe; refuses when below the configured quality bar.

        Pass ``force=true`` only when the user has explicitly accepted a
        sub-threshold upload. Failed uploads are rolled back automatically.

        Pass ``recipe_id`` to overwrite an existing custom recipe instead of
        creating a new one. The draft is the COMPLETE desired state (full
        replace): fetch the current recipe via ``get_custom_recipe_details``,
        edit, and resubmit. To replace ONLY the steps while leaving ingredients,
        times, hints and image untouched, use ``update_custom_recipe_steps``.

        Plain-text steps are converted into Cookidoo's canonical editor format
        (with Thermomix icon glyphs and TTS/MODE/INGREDIENT annotations) on
        upload; explicit ``RecipeStep.annotations`` are forwarded verbatim.
        """
        app = get_context(ctx)
        catalog = await app.session.get_mode_catalog()
        report = app.scorer.score(draft, catalog=catalog)
        if not report.meets_bar and not force:
            raise QualityGateError(
                (
                    f"Quality score {report.score} is below the threshold "
                    f"{report.threshold}. Pass force=true to override."
                ),
                score=report.score,
                threshold=report.threshold,
            )
        if recipe_id is None:
            uploaded_id, url = await app.session.upload_custom_recipe(draft)
        else:
            uploaded_id, url = await app.session.update_custom_recipe(recipe_id, draft)
        return UploadResult(recipe_id=uploaded_id, url=url, quality=report)

    @mcp.tool()
    async def update_custom_recipe_steps(
        ctx: ToolContext,
        recipe_id: str,
        steps: Annotated[list[str | RecipeStep], Field(min_length=1)],
        ingredients: list[str] | None = None,
    ) -> StepUpdateResult:
        """Replace ONLY the steps of an existing custom recipe, keeping all other fields intact.

        Use this to add or fix Thermomix settings, modes and ingredient links on
        a custom recipe without touching its name, ingredients, times, servings,
        hints or photo. The recipe's device compatibility (TM6/TM7) and — when
        ``ingredients`` is omitted — its current ingredient list are loaded
        automatically from the platform, and modes are read live from the
        recipe's editor page.
        """
        parsed_steps = [
            RecipeStep(text=strip_step_list_marker(step)) if isinstance(step, str) else step
            for step in steps
        ]
        return await get_context(ctx).session.update_custom_recipe_steps(
            recipe_id, parsed_steps, ingredients=ingredients
        )

    @mcp.tool()
    async def set_custom_recipe_image(
        ctx: ToolContext, recipe_id: str, image_source: str
    ) -> CustomRecipeImageResult:
        """Upload a photo for one of your custom recipes.

        ``image_source`` is a local file path or an http(s) URL. JPEG and
        PNG are accepted, up to 10 MB and at least 80x80 pixels (the image
        passes Vorwerk's moderation pipeline). The photo replaces any
        existing one; later recipe updates keep it.
        """
        return await get_context(ctx).session.set_custom_recipe_image(recipe_id, image_source)

    @mcp.tool()
    async def list_custom_recipes(ctx: ToolContext) -> list[CustomRecipeSummary]:
        """List all custom recipes owned by the authenticated user."""
        return await get_context(ctx).session.list_custom_recipes()

    @mcp.tool()
    async def delete_custom_recipe(ctx: ToolContext, recipe_id: str) -> str:
        """Delete a custom recipe by its ID."""
        await get_context(ctx).session.delete_custom_recipe(recipe_id)
        return f"Deleted custom recipe {recipe_id}."

    @mcp.tool()
    async def clone_recipe_as_custom(
        ctx: ToolContext, recipe_id: str, serving_size: int = 4
    ) -> CustomRecipeDetails:
        """Copy a catalogue recipe into the user's custom recipes.

        Equivalent to "Save as own recipe" in the official apps: takes the
        ID of any catalogue recipe (`get_recipe_details` returns this ID) and
        creates a personal, editable copy at the chosen serving size.
        """
        return await get_context(ctx).session.clone_recipe_as_custom(recipe_id, serving_size)

    @mcp.tool()
    async def import_web_recipe(
        ctx: ToolContext,
        url: str,
        name_override: str | None = None,
        force: bool = False,
    ) -> WebImportResult:
        """Scrape a recipe from a supported website and return it as a draft.

        The scraped ``draft`` and ``quality`` report are **always** returned,
        even when the quality bar blocks the upload. That lets the caller —
        typically an LLM — read the recipe, rewrite the step text into
        guided-cooking annotations (e.g. "5 min / 100 °C / speed 3"), and
        resubmit via ``upload_custom_recipe``.

        When the gate passes (or ``force=true`` is set), the recipe is also
        uploaded and ``upload`` is populated. Otherwise ``upload`` is null
        and ``blocked_reason`` explains what to do next.
        """
        app = get_context(ctx)
        draft = await app.importer.fetch(url, name_override)
        return await _score_and_maybe_upload(app, draft=draft, force=force)


async def _score_and_maybe_upload(
    app: AppContext, *, draft: CustomRecipeDraft, force: bool
) -> WebImportResult:
    report = app.scorer.score(draft)
    if not report.meets_bar and not force:
        return WebImportResult(
            draft=draft,
            quality=report,
            upload=None,
            blocked_reason=(
                f"Quality score {report.score} is below the threshold "
                f"{report.threshold}. The scraped draft is returned for "
                f"editing — rewrite the steps with guided-cooking "
                f"annotations and resubmit via upload_custom_recipe, or "
                f"call import_web_recipe again with force=true to upload "
                f"the draft as-is."
            ),
        )
    recipe_id, public_url = await app.session.upload_custom_recipe(draft)
    return WebImportResult(
        draft=draft,
        quality=report,
        upload=UploadResult(recipe_id=recipe_id, url=public_url, quality=report),
    )
