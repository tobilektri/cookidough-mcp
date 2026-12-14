"""Canonical Cookidoo editor step rendering, text normalisation and annotation reporting.

The platform's recipe editor rewrites recognised Thermomix settings and modes into
a canonical display form containing private-use icon glyphs (e.g. ``Teig kneten
\\ue001/2 Min.``, ``12 Min./100°C/\\ue003/Stufe \\ue002``, ``Reis kochen \\ue00d``)
and replaces ASCII ``;`` with the full-width semicolon (U+FF1B) across ingredients and
steps. Rendering inferred plain-text steps through this module produces payloads
identical to the official web editor while keeping explicit LLM-supplied
annotations untouched so caller-computed offsets remain intact.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .annotation_models import (
    BlendModeAnnotation,
    BrowningModeAnnotation,
    DoughModeAnnotation,
    IngredientAnnotation,
    MixDirection,
    ModeName,
    RiceCookerModeAnnotation,
    SteamingModeAnnotation,
    StepAnnotation,
    StepAnnotationType,
    TtsAnnotation,
    TurboModeAnnotation,
    WarmUpModeAnnotation,
)
from .annotations import AnnotationInferrer, IngredientStrategy
from .editor_rules import VAROMA_TEMPERATURE, off_time_grid
from .mode_catalog import BUILTIN_CATALOG
from .models import (
    AnnotationPreviewReport,
    CustomRecipeDraft,
    ModeCatalog,
    RecipeStep,
    StepAnnotationPreview,
)

REVERSE_GLYPH = "\ue003"
SOFT_GLYPH = "\ue002"
FULLWIDTH_SEMICOLON = "\uff1b"

MODE_GLYPHS: dict[ModeName, str] = {
    ModeName.DOUGH: "\ue001",
    ModeName.TURBO: "\ue00b",
    ModeName.BLEND: "\ue01e",
    ModeName.WARM_UP: "\ue019",
    ModeName.RICE_COOKER: "\ue00d",
    ModeName.STEAMING: "\ue008",
    ModeName.BROWNING: "\ue026",
}

UNPARSED_SETTING_HINT_RE = re.compile(
    r"Stufe\s*\d|Linkslauf|Sanftr|Varoma|Teigmodus|Teigstufe|Turbo",
    re.IGNORECASE,
)

# Leading list markers like "1.", "2)", "-", "•", "*" (never "15 Min./...").
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-•*])\s+")


def normalize_editor_text(text: str) -> str:
    """Apply the Cookidoo editor's semicolon normalisation (``;`` -> U+FF1B)."""
    return text.replace(";", FULLWIDTH_SEMICOLON)


def strip_step_list_marker(text: str) -> str:
    """Strip a leading list marker (``1. ``, ``- ``, ...) from a step line."""
    return _LIST_MARKER_RE.sub("", text).strip()


def format_editor_time(seconds: float, catalog: ModeCatalog = BUILTIN_CATALOG) -> str:
    """Format a duration the way the recipe editor prints it."""
    minutes_label = catalog.labels.get("minutes", "Min.")
    seconds_label = catalog.labels.get("seconds", "Sek.")
    minutes, secs = divmod(seconds, 60)
    parts: list[str] = []
    if minutes:
        parts.append(f"{int(minutes)} {minutes_label}")
    if secs:
        sec_str = str(int(secs)) if float(secs).is_integer() else str(secs)
        parts.append(f"{sec_str} {seconds_label}")
    return " ".join(parts)


def _catalog_mode_title(mode: ModeName, catalog: ModeCatalog) -> str:
    for entry in catalog.modes:
        if entry.name == mode.value:
            return entry.title
    for entry in BUILTIN_CATALOG.modes:
        if entry.name == mode.value:
            return entry.title
    return mode.value


def _speed_editor_text(speed: str, catalog: ModeCatalog) -> str:
    speed_label = catalog.labels.get("speed", "Stufe")
    if speed == "soft":
        return f"{speed_label} {SOFT_GLYPH}"
    formatted = speed.replace(".", ",") if speed_label == "Stufe" else speed
    return f"{speed_label} {formatted}"


def _speed_readable_label(speed: str, catalog: ModeCatalog) -> str:
    if speed == "soft":
        return "Sanftrührstufe"
    speed_label = catalog.labels.get("speed", "Stufe")
    return f"{speed_label} {speed}"


def canonical_annotation_text(
    annotation: StepAnnotation, catalog: ModeCatalog = BUILTIN_CATALOG
) -> str | None:
    """Return the canonical editor text for a TTS or MODE annotation, or None for INGREDIENT."""
    if isinstance(annotation, TtsAnnotation):
        data = annotation.data
        segments = [format_editor_time(data.time, catalog)]
        if data.temperature is not None:
            if data.temperature.value == VAROMA_TEMPERATURE:
                segments.append(catalog.labels.get("varoma", "Varoma"))
            else:
                segments.append(f"{data.temperature.value}°C")
        if data.direction is MixDirection.COUNTER_CLOCKWISE:
            segments.append(REVERSE_GLYPH)
        segments.append(_speed_editor_text(data.speed, catalog))
        return "/".join(segments)

    if isinstance(annotation, DoughModeAnnotation):
        title = _catalog_mode_title(ModeName.DOUGH, catalog)
        time_text = format_editor_time(annotation.data.time, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.DOUGH]}/{time_text}"
    if isinstance(annotation, TurboModeAnnotation):
        title = _catalog_mode_title(ModeName.TURBO, catalog)
        time_text = format_editor_time(annotation.data.time, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.TURBO]}/{time_text}"
    if isinstance(annotation, BlendModeAnnotation):
        title = _catalog_mode_title(ModeName.BLEND, catalog)
        time_text = format_editor_time(annotation.data.time, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.BLEND]}/{time_text}"
    if isinstance(annotation, WarmUpModeAnnotation):
        title = _catalog_mode_title(ModeName.WARM_UP, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.WARM_UP]}/{annotation.data.temperature.value}°C"
    if isinstance(annotation, RiceCookerModeAnnotation):
        title = _catalog_mode_title(ModeName.RICE_COOKER, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.RICE_COOKER]}"
    if isinstance(annotation, SteamingModeAnnotation):
        title = _catalog_mode_title(ModeName.STEAMING, catalog)
        return (
            f"{title} {MODE_GLYPHS[ModeName.STEAMING]}/"
            f"{format_editor_time(annotation.data.time, catalog)}"
        )
    if isinstance(annotation, BrowningModeAnnotation):
        title = _catalog_mode_title(ModeName.BROWNING, catalog)
        return f"{title} {MODE_GLYPHS[ModeName.BROWNING]}"
    return None


def describe_annotation(annotation: StepAnnotation, catalog: ModeCatalog = BUILTIN_CATALOG) -> str:
    """Human-readable summary of a single TTS, MODE or INGREDIENT annotation."""
    if isinstance(annotation, TtsAnnotation):
        data = annotation.data
        parts = [format_editor_time(data.time, catalog)]
        if data.temperature is not None:
            if data.temperature.value == VAROMA_TEMPERATURE:
                parts.append(catalog.labels.get("varoma", "Varoma"))
            else:
                parts.append(f"{data.temperature.value}°C")
        if data.direction is MixDirection.COUNTER_CLOCKWISE:
            parts.append("Linkslauf")
        parts.append(_speed_readable_label(data.speed, catalog))
        return "/".join(parts)

    if isinstance(annotation, IngredientAnnotation):
        return annotation.data.description

    if isinstance(annotation, DoughModeAnnotation):
        title = _catalog_mode_title(ModeName.DOUGH, catalog)
        return f"{title}/{format_editor_time(annotation.data.time, catalog)}"
    if isinstance(annotation, TurboModeAnnotation):
        parts = [
            _catalog_mode_title(ModeName.TURBO, catalog),
            format_editor_time(annotation.data.time, catalog),
        ]
        if annotation.data.pulseCount is not None:
            parts.append(f"{annotation.data.pulseCount}x")
        return "/".join(parts)
    if isinstance(annotation, BlendModeAnnotation):
        return "/".join(
            [
                _catalog_mode_title(ModeName.BLEND, catalog),
                format_editor_time(annotation.data.time, catalog),
                _speed_readable_label(annotation.data.speed, catalog),
            ]
        )
    if isinstance(annotation, WarmUpModeAnnotation):
        parts = [_catalog_mode_title(ModeName.WARM_UP, catalog)]
        if annotation.data.time is not None:
            parts.append(format_editor_time(annotation.data.time, catalog))
        parts.append(f"{annotation.data.temperature.value}°C")
        parts.append(_speed_readable_label(annotation.data.speed, catalog))
        return "/".join(parts)
    if isinstance(annotation, RiceCookerModeAnnotation):
        return _catalog_mode_title(ModeName.RICE_COOKER, catalog)
    if isinstance(annotation, SteamingModeAnnotation):
        parts = [
            _catalog_mode_title(ModeName.STEAMING, catalog),
            format_editor_time(annotation.data.time, catalog),
            _speed_readable_label(annotation.data.speed, catalog),
        ]
        if annotation.data.direction is MixDirection.COUNTER_CLOCKWISE:
            parts.append("Linkslauf")
        acc = catalog.steaming_accessories.get(
            annotation.data.accessory.value, annotation.data.accessory.value
        )
        parts.append(acc)
        return "/".join(parts)
    if isinstance(annotation, BrowningModeAnnotation):
        power = catalog.browning_powers.get(
            annotation.data.power.value, annotation.data.power.value
        )
        return "/".join(
            [
                _catalog_mode_title(ModeName.BROWNING, catalog),
                format_editor_time(annotation.data.time, catalog),
                f"{annotation.data.temperature.value}°C",
                power,
            ]
        )
    return str(annotation.type)


def render_step_for_upload(
    step: RecipeStep,
    ingredients: Sequence[str],
    inferrer: AnnotationInferrer,
    catalog: ModeCatalog = BUILTIN_CATALOG,
) -> tuple[str, list[StepAnnotation]]:
    """Build the final editor text and annotations for one step.

    Explicitly annotated steps keep their text intact (only ``;`` -> U+FF1B
    normalisation, which is 1:1 in UTF-16 length) so caller-computed offsets
    stay valid. Plain-text steps get their recognised TTS/MODE spans rewritten
    to canonical editor text with icon glyphs, followed by ingredient linking
    on the final text.
    """
    norm_ingredients = [normalize_editor_text(item) for item in ingredients]
    if step.annotations:
        text = normalize_editor_text(step.text)
        explicit = [
            (
                annotation.model_copy(
                    update={
                        "data": annotation.data.model_copy(
                            update={
                                "description": normalize_editor_text(annotation.data.description)
                            }
                        )
                    }
                )
                if isinstance(annotation, IngredientAnnotation)
                else annotation
            )
            for annotation in step.annotations
        ]
        if any(a.type == StepAnnotationType.INGREDIENT for a in explicit):
            return text, explicit
        links = [
            link
            for link in inferrer.infer(text, norm_ingredients)
            if link.type == StepAnnotationType.INGREDIENT
            and all(
                link.offset + link.length <= a.offset or link.offset >= a.offset + a.length
                for a in explicit
            )
        ]
        return text, sorted([*explicit, *links], key=lambda a: a.offset)

    text = normalize_editor_text(step.text)
    inferred_settings, _ = inferrer.infer_checked(text, ())
    settings = sorted(
        (a for a in inferred_settings if a.type != StepAnnotationType.INGREDIENT),
        key=lambda a: a.offset,
    )

    pieces: list[str] = []
    rewritten: list[StepAnnotation] = []
    cursor = 0
    out_offset = 0
    for annotation in settings:
        start = annotation.offset
        end = start + annotation.length
        prefix = text[cursor:start]
        pieces.append(prefix)
        out_offset += len(prefix)
        canonical = canonical_annotation_text(annotation, catalog)
        replacement = canonical if canonical is not None else text[start:end]
        pieces.append(replacement)
        rewritten.append(
            annotation.model_copy(update={"offset": out_offset, "length": len(replacement)})
        )
        out_offset += len(replacement)
        cursor = end
    pieces.append(text[cursor:])
    final_text = "".join(pieces)

    ingredient_spans = [
        link
        for link in IngredientStrategy().detect(final_text, norm_ingredients)
        if all(
            link.offset + link.length <= a.offset or link.offset >= a.offset + a.length
            for a in rewritten
        )
    ]
    merged = _drop_overlapping_ingredients(rewritten, ingredient_spans)
    return final_text, sorted(merged, key=lambda a: a.offset)


def _drop_overlapping_ingredients(
    fixed: list[StepAnnotation], ingredients: list[StepAnnotation]
) -> list[StepAnnotation]:
    # Sort ingredients by offset, longest first (same rule as AnnotationInferrer).
    candidates = sorted(ingredients, key=lambda a: (a.offset, -a.length))
    accepted = list(fixed)
    for item in candidates:
        if any(
            item.offset < existing.offset + existing.length
            and existing.offset < item.offset + item.length
            for existing in accepted
        ):
            continue
        accepted.append(item)
    return accepted


def remainder_without_annotations(text: str, annotations: Sequence[StepAnnotation]) -> str:
    """Return ``text`` with all annotated spans excised."""
    remainder = text
    for annotation in sorted(annotations, key=lambda a: a.offset, reverse=True):
        end = annotation.offset + annotation.length
        remainder = remainder[: annotation.offset] + remainder[end:]
    return remainder


def build_annotation_preview(
    draft: CustomRecipeDraft,
    catalog: ModeCatalog = BUILTIN_CATALOG,
) -> AnnotationPreviewReport:
    """Build a structured preview of every setting, mode, link and warning in ``draft``."""
    inferrer = AnnotationInferrer.for_tools(draft.tools, catalog)
    norm_ingredients = [normalize_editor_text(item) for item in draft.ingredients if item.strip()]
    step_previews: list[StepAnnotationPreview] = []
    linked: set[str] = set()
    has_guided_cooking = False

    for index, step in enumerate(draft.steps):
        final_text, annotations = render_step_for_upload(step, draft.ingredients, inferrer, catalog)
        warnings: list[str] = []
        if not step.annotations:
            _, rejected = inferrer.infer_checked(normalize_editor_text(step.text), ())
            for item in rejected:
                warnings.append(f"{item.span!r} not used: {item.reason}")
        settings_desc: list[str] = []
        step_ingredients: list[str] = []
        for annotation in annotations:
            if annotation.type in (StepAnnotationType.TTS, StepAnnotationType.MODE):
                has_guided_cooking = True
                settings_desc.append(describe_annotation(annotation, catalog))
                if isinstance(annotation, TtsAnnotation) and off_time_grid(annotation.data.time):
                    warnings.append(
                        f"{format_editor_time(annotation.data.time, catalog)} is not on the "
                        "editor time grid (10 s up to 5 min, 30 s up to 20 min, then whole min)."
                    )
            elif isinstance(annotation, IngredientAnnotation):
                linked.add(annotation.data.description)
                step_ingredients.append(annotation.data.description)

        if not warnings:
            remainder = remainder_without_annotations(final_text, annotations)
            if UNPARSED_SETTING_HINT_RE.search(remainder):
                warnings.append(
                    "Mentions a Thermomix setting or mode that was not recognised "
                    "(use e.g. '3 Min./120°C/Stufe 1' or 'Teig kneten/2 Min.')."
                )

        step_previews.append(
            StepAnnotationPreview(
                step_index=index,
                settings=settings_desc,
                linked_ingredients=step_ingredients,
                warnings=warnings,
            )
        )

    linked_ordered = [ing for ing in norm_ingredients if ing in linked]
    unlinked_ordered = [ing for ing in norm_ingredients if ing not in linked]
    return AnnotationPreviewReport(
        steps=step_previews,
        linked_ingredients=linked_ordered,
        unlinked_ingredients=unlinked_ordered,
        has_guided_cooking_settings=has_guided_cooking,
        catalog_source=catalog.source,
        catalog_note=catalog.note,
    )


__all__ = [
    "FULLWIDTH_SEMICOLON",
    "MODE_GLYPHS",
    "REVERSE_GLYPH",
    "SOFT_GLYPH",
    "UNPARSED_SETTING_HINT_RE",
    "build_annotation_preview",
    "canonical_annotation_text",
    "describe_annotation",
    "format_editor_time",
    "normalize_editor_text",
    "remainder_without_annotations",
    "render_step_for_upload",
    "strip_step_list_marker",
]
