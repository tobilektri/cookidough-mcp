"""Tests for canonical Cookidoo editor rendering, glyphs, semicolon normalisation and preview."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cookidough_mcp.annotations import AnnotationInferrer
from cookidough_mcp.editor_format import (
    REVERSE_GLYPH,
    SOFT_GLYPH,
    build_annotation_preview,
    normalize_editor_text,
)
from cookidough_mcp.mode_catalog import BUILTIN_CATALOG
from cookidough_mcp.models import CustomRecipeDraft, RecipeStep
from cookidough_mcp.session import _draft_to_payload

_FIXTURE = Path(__file__).parent / "fixtures" / "editor_dialog_annotations.json"
_EDITOR_CASES: list[dict[str, Any]] = json.loads(_FIXTURE.read_text(encoding="utf-8"))["cases"]

_WRITTEN = [
    "Teig Teig kneten/2 Min. fertig.",
    "Zerkleinern Turbo/1 Sek. fertig.",
    "Fein Pürieren/1 Min./Stufe 8 fertig.",
    "Suppe Erwärmen/65°C/Stufe 1 fertig.",
    "Reis [Reis kochen] fertig.",
    "Gemüse 20 Min./Varoma/Linkslauf/Stufe 1 fertig.",
    "Gemüse Dampfgaren/20 Min./Stufe 1/Linkslauf/im Gareinsatz fertig.",
    "Zwiebeln Anbraten/10 Min./160°C/Intensiv fertig.",
    "Nüsse Turbo/1 Sek./3x fertig.",
    "Suppe Erwärmen/70°C/Sanftrührstufe fertig.",
]


@pytest.mark.parametrize(("written", "case"), list(zip(_WRITTEN, _EDITOR_CASES, strict=True)))
def test_plain_text_renders_byte_for_byte_like_the_cookidoo_editor(
    written: str, case: dict[str, Any]
) -> None:
    draft = CustomRecipeDraft(
        name="Editor parity",
        ingredients=["1 Prise Pfeffer"],
        steps=[RecipeStep(text=written)],
        tools=case["tools"],
    )

    instruction = _draft_to_payload(draft)["instructions"][0]

    assert instruction["text"] == case["text"]
    expected = case["annotation"]
    expected_wire: dict[str, Any] = {
        "type": expected["type"],
        "data": expected["data"],
        "position": {"offset": expected["offset"], "length": expected["length"]},
    }
    if "name" in expected:
        expected_wire["name"] = expected["name"]
    assert instruction["annotations"] == [expected_wire]


def test_real_curry_recipe_reproduces_editor_json_with_verbatim_ingredients_and_glyphs() -> None:
    ingredients = [
        "1 Dose Kichererbsen (240g Abtropfgewicht, abgespült)",
        "250g Räuchertofu (1 Standard-Block, in 1 cm große Würfel geschnitten)",
        "1 Zwiebel",
        "1 Knoblauchzehe",
        "1 TL Olivenöl",
        "150g stückige Tomaten (aus der Dose)",
        "100g Kokosmilch Light",
        "100g frischer Babyspinat",
        "Gewürze: 2 TL Currypulver, 1/2 TL Kreuzkümmel, Salz, Pfeffer",
    ]
    step_text = (
        "Kochen:  1 Dose Kichererbsen (240g Abtropfgewicht, abgespült), 250g Räuchertofu "
        "(1 Standard-Block, in 1 cm große Würfel geschnitten), 150g stückige Tomaten (aus der "
        "Dose) und 100g Kokosmilch Light in den Mixtopf geben. "
        "12 Min./100°C/Linkslauf/Sanftrührstufe köcheln lassen."
    )
    draft = CustomRecipeDraft(
        name="Curry",
        ingredients=ingredients,
        steps=[RecipeStep(text=step_text)],
        tools=["TM6"],
    )

    instruction = _draft_to_payload(draft)["instructions"][0]

    expected_tts = f"12 Min./100°C/{REVERSE_GLYPH}/Stufe {SOFT_GLYPH} köcheln lassen."
    assert expected_tts in instruction["text"]
    assert instruction["annotations"] == [
        {
            "type": "INGREDIENT",
            "data": {"description": "1 Dose Kichererbsen (240g Abtropfgewicht, abgespült)"},
            "position": {"offset": 9, "length": 52},
        },
        {
            "type": "INGREDIENT",
            "data": {
                "description": (
                    "250g Räuchertofu (1 Standard-Block, in 1 cm große Würfel geschnitten)"
                )
            },
            "position": {"offset": 63, "length": 69},
        },
        {
            "type": "INGREDIENT",
            "data": {"description": "150g stückige Tomaten (aus der Dose)"},
            "position": {"offset": 134, "length": 36},
        },
        {
            "type": "INGREDIENT",
            "data": {"description": "100g Kokosmilch Light"},
            "position": {"offset": 175, "length": 21},
        },
        {
            "type": "TTS",
            "data": {
                "speed": "soft",
                "direction": "CCW",
                "time": 720,
                "temperature": {"value": "100", "unit": "C"},
            },
            "position": {"offset": 219, "length": 23},
        },
    ]


def test_german_decimal_comma_speed_is_accepted_and_formatted() -> None:
    draft = CustomRecipeDraft(
        name="Half speed",
        ingredients=["200 g Mehl"],
        steps=[RecipeStep(text="Rühren: 1 Min. 30 Sek./Stufe 0,5")],
        tools=["TM6"],
    )

    instruction = _draft_to_payload(draft)["instructions"][0]

    assert instruction["text"] == "Rühren: 1 Min. 30 Sek./Stufe 0,5"
    assert instruction["annotations"] == [
        {
            "type": "TTS",
            "data": {"speed": "0.5", "time": 90},
            "position": {"offset": 8, "length": 24},
        }
    ]


@pytest.mark.parametrize(
    "spelling",
    ["Sanftrührstufe", "Stufe Sanftrühren", f"Stufe {SOFT_GLYPH}"],
)
def test_soft_stir_spellings_and_editor_glyphs_round_trip(spelling: str) -> None:
    draft = CustomRecipeDraft(
        name="Soft",
        ingredients=["200 ml Milch"],
        steps=[RecipeStep(text=f"Rühren 2 Min./Linkslauf/{spelling} fertig.")],
        tools=["TM6"],
    )

    instruction = _draft_to_payload(draft)["instructions"][0]

    assert f"2 Min./{REVERSE_GLYPH}/Stufe {SOFT_GLYPH} fertig." in instruction["text"]
    assert instruction["annotations"][0]["data"] == {
        "speed": "soft",
        "time": 120,
        "direction": "CCW",
    }


def test_editor_glyph_mode_and_teigstufe_prefix_round_trip() -> None:
    for text, expected_time in [
        ("Teigstufe/3 Min. kneten.", 180),
        ("Teig kneten \ue001/2 Min. fertig.", 120),
    ]:
        draft = CustomRecipeDraft(
            name="Bread",
            ingredients=["500 g Mehl"],
            steps=[RecipeStep(text=text)],
            tools=["TM6"],
        )
        instruction = _draft_to_payload(draft)["instructions"][0]
        assert instruction["annotations"][0]["name"] == "dough"
        assert instruction["annotations"][0]["data"] == {"time": expected_time}


def test_semicolons_are_normalised_to_fullwidth_in_ingredients_and_steps() -> None:
    draft = CustomRecipeDraft(
        name="Semi",
        ingredients=["Zutat A; Zutat B"],
        steps=[RecipeStep(text="Zutat A; Zutat B dazugeben.")],
        tools=["TM6"],
    )

    payload = _draft_to_payload(draft)

    assert payload["ingredients"] == [{"type": "INGREDIENT", "text": "Zutat A\uff1b Zutat B"}]
    instruction = payload["instructions"][0]
    assert instruction["text"] == "Zutat A\uff1b Zutat B dazugeben."
    assert instruction["annotations"][0]["data"] == {"description": "Zutat A\uff1b Zutat B"}
    assert normalize_editor_text("a; b") == "a\uff1b b"


def test_invalid_mode_reports_reason_and_does_not_leak_tts() -> None:
    inferrer = AnnotationInferrer.for_tools(["TM6"], BUILTIN_CATALOG)

    annotations, rejected = inferrer.infer_checked("Teig kneten/2 Min./Stufe 3 kneten.", [])
    assert annotations == []
    assert len(rejected) == 1
    assert "takes no speed" in rejected[0].reason

    annotations2, rejected2 = inferrer.infer_checked("Pürieren/1 Min. bis glatt.", [])
    assert annotations2 == []
    assert len(rejected2) == 1
    assert "needs speed" in rejected2[0].reason


def test_localized_catalog_accessories_and_powers_are_recognised() -> None:
    french = BUILTIN_CATALOG.model_copy(
        update={
            "steaming_accessories": {
                "Varoma": "dans le Varoma",
                "SimmeringBasket": "dans le panier",
            },
            "browning_powers": {"Gentle": "Doux", "Intense": "Intense"},
            "source": "live",
        }
    )
    inferrer = AnnotationInferrer.for_tools(["TM7"], french)

    steaming = inferrer.infer("Dampfgaren/15 Min./Stufe 1/dans le panier", [])
    assert steaming[0].data.model_dump(mode="json")["accessory"] == "SimmeringBasket"

    browning = inferrer.infer("Anbraten/8 Min./150°C/Doux", [])
    assert browning[0].data.model_dump(mode="json")["power"] == "Gentle"


def test_build_annotation_preview_reports_settings_links_and_unparsed_hints() -> None:
    draft = CustomRecipeDraft(
        name="Curry",
        ingredients=["1 Zwiebel", "2 Eier"],
        steps=[
            RecipeStep(text="1 Zwiebel 3 Min./120°C/Stufe 1 andünsten."),
            RecipeStep(text="Dann auf Varoma Stufe 2 garen."),
        ],
        tools=["TM6"],
    )

    preview = build_annotation_preview(draft, BUILTIN_CATALOG)

    assert preview.has_guided_cooking_settings is True
    assert preview.steps[0].settings == ["3 Min./120°C/Stufe 1"]
    assert preview.steps[0].linked_ingredients == ["1 Zwiebel"]
    assert preview.steps[0].warnings == []
    assert preview.steps[1].settings == []
    assert any("not recognised" in w for w in preview.steps[1].warnings)
    assert preview.linked_ingredients == ["1 Zwiebel"]
    assert preview.unlinked_ingredients == ["2 Eier"]
