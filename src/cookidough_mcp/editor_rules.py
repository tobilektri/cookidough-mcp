"""Device rules and value limits of the platform's recipe editor.

The web editor exists in two variants. As soon as a recipe's ``tools`` contain
``"TM7"`` it runs as TM7 editor (``cr-edit-tabs[tm7-editor]``); for every other
combination, ``["TM5"]`` included, it runs as TM6 editor. The variants differ in
what a step can carry (verified against the editor page and its settings dialog,
``pl-customer-recipes`` 1.174.12, on 2026-10-20):

- ``browning`` and ``steaming`` are offered by the TM7 editor only (their mode
  labels carry ``tm7-mode`` and are hidden otherwise).
- ``Varoma`` is a TTS temperature in the TM6 editor only; the TM7 editor offers
  the ``steaming`` mode instead.

The value limits below are the choices the settings dialog offers. The API checks
only some of them itself (an unknown TTS temperature or speed, or a turbo time of
3 s, fail the whole PATCH with 400; a blend speed of 10 is stored as is), so
annotations are checked here before upload.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from .annotation_models import (
    BlendModeAnnotation,
    BrowningModeAnnotation,
    DoughModeAnnotation,
    ModeName,
    SteamingModeAnnotation,
    StepAnnotation,
    TtsAnnotation,
    TurboModeAnnotation,
    WarmUpModeAnnotation,
)

if TYPE_CHECKING:
    from .models import ModeCatalog

VAROMA_TEMPERATURE = "varoma"


class EditorVariant(StrEnum):
    """Variant of the platform's recipe editor a recipe is edited in."""

    TM6 = "TM6"
    TM7 = "TM7"


TM7_ONLY_MODES: Final[frozenset[ModeName]] = frozenset({ModeName.BROWNING, ModeName.STEAMING})

SPEEDS: Final[tuple[str, ...]] = (
    "soft", "0.5", "1", "1.5", "2", "2.5", "3", "3.5", "4", "4.5", "5",
    "5.5", "6", "6.5", "7", "7.5", "8", "8.5", "9", "9.5", "10",
)  # fmt: skip
TTS_TEMPERATURES: Final[tuple[str, ...]] = (
    "37", "40", "45", "50", "55", "60", "65", "70", "75", "80", "85", "90",
    "95", "98", "100", "105", "110", "115", "120",
)  # fmt: skip
MAX_HEATING_SPEED: Final[float] = 6.0
MAX_TIME_SECONDS: Final[int] = 99 * 60

BLEND_SPEEDS: Final[tuple[str, ...]] = ("6", "6.5", "7", "7.5", "8")
BLEND_TIME_SECONDS: Final[tuple[int, int]] = (10, 300)
DOUGH_TIME_SECONDS: Final[tuple[int, int]] = (1, 1200)
TURBO_TIMES_SECONDS: Final[tuple[float, ...]] = (0.5, 1.0, 2.0)
TURBO_PULSE_COUNTS: Final[tuple[int, int]] = (1, 9)
WARM_UP_SPEEDS: Final[tuple[str, ...]] = ("soft", "1", "2")
WARM_UP_TEMPERATURES: Final[tuple[str, ...]] = TTS_TEMPERATURES[: TTS_TEMPERATURES.index("90") + 1]
STEAMING_SPEEDS: Final[tuple[str, ...]] = SPEEDS[: SPEEDS.index("5") + 1]
BROWNING_TEMPERATURES: Final[tuple[str, ...]] = ("140", "145", "150", "155", "160")
BROWNING_TIME_SECONDS: Final[tuple[int, int]] = (1, 1800)

# Time grid the editor rounds to: seconds up to 1 min, 10 s steps up to 5 min,
# 30 s steps up to 20 min, whole minutes above.
_TIME_GRID: Final[tuple[tuple[int, int], ...]] = ((60, 1), (300, 10), (1200, 30), (5940, 60))


def editor_variant(tools: Iterable[str]) -> EditorVariant:
    """Return the editor variant the platform uses for a recipe with these ``tools``."""
    return EditorVariant.TM7 if "TM7" in tools else EditorVariant.TM6


def mode_available(name: ModeName, variant: EditorVariant) -> bool:
    """Whether the editor variant offers the ``MODE`` annotation ``name``."""
    return variant is EditorVariant.TM7 or name not in TM7_ONLY_MODES


def varoma_is_temperature(variant: EditorVariant) -> bool:
    """Whether ``Varoma`` is a TTS temperature (TM6 editor) rather than steaming (TM7)."""
    return variant is EditorVariant.TM6


def off_time_grid(seconds: int) -> bool:
    """Whether the editor would round ``seconds`` to a different time."""
    for limit, step in _TIME_GRID:
        if seconds <= limit:
            return seconds % step != 0
    return True


def annotation_problem(
    annotation: StepAnnotation,
    variant: EditorVariant,
    catalog: ModeCatalog | None = None,
) -> str | None:
    """Explain why the editor cannot produce ``annotation``, or ``None`` if it can."""
    if isinstance(annotation, TtsAnnotation):
        return _tts_problem(annotation, variant, catalog)
    mode = getattr(annotation, "name", None)
    if isinstance(mode, ModeName):
        tm7_only_in_catalog = catalog is not None and any(
            m.name == mode.value and m.tm7_only for m in catalog.modes
        )
        if not mode_available(mode, variant) or (
            tm7_only_in_catalog and variant is not EditorVariant.TM7
        ):
            return (
                f"the {mode} MODE exists in the TM7 editor only; "
                "add 'TM7' to tools or use a TTS annotation instead"
            )
    return _mode_problem(annotation, variant, catalog)


def _tts_problem(
    annotation: TtsAnnotation, variant: EditorVariant, catalog: ModeCatalog | None
) -> str | None:
    data = annotation.data
    speeds = tuple(catalog.speeds) if catalog is not None and catalog.speeds else SPEEDS
    if data.speed not in speeds:
        if data.speed == "anbrat":
            return (
                "there is no 'Anbratstufe' speed; on the TM7 use the browning MODE "
                "('<n> Min./<°C>/Leicht' or '/Intensiv')"
            )
        return f"speed {data.speed!r} does not exist (allowed: {', '.join(speeds)})"
    if data.time > MAX_TIME_SECONDS:
        return "the time can be at most 99 min"
    tts_temps = (
        tuple(t for t in catalog.temperatures if t.isdigit() and int(t) <= 120)
        if catalog is not None and catalog.temperatures
        else TTS_TEMPERATURES
    )
    temperature = data.temperature.value if data.temperature is not None else None
    if temperature == VAROMA_TEMPERATURE:
        varoma_offered = (
            catalog is None
            or not catalog.temperatures
            or (VAROMA_TEMPERATURE in catalog.temperatures)
        )
        if not varoma_is_temperature(variant) or not varoma_offered:
            return (
                "Varoma is not a TTS temperature in the TM7 editor (tools contain 'TM7'); "
                "use a MODE/steaming annotation instead"
            )
    elif temperature is not None and temperature not in tts_temps:
        return (
            f"{temperature} °C is not a temperature the appliance offers "
            f"(allowed: {', '.join(tts_temps)} °C and Varoma)"
        )
    if temperature is not None and data.speed != "soft" and float(data.speed) > MAX_HEATING_SPEED:
        return "heating is only possible up to speed 6"
    return None


def _mode_problem(
    annotation: StepAnnotation, variant: EditorVariant, catalog: ModeCatalog | None
) -> str | None:
    catalog_speeds = set(catalog.speeds) if catalog is not None and catalog.speeds else None
    catalog_temps = (
        set(catalog.temperatures) if catalog is not None and catalog.temperatures else None
    )
    if isinstance(annotation, DoughModeAnnotation):
        return _range_problem("dough time", annotation.data.time, DOUGH_TIME_SECONDS)
    if isinstance(annotation, TurboModeAnnotation):
        turbo_times = (
            tuple(float(t) for t in catalog.turbo_times)
            if catalog is not None and catalog.turbo_times
            else TURBO_TIMES_SECONDS
        )
        if annotation.data.time not in turbo_times:
            parts = [str(int(t)) if float(t).is_integer() else str(t) for t in turbo_times]
            formatted = f"{', '.join(parts[:-1])} or {parts[-1]}" if len(parts) > 1 else parts[0]
            return f"the turbo time must be {formatted} s"
        pulses = annotation.data.pulseCount
        if pulses is None:
            return None
        if variant is not EditorVariant.TM7:
            return "turbo pulses exist in the TM7 editor only; leave pulseCount out"
        pulse_bounds = (
            (int(catalog.pulse_counts[0]), int(catalog.pulse_counts[-1]))
            if catalog is not None and catalog.pulse_counts
            else TURBO_PULSE_COUNTS
        )
        return _range_problem("turbo pulse count", pulses, pulse_bounds)
    if isinstance(annotation, BlendModeAnnotation):
        blend_speeds = tuple(
            s for s in BLEND_SPEEDS if catalog_speeds is None or s in catalog_speeds
        )
        if annotation.data.speed not in blend_speeds:
            return f"the blend speed must be one of {', '.join(blend_speeds)}"
        return _range_problem("blend time", annotation.data.time, BLEND_TIME_SECONDS)
    if isinstance(annotation, WarmUpModeAnnotation):
        warm_up_speeds = tuple(
            s for s in WARM_UP_SPEEDS if catalog_speeds is None or s in catalog_speeds
        )
        warm_up_temps = tuple(
            t for t in WARM_UP_TEMPERATURES if catalog_temps is None or t in catalog_temps
        )
        if annotation.data.speed not in warm_up_speeds:
            return f"the warm-up speed must be one of {', '.join(warm_up_speeds)}"
        if annotation.data.temperature.value not in warm_up_temps:
            return f"the warm-up temperature must be one of {', '.join(warm_up_temps)} °C"
        return None
    if isinstance(annotation, SteamingModeAnnotation):
        steaming_speeds = tuple(
            s for s in STEAMING_SPEEDS if catalog_speeds is None or s in catalog_speeds
        )
        if annotation.data.speed not in steaming_speeds:
            return f"the steaming speed must be one of {', '.join(steaming_speeds)}"
        return _range_problem("steaming time", annotation.data.time, (1, MAX_TIME_SECONDS))
    if isinstance(annotation, BrowningModeAnnotation):
        browning_temps = tuple(
            t for t in BROWNING_TEMPERATURES if catalog_temps is None or t in catalog_temps
        )
        if annotation.data.temperature.value not in browning_temps:
            return f"the browning temperature must be one of {', '.join(browning_temps)} °C"
        return _range_problem("browning time", annotation.data.time, BROWNING_TIME_SECONDS)
    return None


def _range_problem(label: str, value: float, bounds: tuple[int, int]) -> str | None:
    low, high = bounds
    if low <= value <= high:
        return None
    return f"the {label} must be between {low} and {high}"


__all__ = [
    "BLEND_SPEEDS",
    "BLEND_TIME_SECONDS",
    "BROWNING_TEMPERATURES",
    "BROWNING_TIME_SECONDS",
    "DOUGH_TIME_SECONDS",
    "MAX_HEATING_SPEED",
    "MAX_TIME_SECONDS",
    "SPEEDS",
    "STEAMING_SPEEDS",
    "TM7_ONLY_MODES",
    "TTS_TEMPERATURES",
    "TURBO_PULSE_COUNTS",
    "TURBO_TIMES_SECONDS",
    "VAROMA_TEMPERATURE",
    "WARM_UP_SPEEDS",
    "WARM_UP_TEMPERATURES",
    "EditorVariant",
    "annotation_problem",
    "editor_variant",
    "mode_available",
    "off_time_grid",
    "varoma_is_temperature",
]
