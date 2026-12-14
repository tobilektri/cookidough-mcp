"""The modes the platform's recipe editor offers, read from its settings dialog.

The editor page ``/created-recipes/{language}/{id}/edit/ingredients-and-preparation-steps``
is rendered on the server and carries the settings dialog as plain HTML: every
mode in ``<cr-tts-mode>`` (value, localised ``header-title``, and ``tm7-mode`` on
the label of TM7-only modes), the speeds, temperatures, turbo times, pulse counts,
steaming accessories and browning powers. Reading it lets the server follow the
platform when a mode is added, renamed or removed. Ranges per mode are not part of
the HTML; they live in :mod:`.editor_rules`.
"""

from html.parser import HTMLParser

from .annotation_models import ModeName
from .editor_rules import (
    BLEND_SPEEDS,
    BLEND_TIME_SECONDS,
    BROWNING_TEMPERATURES,
    BROWNING_TIME_SECONDS,
    DOUGH_TIME_SECONDS,
    MAX_HEATING_SPEED,
    MAX_TIME_SECONDS,
    STEAMING_SPEEDS,
    TTS_TEMPERATURES,
    VAROMA_TEMPERATURE,
    WARM_UP_SPEEDS,
    WARM_UP_TEMPERATURES,
    EditorVariant,
    mode_available,
    varoma_is_temperature,
)
from .models import AvailableModes, ModeCatalog, ModeSpelling, ThermomixMode

_SECTIONS = frozenset(
    {
        "cr-tts-mode",
        "cr-tts-speed",
        "cr-tts-temperature",
        "cr-tts-time",
        "cr-tts-pulse-count",
        "cr-tts-steaming-accessory",
        "cr-tts-browning-power",
    }
)


class _EditorDialogParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.section: str | None = None
        self.radios: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTIONS}
        self.section_attrs: dict[str, dict[str, str]] = {}
        self.tm7_labels: set[str] = set()
        self._last_text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key: value or "" for key, value in attrs}
        if tag in _SECTIONS:
            self.section = tag
            self.section_attrs.setdefault(tag, attributes)
        elif tag == "input" and self.section and attributes.get("type") == "radio":
            title = attributes.get("header-title") or self._last_text.strip()
            self.radios[self.section].append(
                (attributes.get("value", ""), title, attributes.get("id", ""))
            )
        elif tag == "label" and "tm7-mode" in attributes:
            self.tm7_labels.add(attributes.get("for", ""))
        if tag == "span":
            self._last_text = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == self.section:
            self.section = None

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._last_text = data


def parse_editor_html(html: str) -> ModeCatalog:
    """Read the mode catalog from the editor page.

    Raises:
        ValueError: If the page carries no settings dialog (e.g. a login page).
    """
    parser = _EditorDialogParser()
    parser.feed(html)
    modes = parser.radios["cr-tts-mode"]
    if not modes:
        raise ValueError("The recipe editor page contains no Thermomix modes.")

    def values(section: str) -> list[str]:
        return [value for value, _, _ in parser.radios[section]]

    def titled(section: str) -> dict[str, str]:
        return {value: title for value, title, _ in parser.radios[section]}

    time_attrs = parser.section_attrs.get("cr-tts-time", {})
    speed_attrs = parser.section_attrs.get("cr-tts-speed", {})
    temperature_attrs = parser.section_attrs.get("cr-tts-temperature", {})

    return ModeCatalog(
        modes=[
            ThermomixMode(name=value, title=title, tm7_only=element_id in parser.tm7_labels)
            for value, title, element_id in modes
        ],
        speeds=[v for v in values("cr-tts-speed") if v not in ("CW", "CCW")],
        temperatures=[v for v in values("cr-tts-temperature") if v != "OFF"],
        turbo_times=values("cr-tts-time"),
        pulse_counts=values("cr-tts-pulse-count"),
        steaming_accessories=titled("cr-tts-steaming-accessory"),
        browning_powers=titled("cr-tts-browning-power"),
        labels={
            "minutes": time_attrs.get("minutes-translation", "Min."),
            "seconds": time_attrs.get("seconds-translation", "Sek."),
            "speed": speed_attrs.get("speed-translation", "Stufe"),
            "varoma": temperature_attrs.get("varoma-translation", "Varoma"),
        },
        source="live",
    )


BUILTIN_CATALOG = ModeCatalog(
    modes=[
        ThermomixMode(name="dough", title="Teig kneten", tm7_only=False),
        ThermomixMode(name="browning", title="Anbraten", tm7_only=True),
        ThermomixMode(name="turbo", title="Turbo", tm7_only=False),
        ThermomixMode(name="steaming", title="Dampfgaren", tm7_only=True),
        ThermomixMode(name="blend", title="Pürieren", tm7_only=False),
        ThermomixMode(name="warm_up", title="Erwärmen", tm7_only=False),
        ThermomixMode(name="rice_cooker", title="Reis kochen", tm7_only=False),
    ],
    speeds=["soft", *(str(n / 2).removesuffix(".0") for n in range(1, 21))],
    temperatures=[*TTS_TEMPERATURES, *BROWNING_TEMPERATURES, VAROMA_TEMPERATURE],
    turbo_times=["0.5", "1", "2"],
    pulse_counts=[str(n) for n in range(1, 10)],
    steaming_accessories={
        "Varoma": "im Varoma",
        "SimmeringBasket": "im Gareinsatz",
        "VaromaAndSimmeringBasket": "in beidem",
    },
    browning_powers={"Gentle": "Leicht", "Intense": "Intensiv"},
    labels={"minutes": "Min.", "seconds": "Sek.", "speed": "Stufe", "varoma": "Varoma"},
    source="builtin",
)
"""Snapshot of cookidoo.de (de-DE) on 2026-10-20, used when the page cannot be read."""


def _mode_example(name: ModeName, title: str, catalog: ModeCatalog) -> str:
    minutes = catalog.labels.get("minutes", "Min.")
    seconds = catalog.labels.get("seconds", "Sek.")
    speed = catalog.labels.get("speed", "Stufe")
    if name is ModeName.DOUGH:
        return f"{title}/2 {minutes}"
    if name is ModeName.TURBO:
        return f"{title}/1 {seconds}"
    if name is ModeName.BLEND:
        return f"{title}/1 {minutes}/{speed} 8"
    if name is ModeName.WARM_UP:
        return f"{title}/65°C/{speed} 1"
    if name is ModeName.RICE_COOKER:
        return f"[{title}]"
    if name is ModeName.STEAMING:
        accessory = catalog.steaming_accessories.get("Varoma", "im Varoma")
        return f"{title}/20 {minutes}/{speed} 1/{accessory}"
    if name is ModeName.BROWNING:
        power = catalog.browning_powers.get("Gentle", "Leicht")
        return f"{title}/10 {minutes}/160°C/{power}"
    return title


def _mode_limits(name: ModeName, catalog: ModeCatalog, variant: EditorVariant) -> str:
    catalog_speeds = set(catalog.speeds) if catalog.speeds else None
    catalog_temps = set(catalog.temperatures) if catalog.temperatures else None

    if name is ModeName.DOUGH:
        return f"{DOUGH_TIME_SECONDS[0]} s to {DOUGH_TIME_SECONDS[1] // 60} min"
    if name is ModeName.TURBO:
        times = " / ".join(catalog.turbo_times) if catalog.turbo_times else "0.5 / 1 / 2"
        if variant is EditorVariant.TM7 and catalog.pulse_counts:
            pulses = f"; optional pulses {catalog.pulse_counts[0]}x-{catalog.pulse_counts[-1]}x"
        else:
            pulses = ""
        return f"time {times} s{pulses}"
    if name is ModeName.BLEND:
        speeds = [s for s in BLEND_SPEEDS if catalog_speeds is None or s in catalog_speeds]
        return (
            f"speed {', '.join(speeds)}; "
            f"{BLEND_TIME_SECONDS[0]} s to {BLEND_TIME_SECONDS[1] // 60} min"
        )
    if name is ModeName.WARM_UP:
        temps = [t for t in WARM_UP_TEMPERATURES if catalog_temps is None or t in catalog_temps]
        speeds = [s for s in WARM_UP_SPEEDS if catalog_speeds is None or s in catalog_speeds]
        temp_range = f"{temps[0]}-{temps[-1]} °C" if temps else "37-90 °C"
        return f"{temp_range}; speed {', '.join(speeds)} (default soft)"
    if name is ModeName.RICE_COOKER:
        return "no values"
    if name is ModeName.STEAMING:
        speeds = [s for s in STEAMING_SPEEDS if catalog_speeds is None or s in catalog_speeds]
        accessories = (
            " / ".join(catalog.steaming_accessories.values())
            if catalog.steaming_accessories
            else "im Varoma / im Gareinsatz / in beidem"
        )
        default_acc = catalog.steaming_accessories.get("Varoma", "im Varoma")
        speed_range = f"{speeds[0]}-{speeds[-1]}" if speeds else "soft-5"
        return (
            f"speed {speed_range}, optional Linkslauf; {accessories} (default {default_acc}); "
            f"up to {MAX_TIME_SECONDS // 60} min"
        )
    if name is ModeName.BROWNING:
        temps = [t for t in BROWNING_TEMPERATURES if catalog_temps is None or t in catalog_temps]
        powers = (
            " / ".join(catalog.browning_powers.values())
            if catalog.browning_powers
            else "Leicht / Intensiv"
        )
        default_power = catalog.browning_powers.get("Gentle", "Leicht")
        temp_range = f"{temps[0]}-{temps[-1]} °C" if temps else "140-160 °C"
        return (
            f"{temp_range} in 5 °C steps; up to {BROWNING_TIME_SECONDS[1] // 60} min (default 10); "
            f"{powers} (default {default_power})"
        )
    return ""


def available_modes(catalog: ModeCatalog, variant: EditorVariant) -> AvailableModes:
    """Split the catalog into the modes usable in ``variant`` and those that are not."""
    known = {mode.value for mode in ModeName}
    spellings: list[ModeSpelling] = []
    unavailable: list[str] = []
    unsupported: list[str] = []
    for mode in catalog.modes:
        if mode.name not in known:
            unsupported.append(mode.title)
            continue
        name = ModeName(mode.name)
        if not mode_available(name, variant) or (
            mode.tm7_only and variant is not EditorVariant.TM7
        ):
            unavailable.append(mode.title)
            continue
        spellings.append(
            ModeSpelling(
                name=name,
                title=mode.title,
                example=_mode_example(name, mode.title, catalog),
                limits=_mode_limits(name, catalog, variant),
            )
        )
    tts_temps = [
        t for t in (catalog.temperatures or list(TTS_TEMPERATURES)) if t.isdigit() and int(t) <= 120
    ]
    return AvailableModes(
        editor_variant="TM7" if variant is EditorVariant.TM7 else "TM6",
        modes=spellings,
        unavailable=unavailable,
        unsupported=unsupported,
        tts_temperatures=tts_temps,
        varoma_as_tts=(
            varoma_is_temperature(variant)
            and (not catalog.temperatures or VAROMA_TEMPERATURE in catalog.temperatures)
        ),
        max_heating_speed=MAX_HEATING_SPEED,
        speeds=list(catalog.speeds),
        labels=dict(catalog.labels),
        source=catalog.source,
        note=catalog.note,
    )


__all__ = ["BUILTIN_CATALOG", "available_modes", "parse_editor_html"]
