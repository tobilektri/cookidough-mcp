"""Guided-cooking annotation inference for plain-text recipe steps.

When a step lacks explicit annotations, an `AnnotationInferrer` scans the
step text and produces a best-effort list of `StepAnnotation`s. Strategies
are conservative — emitting nothing is preferred over emitting wrong spans.

``Anbraten``, ``Dampfgaren``, ``Pürieren`` etc. as bare verbs are *not*
matched as MODE spans; the inferrer requires the canonical platform phrase
(``<n> Min./<temp> °C/(Leicht|Intensiv)`` for browning, ``<n>/Varoma/Stufe
<n>`` for steaming, ``<n> Min./Teigstufe`` for dough/knead) or the mode name
followed by its values (``Turbo/1 Sek.``, ``Pürieren/1 Min./Stufe 8``,
``[Reis kochen]``, see :class:`TitleModeStrategy`).

What a phrase becomes depends on the recipe's editor variant (see
:mod:`.editor_rules`): ``<n>/Varoma/Stufe <n>`` is ``MODE/steaming`` in the TM7
editor but a TTS with temperature ``varoma`` in the TM6 editor, and browning is
only inferred for the TM7 editor.

Soft speed (``Sanftrührstufe``, ``Stufe sanft``, ``speed soft``) is
recognised and emitted as a TTS span with ``speed="soft"``. The TM7
browning-mode stir pattern (``Anbratstufe`` / ``Bratstufe``) is recognised
and emitted as TTS with ``speed="anbrat"``. Reverse-blade direction
matches ``Linkslauf``, ``sens inverse``, ``reverse``, ``counterclockwise``
(with or without hyphen), and ``anticlockwise``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from .annotation_models import (
    BlendModeAnnotation,
    BlendModeData,
    BrowningModeAnnotation,
    BrowningModeData,
    BrowningPower,
    DoughModeAnnotation,
    DoughModeData,
    IngredientAnnotation,
    IngredientAnnotationData,
    MixDirection,
    ModeName,
    RiceCookerModeAnnotation,
    SteamingAccessory,
    SteamingModeAnnotation,
    SteamingModeData,
    StepAnnotation,
    StepAnnotationType,
    TemperatureData,
    TtsAnnotation,
    TtsAnnotationData,
    TurboModeAnnotation,
    TurboModeData,
    WarmUpModeAnnotation,
    WarmUpModeData,
)
from .editor_rules import (
    VAROMA_TEMPERATURE,
    EditorVariant,
    annotation_problem,
    editor_variant,
    varoma_is_temperature,
)
from .models import ModeCatalog

_TTS_PATTERN = re.compile(
    # Require at least one time component up front so a bare "/Stufe N"
    # cannot match and be dropped later by the runtime guard.
    r"(?=\d)"
    r"(?:(?P<minutes>\d+)\s*(?:Min\.?|minutes?|minuten?)\s*)?"
    r"(?:(?P<seconds>\d+)\s*(?:Sek\.?|sec\.?|seconds?|sekunden?)\s*)?"
    r"/\s*"
    r"(?:(?P<temperature>\d+)\s*°\s*C|(?P<varoma>Varoma))?"
    # The separator between temperature/varoma and reverse is independent
    # of whether either preceded — platform wording like "30 Sek./Linkslauf/
    # Stufe 2" omits temperature but still has the slash before the
    # reverse-blade token. Modelling the slash as its own optional segment
    # (rather than wired into the reverse group) lets both forms match.
    r"\s*/?\s*"
    r"(?:\b(?P<reverse>Linkslauf|sens\s+inverse|reverse|counter[-\s]?clockwise|anticlockwise)\b"
    r"|(?P<reverse_glyph>\ue003|↺))?"
    r"\s*/?\s*"
    r"(?:"
    # Canonical "Stufe N" / "speed N" with numeric or soft token.
    r"\b(?:Stufe|speed|level)\b\s*(?P<speed>\d+(?:[.,]\d+)?|sanft\b|soft\b|Sanftrühren\b)"
    r"|"
    # Editor glyph form "Stufe \ue002" (soft stir).
    r"\b(?:Stufe|speed|level)\b\s*(?P<soft_glyph>\ue002)"
    r"|"
    # German compound shorthand that already carries the "soft" meaning.
    r"\b(?P<soft_compound>Sanftrührstufe)\b"
    r"|"
    # TM7 browning-mode stir pattern (``Anbratstufe`` / ``Bratstufe``).
    # Emitted as TTS with ``speed="anbrat"`` so the wire payload stays
    # distinguishable from a normal numeric speed and from soft mode.
    r"\b(?P<brown_compound>Anbratstufe|Bratstufe)\b"
    r")"
    # Platform and LLM-generated wording is inconsistent about where the
    # reverse-blade indicator sits relative to the speed: both
    # ``/Linkslauf/Stufe 1`` (canonical, captured by ``reverse`` above) and
    # ``/Stufe 1/Linkslauf`` (frequent in modern TM7 recipes) appear. We
    # try a trailing slot too so the span and direction are preserved
    # either way.
    r"(?:\s*/?\s*(?:\b(?P<reverse_after>Linkslauf|sens\s+inverse|reverse|counter[-\s]?clockwise|anticlockwise)\b|(?P<reverse_after_glyph>\ue003|↺)))?",
    re.IGNORECASE,
)

_SOFT_SPEED_TOKENS = frozenset({"sanft", "soft", "sanftrühren"})
_SOFT_SPEED = "soft"
_BROWN_SPEED = "anbrat"

_BROWNING_PATTERN = re.compile(
    r"(?P<minutes>\d+)\s*Min\.?"
    r"\s*/\s*(?P<temperature>\d+)\s*°\s*C"
    r"\s*/\s*(?P<power>Leicht|Intensiv|Gentle|Intense)",
    re.IGNORECASE,
)

_DOUGH_PATTERN = re.compile(
    r"(?P<minutes>\d+)\s*(?:Min\.?|minutes?|minuten?)"
    r"\s*/\s*"
    r"\b(?:Teigstufe|Stufe\s+Teig|dough\s+mode|knead(?:ing)?\s+mode)\b",
    re.IGNORECASE,
)

_SECONDS_PER_MINUTE = 60
_BROWNING_TEMPERATURES = frozenset({"140", "145", "150", "155", "160"})
_BROWNING_TIME_RANGE_SECONDS = (1, 1800)

# Unit tokens that may precede the head noun of an ingredient line. Matched
# case-insensitively, with an optional trailing period stripped before lookup.
# Multi-locale coverage (DE/EN/FR/IT/ES/NL) follows the platform's supported
# storefronts. Generic adjectives ("groß", "klein", "frisch", "fresh", "fresco")
# are *not* listed because we only want to drop a unit, never an adjective that
# is actually part of the head noun.
_INGREDIENT_UNIT_TOKENS = frozenset(
    {
        "g", "gr", "gramm", "kg", "kilogramm", "mg", "ml", "milliliter",
        "cl", "l", "liter", "dl",
        "el", "esslöffel", "tl", "teelöffel", "msp", "messerspitze",
        "messerspitzen", "prise", "prisen", "schuss", "spritzer", "tropfen",
        "handvoll", "klacks", "schluck",
        "stk", "stück", "stücke", "pck", "päckchen", "pkg", "packung",
        "packungen", "dose", "dosen", "becher", "tasse", "tassen", "glas",
        "gläser", "tüte", "tüten", "beutel", "schale", "schalen", "tafel",
        "tafeln", "riegel", "block", "blöcke", "kanne", "kannen", "kelle",
        "kellen", "karton", "kartons", "flasche", "flaschen", "kugel",
        "kugeln", "portion", "portionen", "würfel", "schälchen", "schüssel",
        "bund", "bünde", "bündel", "sträußchen", "strauß", "zweig", "zweige",
        "stiel", "stiele", "stängel", "stange", "stangen", "blatt", "blätter",
        "scheibe", "scheiben", "kopf", "köpfe", "zehe", "zehen", "knolle",
        "knollen", "rispe", "rispen", "büschel", "körner", "flocken", "ähre",
        "ähren",
        "oz", "lb", "lbs", "fl",
        "tsp", "tbsp", "tbs", "pinch", "pinches", "dash", "dashes", "drop",
        "drops", "handful", "knob",
        "can", "cans", "jar", "jars", "packet", "packets", "bag", "bags",
        "box", "boxes", "carton", "cartons", "bottle", "bottles", "cup",
        "cups", "glass", "glasses", "stick", "sticks", "slice", "slices",
        "piece", "pieces", "blocks", "loaf", "loaves",
        "bunch", "bunches", "sprig", "sprigs", "stalk", "stalks", "stem",
        "stems", "clove", "cloves", "head", "heads", "leaf", "leaves",
        "gramme", "grammes", "litre", "litres",
        "cuillère", "cuillères", "cuillerée", "cuillerées", "càs", "càc",
        "pincée", "pincées", "goutte", "gouttes", "poignée", "poignées",
        "boîte", "boîtes", "sachet", "sachets", "paquet", "paquets", "verre",
        "verres", "bouteille", "bouteilles", "pot", "pots", "bocal", "bocaux",
        "tranche", "tranches", "morceau", "morceaux", "tablette", "tablettes",
        "botte", "bottes", "brin", "brins", "branche", "branches", "gousse",
        "gousses", "tige", "tiges", "feuille", "feuilles", "tête", "têtes",
        "bouquet", "bouquets", "grappe", "grappes",
        "grammo", "grammi", "litro", "litri",
        "cucchiaio", "cucchiai", "cucchiaino", "cucchiaini", "pizzico",
        "pizzichi", "manciata", "manciate", "goccia", "gocce",
        "scatola", "scatole", "barattolo", "barattoli", "bustina", "bustine",
        "confezione", "confezioni", "bicchiere", "bicchieri", "tazza", "tazze",
        "bottiglia", "bottiglie", "vasetto", "vasetti", "fetta", "fette",
        "pezzo", "pezzi", "tavoletta", "tavolette",
        "mazzo", "mazzi", "mazzetto", "mazzetti", "ramo", "rami", "rametto",
        "rametti", "spicchio", "spicchi", "gambo", "gambi", "foglia", "foglie",
        "testa", "teste", "grappolo", "grappoli", "ciuffo", "ciuffi",
        "gramo", "gramos", "litros",
        "cucharada", "cucharadas", "cucharadita", "cucharaditas", "pizca",
        "pizcas", "puñado", "puñados", "gota", "gotas", "chorro", "chorros",
        "lata", "latas", "bote", "botes", "sobre", "sobres", "paquete",
        "paquetes", "vaso", "vasos", "taza", "tazas", "botella", "botellas",
        "frasco", "frascos", "tableta", "tabletas", "rodaja", "rodajas",
        "trozo", "trozos",
        "manojo", "manojos", "rama", "ramas", "ramita", "ramitas", "diente",
        "dientes", "tallo", "tallos", "hoja", "hojas", "cabeza", "cabezas",
        "racimo", "racimos",
        "gram", "kilo",
        "eetlepel", "eetlepels", "theelepel", "theelepels", "snufje",
        "snufjes", "scheutje", "scheutjes", "handje", "handjes",
        "blikje", "blikjes", "blik", "blikken", "zakje", "zakjes", "pakje",
        "pakjes", "pak", "pakken", "fles", "flessen", "glazen",
        "kop", "koppen", "kopje", "kopjes", "plak", "plakken", "stuk",
        "stukken", "reep", "repen",
        "bos", "bosjes", "bosje", "tak", "takken", "takje", "takjes", "teen",
        "tenen", "blad", "bladen", "bladeren", "stengel", "stengels", "krop",
        "kroppen",
    }
)  # fmt: skip

# Linker / preposition words that follow a unit in many Romance languages and
# in English. After unit stripping, one such word is consumed greedily so that
# ``1 cuillère de farine`` reduces to head ``farine``. Articles like ``la`` /
# ``les`` are deliberately *not* listed — they are too short and would risk
# truncating two-word ingredient names.
_INGREDIENT_LINKER_TOKENS = frozenset(
    {
        "de", "du", "des", "di", "dei", "del", "dello", "della", "delle",
        "degli", "of", "van",
    }
)  # fmt: skip

# Quantity prefix: an integer/decimal (with optional fraction-slash or range
# dash), or a Unicode vulgar fraction, optionally followed by a mixed-fraction
# component. Covers ``1``, ``1,5``, ``1.5``, ``1/4``, ``2-3``, ``½``, ``1 ½``.
_VULGAR_FRACTIONS = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
_INGREDIENT_PAREN_PATTERN = re.compile(r"\([^)]*\)")
_INGREDIENT_QUANTITY_PATTERN = re.compile(
    r"^\s*"
    rf"(?:\d+(?:[.,/\-]\d+)?|[{_VULGAR_FRACTIONS}])"
    rf"(?:\s+[{_VULGAR_FRACTIONS}])?"
    r"\s*"
)
# Match the next whitespace-separated word. ``[^\W\d_]`` is "Unicode letter"
# (re's word class minus digits and underscore), so French/Italian/Spanish/
# Dutch accented forms (``cuillère``, ``boîte``, ``puñado``, ...) all parse.
_INGREDIENT_UNIT_HEAD_PATTERN = re.compile(r"^([^\W\d_]+)\.?\s+(.+)$")

# Minimum head length above which compound-suffix matching kicks in (``\w*``).
# Below it, only known German plural / case suffixes are accepted to avoid
# matching unrelated short words (e.g. ``Ei`` → ``Eintopf``).
_INGREDIENT_COMPOUND_MIN_LENGTH = 5
_INGREDIENT_SHORT_SUFFIX_MIN_LENGTH = 3
# German noun inflection endings ordered longest-first so the regex prefers
# the most specific match. ``\b<head>(?:nen|ern|en|...)?\b`` then catches
# ``Zwiebel`` → ``Zwiebeln`` without over-extending into unrelated text.
_GERMAN_NOUN_SUFFIXES = ("nen", "ern", "en", "er", "es", "n", "s", "e")

# Alternation of every known unit token, sorted longest-first so the regex
# engine prefers a multi-char unit over a substring that happens to match a
# shorter one. Used inside the optional quantity prefix of the match pattern.
_UNIT_ALTERNATION = "|".join(
    re.escape(u) for u in sorted(_INGREDIENT_UNIT_TOKENS, key=len, reverse=True)
)

# Optional ``<quantity> [<unit>]`` prefix that the match pattern can absorb
# before the head. The unit is itself optional so count-only quantities work
# (``1 Ei``, ``2 Zwiebeln`` in step text). ``[.,/-]`` covers ``1,5``, ``1.5``,
# ``1/4`` and ranges like ``2-3``.
_QUANTITY_PREFIX = (
    rf"(?:\d+(?:[.,/\-]\d+)?|[{_VULGAR_FRACTIONS}])"
    rf"(?:\s+[{_VULGAR_FRACTIONS}])?"
)

# Portion words that may *end* a German compound ingredient name (e.g.
# ``Spargelstücke`` = ``Spargel`` + ``stücke``, ``Ziegenkäsescheiben`` =
# ``Ziegenkäse`` + ``scheiben``). When the primary head ends with one of
# these and the remainder is long enough to still trigger compound-prefix
# matching, the parser also yields the shorter form as a secondary head.
# Length >= 5 chars keeps common bare-unit tokens (``g``, ``ml``, ``EL``)
# out of the suffix list — those should never be stripped from a head.
_COMPOUND_PORTION_SUFFIXES = tuple(
    sorted(
        (u for u in _INGREDIENT_UNIT_TOKENS if len(u) >= _INGREDIENT_COMPOUND_MIN_LENGTH),
        key=len,
        reverse=True,
    )
)


class AnnotationStrategy(Protocol):
    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]: ...


class BrowningStrategy:
    """Detects ``<n> Min./<temp> °C/(Leicht|Intensiv)`` spans and emits MODE/BROWNING.

    The platform only accepts a small whitelist of browning temperatures
    (140..160 °C in 5 °C steps); spans outside that range are skipped.
    """

    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        del ingredients
        annotations: list[StepAnnotation] = []
        for match in _BROWNING_PATTERN.finditer(text):
            seconds = int(match.group("minutes")) * _SECONDS_PER_MINUTE
            low, high = _BROWNING_TIME_RANGE_SECONDS
            if not low <= seconds <= high:
                continue
            temperature_value = match.group("temperature")
            if temperature_value not in _BROWNING_TEMPERATURES:
                continue
            annotations.append(
                BrowningModeAnnotation(
                    data=BrowningModeData(
                        time=seconds,
                        temperature=TemperatureData(value=temperature_value),
                        power=_browning_power(match.group("power")),
                    ),
                    offset=match.start(),
                    length=match.end() - match.start(),
                )
            )
        return annotations


class TtsStrategy:
    """Detects ``<time>/Stufe <speed>`` spans, optionally carrying temperature.

    A Varoma span is emitted as ``MODE/STEAMING`` for the TM7 editor and as a
    ``TTS`` with temperature ``varoma`` for the TM6 editor; everything else with
    an explicit time + speed becomes a ``TTS`` annotation. The optional
    ``°C`` / ``Linkslauf`` blocks are captured but not required.
    """

    def __init__(self, variant: EditorVariant = EditorVariant.TM7) -> None:
        self._variant = variant

    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        del ingredients
        annotations: list[StepAnnotation] = []
        for match in _TTS_PATTERN.finditer(text):
            total_seconds = _combined_time_seconds(match.group("minutes"), match.group("seconds"))
            if total_seconds <= 0:
                continue
            speed = _resolve_speed(
                match.group("speed"),
                match.group("soft_compound"),
                match.group("soft_glyph"),
                match.group("brown_compound"),
            )
            offset = match.start()
            length = match.end() - match.start()
            reverse_matched = bool(
                match.group("reverse")
                or match.group("reverse_glyph")
                or match.group("reverse_after")
                or match.group("reverse_after_glyph")
            )
            varoma = bool(match.group("varoma"))
            if varoma and not varoma_is_temperature(self._variant):
                # Steaming.direction is required (defaults to CW). Linkslauf
                # flips it to CCW; absent reverse keeps the CW default.
                annotations.append(
                    SteamingModeAnnotation(
                        data=SteamingModeData(
                            time=total_seconds,
                            speed=speed,
                            direction=(
                                MixDirection.COUNTER_CLOCKWISE
                                if reverse_matched
                                else MixDirection.CLOCKWISE
                            ),
                        ),
                        offset=offset,
                        length=length,
                    )
                )
                continue
            temperature_value = VAROMA_TEMPERATURE if varoma else match.group("temperature")
            temperature = (
                TemperatureData(value=temperature_value) if temperature_value is not None else None
            )
            annotations.append(
                TtsAnnotation(
                    data=TtsAnnotationData(
                        speed=speed,
                        time=total_seconds,
                        temperature=temperature,
                        # TTS.direction is optional — only set on reverse-blade,
                        # otherwise the wire payload omits the field entirely.
                        direction=MixDirection.COUNTER_CLOCKWISE if reverse_matched else None,
                    ),
                    offset=offset,
                    length=length,
                )
            )
        return annotations


class DoughStrategy:
    """Detects ``<n> Min./Teigstufe`` spans and emits ``MODE/dough``.

    The dough/knead mode has no temperature or speed parameters — the
    span only carries a duration. The pattern is intentionally narrow
    (``Teigstufe``, ``Stufe Teig``, English ``dough mode`` / ``knead mode``)
    to avoid matching unrelated dough references in prose.
    """

    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        del ingredients
        annotations: list[StepAnnotation] = []
        for match in _DOUGH_PATTERN.finditer(text):
            seconds = int(match.group("minutes")) * _SECONDS_PER_MINUTE
            annotations.append(
                DoughModeAnnotation(
                    data=DoughModeData(time=seconds),
                    offset=match.start(),
                    length=match.end() - match.start(),
                )
            )
        return annotations


_TITLE_ALIASES: dict[ModeName, tuple[str, ...]] = {
    ModeName.DOUGH: ("Teig kneten", "Teigstufe", "Teigmodus", "Kneten", "Dough", "Knead"),
    ModeName.TURBO: ("Turbo",),
    ModeName.BLEND: ("Pürieren", "Blend"),
    ModeName.WARM_UP: ("Erwärmen", "Warm up", "Warm-up"),
    ModeName.RICE_COOKER: ("Reis kochen", "Rice cooker"),
    ModeName.STEAMING: ("Dampfgaren", "Steaming"),
    ModeName.BROWNING: ("Anbraten", "Browning"),
}
_TITLE_TO_MODE = {
    title.casefold(): mode for mode, titles in _TITLE_ALIASES.items() for title in titles
}
_MODE_GLYPH_CHARS = "\ue001\ue00b\ue01e\ue019\ue00d\ue008\ue026"

_BASE_TOKEN_PATTERNS: dict[str, str] = {
    "time": (
        r"(?:(?P<minutes>\d+)\s*(?:Min\.?|minutes?|minuten?)"
        r"(?:\s*(?P<seconds>\d+)\s*(?:Sek\.?|seconds?|sekunden?))?"
        r"|(?P<only_seconds>\d+(?:[.,]5)?)\s*(?:Sek\.?|sec\.?|seconds?|sekunden?))"
    ),
    "temperature": r"(?P<temperature>\d{2,3})\s*°\s*C",
    "speed": (
        r"(?:(?:Stufe|speed|level)\s*(?P<speed>\d+(?:[.,]5)?|sanft|soft|Sanftrühren|\ue002)"
        r"|(?P<soft>Sanftrührstufe))"
    ),
    "reverse": r"Linkslauf|sens\s+inverse|reverse|counter[-\s]?clockwise|anticlockwise|\ue003|↺",
    "pulses": r"(?P<pulses>\d+)\s*(?:x|\u00d7|-?mal|times)",
}

_BUILTIN_ACCESSORIES: dict[str, SteamingAccessory] = {
    "varoma": SteamingAccessory.VAROMA,
    "im varoma": SteamingAccessory.VAROMA,
    "in the varoma": SteamingAccessory.VAROMA,
    "gareinsatz": SteamingAccessory.SIMMERING_BASKET,
    "im gareinsatz": SteamingAccessory.SIMMERING_BASKET,
    "simmeringbasket": SteamingAccessory.SIMMERING_BASKET,
    "simmering basket": SteamingAccessory.SIMMERING_BASKET,
    "in the simmering basket": SteamingAccessory.SIMMERING_BASKET,
    "beidem": SteamingAccessory.VAROMA_AND_SIMMERING_BASKET,
    "in beidem": SteamingAccessory.VAROMA_AND_SIMMERING_BASKET,
    "varomaandsimmeringbasket": SteamingAccessory.VAROMA_AND_SIMMERING_BASKET,
    "both": SteamingAccessory.VAROMA_AND_SIMMERING_BASKET,
    "in both": SteamingAccessory.VAROMA_AND_SIMMERING_BASKET,
}
_BUILTIN_POWERS: dict[str, BrowningPower] = {
    "leicht": BrowningPower.GENTLE,
    "gentle": BrowningPower.GENTLE,
    "intensiv": BrowningPower.INTENSE,
    "intense": BrowningPower.INTENSE,
}
_DEFAULT_BROWNING_SECONDS = 600


def _alternation(words: Iterable[str]) -> str:
    return "|".join(
        re.escape(word).replace(r"\ ", r"\s+")
        for word in sorted(set(words), key=len, reverse=True)
        if word
    )


@lru_cache(maxsize=16)
def _compiled_mode_patterns(
    titles: tuple[str, ...],
    accessory_words: tuple[str, ...],
    power_words: tuple[str, ...],
) -> tuple[re.Pattern[str], dict[str, re.Pattern[str]]]:
    token_strings = dict(_BASE_TOKEN_PATTERNS)
    if accessory_words:
        token_strings["accessory"] = rf"(?P<accessory>{_alternation(accessory_words)})"
    if power_words:
        token_strings["power"] = rf"(?P<power>{_alternation(power_words)})"
    compiled_tokens = {
        kind: re.compile(pattern, re.IGNORECASE) for kind, pattern in token_strings.items()
    }
    token_alternation = "|".join(
        re.sub(r"\(\?P<\w+>", "(?:", pattern) for pattern in token_strings.values()
    )
    main_pattern = re.compile(
        rf"(?P<open>\[\s*)?(?<![\w-])(?P<title>{_alternation(titles)})(?![\w-])"
        rf"(?P<glyph>\s*[{_MODE_GLYPH_CHARS}])?"
        rf"(?P<params>(?:\s*/\s*(?:{token_alternation}))*)"
        r"(?(open)\s*\])",
        re.IGNORECASE,
    )
    return main_pattern, compiled_tokens


@dataclass(frozen=True)
class _RejectedSpan:
    offset: int
    length: int
    reason: str
    is_mode: bool = False


class TitleModeStrategy:
    """Detects modes written as their name followed by ``/``-separated values.

    ``Teig kneten/2 Min.``, ``Turbo/0,5 Sek.`` (TM7 also ``Turbo/1 Sek./3x``),
    ``Pürieren/1 Min./Stufe 8``, ``Erwärmen/65°C/Stufe 1``,
    ``Dampfgaren/20 Min./Stufe 1/im Varoma`` and ``Anbraten/10 Min./160°C/Leicht``,
    plus English names and editor-formatted glyphs. A name without values is only
    a mode when it is bracketed (``[Reis kochen]``) or carries a mode glyph, so
    prose like "den Reis kochen" stays text. ``extra_titles``, ``extra_accessories``
    and ``extra_powers`` add the platform's own localised names from the live catalog.
    """

    def __init__(
        self,
        extra_titles: Mapping[str, ModeName] | None = None,
        extra_accessories: Mapping[str, str] | None = None,
        extra_powers: Mapping[str, str] | None = None,
    ) -> None:
        self._titles = {
            **_TITLE_TO_MODE,
            **{title.casefold(): mode for title, mode in (extra_titles or {}).items()},
        }
        self._accessories = dict(_BUILTIN_ACCESSORIES)
        for key, title in (extra_accessories or {}).items():
            try:
                enum_val = SteamingAccessory(key)
            except ValueError:
                continue
            self._accessories[key.casefold()] = enum_val
            if title.strip():
                self._accessories[re.sub(r"\s+", " ", title.strip()).casefold()] = enum_val
        self._powers = dict(_BUILTIN_POWERS)
        for key, title in (extra_powers or {}).items():
            try:
                power_val = BrowningPower(key)
            except ValueError:
                continue
            self._powers[key.casefold()] = power_val
            if title.strip():
                self._powers[re.sub(r"\s+", " ", title.strip()).casefold()] = power_val

        self._pattern, self._token_patterns = _compiled_mode_patterns(
            tuple(sorted(self._titles)),
            tuple(sorted(self._accessories)),
            tuple(sorted(self._powers)),
        )

    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        return self.detect_checked(text, ingredients)[0]

    def detect_checked(
        self, text: str, ingredients: Sequence[str]
    ) -> tuple[list[StepAnnotation], list[_RejectedSpan]]:
        del ingredients
        annotations: list[StepAnnotation] = []
        rejected: list[_RejectedSpan] = []
        for match in self._pattern.finditer(text):
            params = match.group("params")
            if not params and not match.group("open") and not match.group("glyph"):
                continue
            raw_title = match.group("title")
            mode = self._titles[re.sub(r"\s+", " ", raw_title).casefold()]
            values = _parse_mode_values(params, self._token_patterns)
            if isinstance(values, str):
                rejected.append(
                    _RejectedSpan(
                        offset=match.start(),
                        length=match.end() - match.start(),
                        reason=values,
                        is_mode=True,
                    )
                )
                continue
            built = _mode_annotation(
                mode,
                raw_title,
                values,
                offset=match.start(),
                length=match.end() - match.start(),
                accessories=self._accessories,
                powers=self._powers,
            )
            if isinstance(built, str):
                rejected.append(
                    _RejectedSpan(
                        offset=match.start(),
                        length=match.end() - match.start(),
                        reason=built,
                        is_mode=True,
                    )
                )
                continue
            annotations.append(built)
        return annotations, rejected


def _parse_mode_values(
    params: str, token_patterns: Mapping[str, re.Pattern[str]]
) -> dict[str, re.Match[str]] | str:
    found: dict[str, re.Match[str]] = {}
    for piece in (part.strip() for part in params.split("/")):
        if not piece:
            continue
        for kind, pattern in token_patterns.items():
            match = pattern.fullmatch(piece)
            if match is not None:
                if kind in found:
                    return f"{piece!r} is given twice"
                found[kind] = match
                break
        else:
            return f"{piece!r} is not understood"
    return found


def _token_seconds(match: re.Match[str]) -> float:
    only_seconds = match.group("only_seconds")
    if only_seconds is not None:
        return float(only_seconds.replace(",", "."))
    return _combined_time_seconds(match.group("minutes"), match.group("seconds"))


def _token_speed(match: re.Match[str]) -> str:
    speed = match.group("speed")
    if speed is None or speed == "\ue002" or speed.lower() in _SOFT_SPEED_TOKENS:
        return _SOFT_SPEED
    return speed.replace(",", ".").removesuffix(".0")


_MODE_ALLOWED_PARAMS: dict[ModeName, frozenset[str]] = {
    ModeName.DOUGH: frozenset({"time"}),
    ModeName.TURBO: frozenset({"time", "pulses"}),
    ModeName.BLEND: frozenset({"time", "speed"}),
    ModeName.WARM_UP: frozenset({"temperature", "speed"}),
    ModeName.RICE_COOKER: frozenset(),
    ModeName.STEAMING: frozenset({"time", "speed", "reverse", "accessory"}),
    ModeName.BROWNING: frozenset({"time", "temperature", "power"}),
}

_MODE_REQUIRED_PARAMS: dict[ModeName, frozenset[str]] = {
    ModeName.DOUGH: frozenset({"time"}),
    ModeName.TURBO: frozenset({"time"}),
    ModeName.BLEND: frozenset({"time", "speed"}),
    ModeName.WARM_UP: frozenset({"temperature"}),
    ModeName.RICE_COOKER: frozenset(),
    ModeName.STEAMING: frozenset({"time", "speed"}),
    ModeName.BROWNING: frozenset({"temperature"}),
}


def _mode_annotation(
    mode: ModeName,
    title: str,
    values: dict[str, re.Match[str]],
    offset: int,
    length: int,
    accessories: Mapping[str, SteamingAccessory],
    powers: Mapping[str, BrowningPower],
) -> StepAnnotation | str:
    not_allowed = sorted(kind for kind in values if kind not in _MODE_ALLOWED_PARAMS[mode])
    if not_allowed:
        return f"{title!r} takes no {' or '.join(not_allowed)}"
    missing = sorted(kind for kind in _MODE_REQUIRED_PARAMS[mode] if kind not in values)
    if missing:
        return f"{title!r} needs {' and '.join(missing)}"

    time = _token_seconds(values["time"]) if "time" in values else None
    speed = _token_speed(values["speed"]) if "speed" in values else None
    temperature = (
        TemperatureData(value=values["temperature"].group("temperature"))
        if "temperature" in values
        else None
    )

    if mode is ModeName.DOUGH:
        assert time is not None
        if not time.is_integer() or time <= 0:
            return f"{title!r} time must be whole seconds"
        return DoughModeAnnotation(data=DoughModeData(time=int(time)), offset=offset, length=length)
    if mode is ModeName.TURBO:
        assert time is not None
        if time <= 0:
            return f"{title!r} time must be positive"
        pulses = values["pulses"].group("pulses") if "pulses" in values else None
        return TurboModeAnnotation(
            data=TurboModeData(time=time, pulseCount=int(pulses) if pulses else None),
            offset=offset,
            length=length,
        )
    if mode is ModeName.BLEND:
        assert time is not None
        assert speed is not None
        if not time.is_integer() or time <= 0:
            return f"{title!r} time must be whole seconds"
        return BlendModeAnnotation(
            data=BlendModeData(speed=speed, time=int(time)), offset=offset, length=length
        )
    if mode is ModeName.WARM_UP:
        assert temperature is not None
        return WarmUpModeAnnotation(
            data=WarmUpModeData(speed=speed or _SOFT_SPEED, temperature=temperature),
            offset=offset,
            length=length,
        )
    if mode is ModeName.RICE_COOKER:
        return RiceCookerModeAnnotation(offset=offset, length=length)
    if mode is ModeName.STEAMING:
        assert time is not None
        assert speed is not None
        if not time.is_integer() or time <= 0:
            return f"{title!r} time must be whole seconds"
        raw_acc = values["accessory"].group("accessory") if "accessory" in values else "varoma"
        acc_key = re.sub(r"\s+", " ", raw_acc).casefold()
        return SteamingModeAnnotation(
            data=SteamingModeData(
                time=int(time),
                speed=speed,
                direction=(
                    MixDirection.COUNTER_CLOCKWISE
                    if "reverse" in values
                    else MixDirection.CLOCKWISE
                ),
                accessory=accessories[acc_key],
            ),
            offset=offset,
            length=length,
        )
    if mode is ModeName.BROWNING:
        assert temperature is not None
        if time is not None and (not time.is_integer() or time <= 0):
            return f"{title!r} time must be whole seconds"
        raw_power = values["power"].group("power") if "power" in values else "Gentle"
        power_key = re.sub(r"\s+", " ", raw_power).casefold()
        return BrowningModeAnnotation(
            data=BrowningModeData(
                time=int(time) if time is not None else _DEFAULT_BROWNING_SECONDS,
                temperature=temperature,
                power=powers.get(power_key, _browning_power(raw_power)),
            ),
            offset=offset,
            length=length,
        )
    return f"unsupported mode {mode!r}"


def _is_standalone_span(text: str, start: int, end: int) -> bool:
    """True if ``text[start:end]`` does not start or end inside a word or number."""
    inner = text[start:end]
    if not inner:
        return False
    if start > 0 and inner[0].isalnum() and text[start - 1].isalnum():
        return False
    return not (end < len(text) and inner[-1].isalnum() and text[end].isalnum())


class IngredientStrategy:
    """Annotates ingredient-list mentions inside step text.

    First links verbatim standalone occurrences of each ingredient line (longest
    first, matching the Cookidoo editor exactly). For any remaining mentions,
    extracts candidate noun heads (stripping quantity/unit/parentheses plus
    portion-word and adjective-noun secondary heads) with length-gated matching
    and optional inline quantity absorption.

    The ``description`` of the emitted annotation is always the **full canonical
    ingredient line**, not the matched substring.
    """

    def detect(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        annotations: list[StepAnnotation] = []
        verbatim_taken: list[tuple[int, int]] = []

        # Pass 1: verbatim standalone matches (longest ingredient wins overlaps).
        for ingredient in sorted({i for i in ingredients if i.strip()}, key=len, reverse=True):
            position = 0
            while (start := text.find(ingredient, position)) != -1:
                end = start + len(ingredient)
                position = start + 1
                if not _is_standalone_span(text, start, end):
                    continue
                if any(
                    start < taken_end and end > taken_start
                    for taken_start, taken_end in verbatim_taken
                ):
                    continue
                verbatim_taken.append((start, end))
                annotations.append(
                    IngredientAnnotation(
                        data=IngredientAnnotationData(description=ingredient),
                        offset=start,
                        length=len(ingredient),
                    )
                )
                position = end

        # Pass 2: head-noun & compound-prefix fallback for mentions not already
        # covered by a verbatim span.
        for ingredient in ingredients:
            seen_spans: set[tuple[int, int]] = set()
            for head in _extract_ingredient_heads(ingredient):
                pattern = re.compile(_ingredient_match_pattern(head), re.IGNORECASE)
                for match in pattern.finditer(text):
                    start, end = match.start(), match.end()
                    if any(
                        start < taken_end and end > taken_start
                        for taken_start, taken_end in verbatim_taken
                    ):
                        continue
                    span = (start, end - start)
                    if span in seen_spans:
                        continue
                    seen_spans.add(span)
                    annotations.append(
                        IngredientAnnotation(
                            data=IngredientAnnotationData(description=ingredient),
                            offset=start,
                            length=end - start,
                        )
                    )
        return annotations


@dataclass(frozen=True)
class RejectedAnnotation:
    """A recognised setting the platform's editor could not produce, with the reason."""

    span: str
    reason: str


class AnnotationInferrer:
    """Aggregates annotation strategies, drops what the editor cannot produce and overlaps."""

    def __init__(
        self,
        strategies: tuple[AnnotationStrategy, ...] | None = None,
        variant: EditorVariant = EditorVariant.TM7,
        offered: frozenset[ModeName] | None = None,
        catalog: ModeCatalog | None = None,
    ) -> None:
        self._variant = variant
        self._offered = offered
        self._catalog = catalog
        self._strategies = strategies if strategies is not None else default_strategies(variant)

    @classmethod
    def for_tools(
        cls, tools: Iterable[str], catalog: ModeCatalog | None = None
    ) -> AnnotationInferrer:
        """Inferrer for a recipe with these ``tools``, following its editor variant.

        With a ``catalog`` the platform's own mode names, accessories and
        browning powers are recognised too, and modes the platform no longer
        offers are rejected.
        """
        variant = editor_variant(tools)
        if catalog is None:
            return cls(default_strategies(variant), variant)
        known = {mode.value for mode in ModeName}
        titles = {m.title: ModeName(m.name) for m in catalog.modes if m.name in known}
        return cls(
            default_strategies(
                variant,
                extra_titles=titles,
                extra_accessories=catalog.steaming_accessories,
                extra_powers=catalog.browning_powers,
            ),
            variant,
            offered=frozenset(titles.values()),
            catalog=catalog,
        )

    def infer(self, text: str, ingredients: Sequence[str]) -> list[StepAnnotation]:
        return self.infer_checked(text, ingredients)[0]

    def infer_checked(
        self, text: str, ingredients: Sequence[str]
    ) -> tuple[list[StepAnnotation], list[RejectedAnnotation]]:
        """Return the usable annotations and the recognised settings that were dropped."""
        candidates: list[StepAnnotation] = []
        invalid: list[_RejectedSpan] = []
        for strategy in self._strategies:
            if isinstance(strategy, TitleModeStrategy):
                detected, strategy_rejected = strategy.detect_checked(text, ingredients)
                invalid.extend(strategy_rejected)
            else:
                detected = strategy.detect(text, ingredients)
            for annotation in detected:
                problem = self._problem(annotation)
                if problem is None:
                    candidates.append(annotation)
                else:
                    invalid.append(
                        _RejectedSpan(
                            offset=annotation.offset,
                            length=annotation.length,
                            reason=problem,
                            is_mode=annotation.type == StepAnnotationType.MODE,
                        )
                    )
        # A mode the editor cannot produce must not leave its inner time/speed
        # behind as a TTS ("Dampfgaren/20 Min./Stufe 1" on a TM6 recipe, or
        # "Teig kneten/2 Min./Stufe 3").
        rejected_modes = [span for span in invalid if span.is_mode]
        candidates = [
            a
            for a in candidates
            if a.type == StepAnnotationType.INGREDIENT
            or not any(_overlaps_span(a, span) for span in rejected_modes)
        ]
        accepted = _drop_overlaps(candidates)
        rejected = [
            RejectedAnnotation(text[span.offset : span.offset + span.length], span.reason)
            for span in invalid
            if not any(_overlaps_span(other, span) for other in accepted)
        ]
        return accepted, rejected

    def _problem(self, annotation: StepAnnotation) -> str | None:
        mode = getattr(annotation, "name", None)
        if self._offered is not None and isinstance(mode, ModeName) and mode not in self._offered:
            return f"the platform no longer offers the {mode} mode"
        return annotation_problem(annotation, self._variant, self._catalog)


def default_strategies(
    variant: EditorVariant = EditorVariant.TM7,
    extra_titles: Mapping[str, ModeName] | None = None,
    extra_accessories: Mapping[str, str] | None = None,
    extra_powers: Mapping[str, str] | None = None,
) -> tuple[AnnotationStrategy, ...]:
    """Return the default strategy set for an editor variant.

    Order matters only for the overlap tie-breaker: MODE strategies
    (BROWNING, DOUGH) are checked before TTS so that a MODE span wins over
    any partial TTS match starting at the same offset. Browning exists in
    the TM7 editor only.
    """
    mode_strategies: tuple[AnnotationStrategy, ...] = (
        (BrowningStrategy(), DoughStrategy())
        if variant is EditorVariant.TM7
        else (DoughStrategy(),)
    )
    return (
        TitleModeStrategy(extra_titles, extra_accessories, extra_powers),
        *mode_strategies,
        IngredientStrategy(),
        TtsStrategy(variant),
    )


def _combined_time_seconds(minutes: str | None, seconds: str | None) -> int:
    return (int(minutes) if minutes else 0) * _SECONDS_PER_MINUTE + (int(seconds) if seconds else 0)


def _ingredient_match_pattern(head: str) -> str:
    """Build the length-gated regex pattern for an ingredient head.

    The leading ``\\b`` is always strict — a head never matches as the
    suffix of a compound. The pattern optionally consumes a ``<quantity>
    [<unit>]`` prefix when one immediately precedes the head in the step
    text, so the annotated span includes the measurement. The trailing
    edge is gated:

    - ``>= 5`` chars: any word-character continuation (compound prefix).
    - ``3-4`` chars: optional known German inflection ending only.
    - ``<= 2`` chars: exact match only.
    """
    escaped = re.escape(head)
    prefix = rf"(?:{_QUANTITY_PREFIX}\s+(?:(?:{_UNIT_ALTERNATION})\.?\s+)?)?"
    if len(head) >= _INGREDIENT_COMPOUND_MIN_LENGTH:
        tail = r"\w*"
    elif len(head) >= _INGREDIENT_SHORT_SUFFIX_MIN_LENGTH:
        suffixes = "|".join(_GERMAN_NOUN_SUFFIXES)
        tail = rf"(?:{suffixes})?"
    else:
        tail = ""
    return rf"\b{prefix}{escaped}{tail}\b"


def _extract_ingredient_heads(ingredient: str) -> list[str]:
    """Return every candidate head for an ingredient.

    Always includes the primary head from
    :func:`_extract_ingredient_head`. Two secondary heads are added when
    they yield meaningful alternatives:

    - **Compound-portion strip**: when the head ends with a known portion
      word (``Spargelstücke`` ends with ``stücke``, ``Ziegenkäsescheiben``
      ends with ``scheiben``), the shorter form (``Spargel``,
      ``Ziegenkäse``) is also yielded.
    - **Last-word fallback**: when the head is multiple whitespace-
      separated words (``"weißer Spargel"`` — adjective + noun), the last
      word is yielded *if* it is long enough for compound matching
      (≥ 5 chars). This lets ingredient lines with declined adjectives
      still match step text that uses only the noun
      (``"weißen Spargel"`` / ``"Spargelstücke"`` / ``"Spargel"``).
    """
    primary = _extract_ingredient_head(ingredient)
    if not primary:
        return []
    heads = [primary]
    short = _strip_compound_portion_suffix(primary)
    if short and short != primary and short not in heads:
        heads.append(short)
    last_word = _last_word_if_compound_matchable(primary)
    if last_word and last_word not in heads:
        heads.append(last_word)
    return heads


def _strip_compound_portion_suffix(head: str) -> str | None:
    """Strip a known portion-word suffix from ``head`` if doing so leaves a
    prefix that is still long enough for compound matching. Returns
    ``None`` when no suffix matches (most ingredient heads)."""
    lower = head.lower()
    for suffix in _COMPOUND_PORTION_SUFFIXES:
        if lower.endswith(suffix) and len(head) - len(suffix) >= _INGREDIENT_COMPOUND_MIN_LENGTH:
            return head[: -len(suffix)]
    return None


def _last_word_if_compound_matchable(head: str) -> str | None:
    """Return the last whitespace-separated word of ``head`` when the head
    is multi-word and the last word is at least
    :data:`_INGREDIENT_COMPOUND_MIN_LENGTH` characters long. In German
    recipes a multi-word head is typically *adjective + noun* (``weißer
    Spargel``), and the inflected adjective varies with case in step text
    while the noun stays stable — matching just the noun keeps coverage."""
    parts = head.split()
    if len(parts) < 2:
        return None
    last = parts[-1]
    if len(last) < _INGREDIENT_COMPOUND_MIN_LENGTH:
        return None
    return last


def _extract_ingredient_head(ingredient: str) -> str | None:
    """Return the noun-phrase head of an ingredient line, or ``None``.

    Strips parentheticals, a leading quantity, a recognised unit, an
    optional Romance/English linker word (``de``, ``di``, ``of``, ...) and
    any trailing comma description:

    - ``"100 ml Weißwein, trocken"`` → ``"Weißwein"``
    - ``"1 cuillère de farine"`` → ``"farine"``
    - ``"2 spicchi di aglio"`` → ``"aglio"``

    Returns ``None`` for empty / unparseable inputs.
    """
    cleaned = _INGREDIENT_PAREN_PATTERN.sub("", ingredient).strip()
    if not cleaned:
        return None
    quantity_match = _INGREDIENT_QUANTITY_PATTERN.match(cleaned)
    rest = cleaned[quantity_match.end() :] if quantity_match else cleaned
    if quantity_match:
        rest = _strip_leading_token(rest, _INGREDIENT_UNIT_TOKENS)
        rest = _strip_leading_token(rest, _INGREDIENT_LINKER_TOKENS)
    head = rest.split(",", maxsplit=1)[0].strip()
    return head or None


def _strip_leading_token(text: str, allowlist: frozenset[str]) -> str:
    """Drop the first whitespace-separated word from ``text`` iff it is in
    ``allowlist`` (case-insensitive, trailing ``.`` ignored). Returns the
    text unchanged otherwise so ingredient nouns are never truncated."""
    match = _INGREDIENT_UNIT_HEAD_PATTERN.match(text)
    if match and match.group(1).rstrip(".").lower() in allowlist:
        return match.group(2)
    return text


def _resolve_speed(
    numeric: str | None,
    soft_compound: str | None,
    soft_glyph: str | None,
    brown_compound: str | None,
) -> str:
    if soft_compound is not None or soft_glyph is not None:
        return _SOFT_SPEED
    if brown_compound is not None:
        return _BROWN_SPEED
    assert numeric is not None, "regex guarantees one of the speed groups matches"
    if numeric.lower() in _SOFT_SPEED_TOKENS:
        return _SOFT_SPEED
    return numeric.replace(",", ".").removesuffix(".0")


def _browning_power(raw: str) -> BrowningPower:
    return BrowningPower.INTENSE if raw.lower() in {"intensiv", "intense"} else BrowningPower.GENTLE


def _overlaps_span(annotation: StepAnnotation, span: _RejectedSpan) -> bool:
    return (
        annotation.offset < span.offset + span.length
        and span.offset < annotation.offset + annotation.length
    )


def _drop_overlaps(annotations: list[StepAnnotation]) -> list[StepAnnotation]:
    annotations.sort(key=lambda a: (a.offset, -a.length))
    result: list[StepAnnotation] = []
    last_end = -1
    for annotation in annotations:
        if annotation.offset < last_end:
            continue
        result.append(annotation)
        last_end = annotation.offset + annotation.length
    return result


__all__ = [
    "AnnotationInferrer",
    "AnnotationStrategy",
    "BrowningStrategy",
    "DoughStrategy",
    "IngredientStrategy",
    "RejectedAnnotation",
    "TitleModeStrategy",
    "TtsStrategy",
    "default_strategies",
]
