"""Guided-cooking recipe quality scoring.

Each `QualityRule` evaluates a `CustomRecipeDraft` and emits `QualityIssue`s
with a per-rule weight. The aggregate score is ``max(0, 100 - sum(weights))``.
Rules deliberately operate on the draft only; no network calls.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from .annotation_models import ModeName, StepAnnotation, StepAnnotationType, TtsAnnotation
from .annotations import AnnotationInferrer
from .editor_format import (
    UNPARSED_SETTING_HINT_RE,
    build_annotation_preview,
    normalize_editor_text,
)
from .editor_rules import off_time_grid
from .mode_catalog import BUILTIN_CATALOG
from .models import (
    CustomRecipeDraft,
    ModeCatalog,
    QualityIssue,
    QualityIssueSeverity,
    QualityReport,
)

_GUIDED_COOKING_ANNOTATION_TYPES = frozenset({StepAnnotationType.TTS, StepAnnotationType.MODE})

# Temperature signal. The classic ``<n> °C`` / ``Varoma`` plus the TM7
# ``Bratfunktion <leicht|intensiv>`` mode, which carries an implicit
# 140-160 °C setting and replaces the explicit °C in modern step text.
_TEMP_PATTERN = re.compile(
    r"\b(?:"
    r"varoma|\d{2,3}\s*°?\s*c|\d{2,3}\s*degrees?"
    r"|Bratfunktion\s+(?:leicht|intensiv|gentle|intense)"
    r")\b",
    re.IGNORECASE,
)
_ACCESSORY_PATTERN = re.compile(
    r"\b(messbecher|spatel|spatula|simmering basket|garkorb|"
    r"butterfly|schmetterling|varoma)\b",
    re.IGNORECASE,
)
# Parallelisation hints. ``während(?:dessen)?`` covers both ``während`` and
# the compound ``währenddessen`` (a single word with no internal boundary,
# so a bare ``\bwährend\b`` would miss it).
_PARALLEL_PATTERN = re.compile(
    r"\b(?:während(?:dessen)?|gleichzeitig|zwischenzeitlich|"
    r"in der zwischenzeit|while|meanwhile|parallel|"
    r"at the same time|simultaneously)\b",
    re.IGNORECASE,
)
_OPERATION_PATTERN = re.compile(
    r"\b(chop|blend|mix|cook|heat|stir|process|knead|whisk|grate|grind|"
    r"saute|sauté|fry|boil|simmer|steam|bake|roast|reduce|brown|caramelize|"
    r"hack(?:e[nt]?)?|misch|mahl|kneten?|rühr|brate?n?|köche?ln|"
    r"sieden|dämpfen|dünste?n?|erhitze?n?|garen|schmoren|rösten|"
    r"karamellisier|aufkochen|zerkleiner|püri|aufschlag|reduzier|"
    r"weigh|wieg|emulsify|emulgier)\w*",
    re.IGNORECASE,
)
_PARALLELIZATION_LONG_RECIPE_THRESHOLD = 3


@dataclass(frozen=True)
class RuleResult:
    issues: list[QualityIssue]
    deduction: int


class QualityRule(ABC):
    """A single recipe quality heuristic."""

    name: ClassVar[str]
    weight: ClassVar[int]
    max_deduction: ClassVar[int]

    @abstractmethod
    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        raise NotImplementedError


class TimeAndSpeedAnnotationRule(QualityRule):
    """Verify every cooking step actually produces a guided-cooking annotation.

    Checking against :class:`AnnotationInferrer` ensures prose like
    ``"5 Minuten auf Stufe 3 rühren"`` (which contains time and speed words but
    cannot be parsed into a TTS span) is caught instead of slipping past the
    quality gate with zero guided-cooking settings.
    """

    name = "time_speed_annotation"
    weight = 8
    max_deduction = 50

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        inferrer = AnnotationInferrer.for_tools(draft.tools, catalog)
        issues: list[QualityIssue] = []
        missing = 0
        for index, step in enumerate(draft.steps):
            # Only TTS / MODE annotations express a time + speed intent
            # explicitly; an INGREDIENT-only annotation does not excuse a
            # missing guided-cooking phrase.
            if any(a.type in _GUIDED_COOKING_ANNOTATION_TYPES for a in step.annotations):
                continue
            inferred, rejected = inferrer.infer_checked(normalize_editor_text(step.text), ())
            if any(a.type in _GUIDED_COOKING_ANNOTATION_TYPES for a in inferred):
                continue
            # EditorLimitsRule already reports a specific reason for rejected settings.
            if rejected:
                continue
            mentions_setting = bool(UNPARSED_SETTING_HINT_RE.search(step.text))
            if not _OPERATION_PATTERN.search(step.text) and not mentions_setting:
                continue
            missing += 1
            if mentions_setting:
                message = (
                    "Step mentions a Thermomix setting or mode, but none was recognised "
                    "for guided cooking (use Cookidoo notation like '3 Min./120°C/Stufe 1' "
                    "or 'Teig kneten/2 Min.')."
                )
            else:
                message = (
                    "Step is missing a guided-cooking setting "
                    "(e.g., '5 Min./100°C/Stufe 3' or '5 min / speed 3')."
                )
            issues.append(
                QualityIssue(
                    step_index=index,
                    rule=self.name,
                    severity=QualityIssueSeverity.WARNING,
                    message=message,
                )
            )
        return RuleResult(issues=issues, deduction=min(self.weight * missing, self.max_deduction))


class TemperatureRule(QualityRule):
    name = "temperature_or_mode"
    weight = 10
    max_deduction = 10

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        del catalog
        cooking_steps = [
            (i, step) for i, step in enumerate(draft.steps) if _is_thermal_step(step.text)
        ]
        if not cooking_steps:
            return RuleResult(issues=[], deduction=0)
        # Two ways a thermal step can be considered well-specified:
        # 1) the free text already contains a temperature / Varoma / TM7
        #    Bratfunktion token; or
        # 2) the step carries an annotation that itself encodes a thermal
        #    setting (browning/steaming/warm_up/rice_cooker MODE, or any TTS
        #    whose ``data.temperature`` is set).
        for _, step in cooking_steps:
            if _TEMP_PATTERN.search(step.text):
                return RuleResult(issues=[], deduction=0)
            if any(_annotation_indicates_temperature(a) for a in step.annotations):
                return RuleResult(issues=[], deduction=0)
        return RuleResult(
            issues=[
                QualityIssue(
                    step_index=cooking_steps[0][0],
                    rule=self.name,
                    severity=QualityIssueSeverity.WARNING,
                    message=(
                        "Cooking step(s) lack an explicit temperature or Varoma "
                        "annotation (e.g., '100 °C' or 'Varoma')."
                    ),
                )
            ],
            deduction=self.weight,
        )


class AccessoryRule(QualityRule):
    name = "accessory_mention"
    weight = 6
    max_deduction = 6

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        del catalog
        if any(_ACCESSORY_PATTERN.search(step) for step in draft.step_texts):
            return RuleResult(issues=[], deduction=0)
        return RuleResult(
            issues=[
                QualityIssue(
                    step_index=None,
                    rule=self.name,
                    severity=QualityIssueSeverity.WARNING,
                    message=(
                        "No appliance accessory (butterfly, simmering basket, "
                        "Varoma, spatula) is referenced. Consider naming the "
                        "tool used in each step for clearer guided cooking."
                    ),
                )
            ],
            deduction=self.weight,
        )


class ParallelizationRule(QualityRule):
    name = "parallelization_hint"
    weight = 4
    max_deduction = 4

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        del catalog
        if len(draft.steps) <= _PARALLELIZATION_LONG_RECIPE_THRESHOLD:
            return RuleResult(issues=[], deduction=0)
        if any(_PARALLEL_PATTERN.search(step) for step in draft.step_texts):
            return RuleResult(issues=[], deduction=0)
        return RuleResult(
            issues=[
                QualityIssue(
                    step_index=None,
                    rule=self.name,
                    severity=QualityIssueSeverity.WARNING,
                    message=(
                        "Recipe has many steps but no parallelization hints "
                        "('meanwhile', 'während dessen'). Adding them helps "
                        "the cook plan their time."
                    ),
                )
            ],
            deduction=self.weight,
        )


class IngredientReferenceRule(QualityRule):
    """Flags ingredients listed but never referenced in any step.

    The check reuses :class:`AnnotationInferrer` so "the rule found it" is
    by construction identical to "the upload would annotate it". That
    avoids the substring inflation of the previous heuristic
    (``"salz" in "salat"`` → false positive) and inherits the inferrer's
    verbatim + multi-locale head-extraction and compound-prefix tolerance.
    """

    name = "ingredient_step_link"
    weight = 8
    max_deduction = 24

    def __init__(self, inferrer: AnnotationInferrer | None = None) -> None:
        self._inferrer = inferrer

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        inferrer = (
            self._inferrer
            if self._inferrer is not None
            else AnnotationInferrer.for_tools(draft.tools, catalog)
        )
        norm_ingredients = [normalize_editor_text(ing) for ing in draft.ingredients]
        referenced: set[str] = set()
        for step in draft.steps:
            for annotation in step.annotations:
                if annotation.type == StepAnnotationType.INGREDIENT:
                    referenced.add(normalize_editor_text(annotation.data.description))
            for annotation in inferrer.infer(normalize_editor_text(step.text), norm_ingredients):
                if annotation.type == StepAnnotationType.INGREDIENT:
                    referenced.add(annotation.data.description)
        missing = [
            ing
            for ing, norm in zip(draft.ingredients, norm_ingredients, strict=True)
            if norm not in referenced
        ]
        if not missing:
            return RuleResult(issues=[], deduction=0)
        sample = ", ".join(missing[:6]) + ("..." if len(missing) > 6 else "")
        message = f"These ingredients are listed but never mentioned in the steps: {sample}"
        return RuleResult(
            issues=[
                QualityIssue(
                    step_index=None,
                    rule=self.name,
                    severity=QualityIssueSeverity.WARNING,
                    message=message,
                )
            ],
            deduction=min(self.weight * len(missing), self.max_deduction),
        )


class EditorLimitsRule(QualityRule):
    """Flags settings in the step text that the platform's editor cannot produce.

    Such settings are left out of the upload (a TTS temperature like 42 °C or a
    turbo time of 3 s would fail the whole PATCH), so the step loses its guided
    cooking. Times that the editor would round get an informational note.
    """

    name = "editor_limits"
    weight = 8
    max_deduction = 24

    def evaluate(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> RuleResult:
        inferrer = AnnotationInferrer.for_tools(draft.tools, catalog)
        issues: list[QualityIssue] = []
        dropped = 0
        for index, step in enumerate(draft.steps):
            annotations = list(step.annotations)
            if not annotations:
                annotations, rejected = inferrer.infer_checked(
                    normalize_editor_text(step.text), draft.ingredients
                )
                for item in rejected:
                    dropped += 1
                    issues.append(
                        QualityIssue(
                            step_index=index,
                            rule=self.name,
                            severity=QualityIssueSeverity.WARNING,
                            message=(
                                f"{item.span!r} is not uploaded as a guided-cooking setting: "
                                f"{item.reason}."
                            ),
                        )
                    )
            for annotation in annotations:
                if isinstance(annotation, TtsAnnotation) and off_time_grid(annotation.data.time):
                    issues.append(
                        QualityIssue(
                            step_index=index,
                            rule=self.name,
                            severity=QualityIssueSeverity.INFO,
                            message=(
                                f"{annotation.data.time} s is not on the editor's time grid "
                                "(10 s steps up to 5 min, 30 s up to 20 min, whole minutes above)."
                            ),
                        )
                    )
        return RuleResult(issues=issues, deduction=min(self.weight * dropped, self.max_deduction))


def default_rules() -> tuple[QualityRule, ...]:
    """Build a fresh tuple of the default rules.

    Returned per call so that callers cannot mutate a shared module-level list
    if a future rule grows internal state.
    """
    return (
        TimeAndSpeedAnnotationRule(),
        TemperatureRule(),
        AccessoryRule(),
        ParallelizationRule(),
        IngredientReferenceRule(),
        EditorLimitsRule(),
    )


class QualityScorer:
    """Aggregates rule results into a `QualityReport`."""

    def __init__(self, threshold: int, rules: tuple[QualityRule, ...] | None = None) -> None:
        self._threshold = threshold
        self._rules = rules if rules is not None else default_rules()

    def score(self, draft: CustomRecipeDraft, catalog: ModeCatalog | None = None) -> QualityReport:
        issues: list[QualityIssue] = []
        deduction = 0
        for rule in self._rules:
            result = rule.evaluate(draft, catalog=catalog)
            issues.extend(result.issues)
            deduction += result.deduction
        score = max(0, 100 - deduction)
        effective_catalog = catalog if catalog is not None else BUILTIN_CATALOG
        return QualityReport(
            score=score,
            threshold=self._threshold,
            meets_bar=score >= self._threshold,
            issues=issues,
            annotations_preview=build_annotation_preview(draft, effective_catalog),
        )


# MODE names that carry an implicit thermal setting even when the step's
# free text does not spell out a temperature. ``DOUGH``, ``TURBO`` and
# ``BLEND`` are deliberately excluded — they are mechanical, not thermal.
_THERMAL_MODE_NAMES = frozenset(
    {ModeName.BROWNING, ModeName.STEAMING, ModeName.WARM_UP, ModeName.RICE_COOKER}
)


def _annotation_indicates_temperature(annotation: StepAnnotation) -> bool:
    """True when ``annotation`` itself encodes a thermal setting.

    Used by :class:`TemperatureRule` so a step that already carries a fully
    structured guided-cooking annotation (e.g. ``MODE/browning`` with
    ``temperature`` data) is not penalised for omitting the free-text
    ``<n> °C`` token from the step description.
    """
    if annotation.type == StepAnnotationType.TTS:
        return annotation.data.temperature is not None
    if annotation.type == StepAnnotationType.MODE:
        return getattr(annotation, "name", None) in _THERMAL_MODE_NAMES
    return False


def _is_thermal_step(step: str) -> bool:
    keywords = (
        "kochen",
        "köcheln",
        "anbraten",
        "braten",
        "dünsten",
        "erhitzen",
        "aufkochen",
        "garen",
        "schmoren",
        "rösten",
        "karamellisieren",
        "dampfgaren",
        "reduzieren",
        "boil",
        "simmer",
        "sauté",
        "saute",
        "varoma",
        "steam",
        "bake",
        "roast",
        "brown",
        "caramelize",
        "reduce",
        "heat",
        "bratfunktion",
    )
    lower = step.lower()
    return any(k in lower for k in keywords)  # fmt: skip


__all__ = [
    "AccessoryRule",
    "EditorLimitsRule",
    "IngredientReferenceRule",
    "ParallelizationRule",
    "QualityRule",
    "QualityScorer",
    "RuleResult",
    "TemperatureRule",
    "TimeAndSpeedAnnotationRule",
    "default_rules",
]
