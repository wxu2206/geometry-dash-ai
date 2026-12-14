"""Compare saved report data on the same deterministic scenario corpus."""

from __future__ import annotations

from collections.abc import Mapping

from geometry_dash_ai.evaluation.campaign import SCHEMA_VERSION
from geometry_dash_ai.evaluation.runner import EvaluationMode
from geometry_dash_ai.evaluation.scenarios import ScenarioCategory

_COUNTS = ("solved", "collisions", "false_safe", "solvable_cases_solved")
_CATEGORY_NAMES = frozenset(category.value for category in ScenarioCategory)


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("campaign report sections must be mappings")
    return value


def _counts(section: Mapping[str, object]) -> dict[str, int]:
    values: dict[str, int] = {}
    for name in (*_COUNTS, "evaluated"):
        value = section.get(name)
        if type(value) is not int or value < 0:
            raise ValueError("campaign count is missing or invalid")
        values[name] = value
    return values


def _changes(
    before: Mapping[str, object], after: Mapping[str, object],
) -> dict[str, int]:
    earlier, later = _counts(before), _counts(after)
    if earlier["evaluated"] != later["evaluated"]:
        raise ValueError("campaign comparison requires equal sample counts")
    return {name: later[name] - earlier[name] for name in _COUNTS}


def _digest(value: object) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("campaign digest is missing or invalid")
    return value


def compare_reports(
    before: Mapping[str, object], after: Mapping[str, object],
) -> dict[str, object]:
    """Return gameplay deltas. Timing and memory measurements stay in their source reports."""
    if before.get("schema_version") != SCHEMA_VERSION or after.get("schema_version") != (
        SCHEMA_VERSION
    ):
        raise ValueError("incompatible campaign report schema")
    digest = _digest(before.get("scenario_digest"))
    if (
        digest != _digest(after.get("scenario_digest"))
        or before.get("evaluated_cases") != after.get("evaluated_cases")
    ):
        raise ValueError("campaign comparison requires the same ordered scenario corpus")
    left_paths, right_paths = _mapping(before.get("paths")), _mapping(after.get("paths"))
    supported = {EvaluationMode.ORACLE.value, EvaluationMode.END_TO_END.value}
    if not 1 <= len(left_paths) <= len(supported) or len(right_paths) != len(left_paths):
        raise ValueError("campaign comparison requires matching evaluation paths")
    if left_paths.keys() != right_paths.keys() or not left_paths.keys() <= supported:
        raise ValueError("campaign comparison requires matching evaluation paths")

    output: dict[str, object] = {}
    for path, left in left_paths.items():
        earlier = _mapping(left)
        later = _mapping(right_paths[path])
        by_category_before = _mapping(earlier.get("categories"))
        by_category_after = _mapping(later.get("categories"))
        if (
            len(by_category_before) > len(ScenarioCategory)
            or len(by_category_after) != len(by_category_before)
            or by_category_before.keys() != by_category_after.keys()
            or not by_category_before.keys() <= _CATEGORY_NAMES
        ):
            raise ValueError("campaign comparison requires matching scenario categories")
        output[path] = {
            "overall": _changes(earlier, later),
            "by_category": {
                category: _changes(_mapping(values), _mapping(by_category_after[category]))
                for category, values in sorted(by_category_before.items())
            },
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_digest": digest,
        "identical_gameplay": _digest(before.get("gameplay_digest")) == _digest(
            after.get("gameplay_digest")
        ),
        "paths": output,
    }
