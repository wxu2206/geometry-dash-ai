"""Bounded scenario campaigns, report summaries, and regression evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from sys import platform
from time import perf_counter

from geometry_dash_ai.evaluation.runner import (
    EvaluationConfig,
    EvaluationMode,
    ModeMetrics,
    Rollout,
    evaluate_scenario,
)
from geometry_dash_ai.evaluation.scenarios import (
    MAX_SEED,
    Difficulty,
    EvaluationScenario,
    ScenarioCategory,
    ScenarioSplit,
    ScenarioUnavailable,
    generate_scenario,
)
from geometry_dash_ai.simulation.models import GameMode, SimulationStatus

MAX_SCENARIOS = 2_000
MAX_FAILURES = 100
SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class CampaignRequest:
    count: int
    seed: int
    split: ScenarioSplit
    categories: tuple[ScenarioCategory, ...]
    minimum_difficulty: Difficulty = Difficulty.VERY_EASY
    maximum_difficulty: Difficulty = Difficulty.POTENTIALLY_IMPOSSIBLE

    def __post_init__(self) -> None:
        if type(self.count) is not int or not 1 <= self.count <= MAX_SCENARIOS:
            raise ValueError("scenario count is outside bounds")
        if type(self.seed) is not int or not 0 <= self.seed <= MAX_SEED:
            raise ValueError("seed is outside bounds")
        if not isinstance(self.split, ScenarioSplit):
            raise ValueError("invalid campaign split")
        if (
            not isinstance(self.categories, tuple)
            or not 1 <= len(self.categories) <= len(ScenarioCategory)
            or any(not isinstance(category, ScenarioCategory) for category in self.categories)
            or len(self.categories) != len(set(self.categories))
        ):
            raise ValueError("campaign categories must be a bounded ordered set")
        if (
            not isinstance(self.minimum_difficulty, Difficulty)
            or not isinstance(self.maximum_difficulty, Difficulty)
            or self.minimum_difficulty.rank > self.maximum_difficulty.rank
        ):
            raise ValueError("difficulty range is invalid")


@dataclass(slots=True)
class GenerationStats:
    requested: int
    attempted: int = 0
    generated: int = 0
    rejected: int = 0
    filtered: int = 0
    generation_ms: float = 0.0


def generate_cases(
    request: CampaignRequest, stats: GenerationStats,
) -> Iterable[EvaluationScenario]:
    # Sparse difficulty filters get a bounded opportunity to find eligible cases.
    for attempt in range(request.count * 8):
        if stats.generated - stats.filtered >= request.count:
            break
        cycle, category_index = divmod(attempt, len(request.categories))
        category = request.categories[category_index]
        stats.attempted += 1
        started = perf_counter()
        try:
            scenario = generate_scenario(request.seed, request.split, category, cycle)
        except ScenarioUnavailable:
            stats.rejected += 1
            continue
        finally:
            stats.generation_ms += (perf_counter() - started) * 1000
        stats.generated += 1
        if not request.minimum_difficulty.rank <= scenario.difficulty.rank <= (
            request.maximum_difficulty.rank
        ):
            stats.filtered += 1
            continue
        yield scenario


@dataclass(slots=True)
class _Bucket:
    evaluated: int = 0
    solved: int = 0
    collisions: int = 0
    expected_impossible: int = 0
    solved_expected_impossible: int = 0
    recognized_expected_impossible: int = 0
    false_safe: int = 0

    def add(self, scenario: EvaluationScenario, rollout: Rollout) -> None:
        self.evaluated += 1
        self.solved += int(rollout.solved)
        self.collisions += int(rollout.status is SimulationStatus.DEAD)
        self.expected_impossible += int(scenario.proven_impossible)
        self.solved_expected_impossible += int(scenario.proven_impossible and rollout.solved)
        self.recognized_expected_impossible += int(
            scenario.proven_impossible
            and any(stats.counts["correct_all_unsafe"] for stats in rollout.modes.values())
        )
        self.false_safe += rollout.false_safe

    def report(self) -> dict[str, int]:
        return {
            "evaluated": self.evaluated,
            "solved": self.solved,
            "collisions": self.collisions,
            "expected_impossible": self.expected_impossible,
            "recognized_expected_impossible": self.recognized_expected_impossible,
            "solvable_cases": self.evaluated - self.expected_impossible,
            "solvable_cases_solved": self.solved - self.solved_expected_impossible,
            "false_safe": self.false_safe,
        }


@dataclass(slots=True)
class _PathReport:
    overall: _Bucket = field(default_factory=_Bucket)
    categories: dict[str, _Bucket] = field(default_factory=dict)
    difficulty: dict[str, _Bucket] = field(default_factory=dict)
    failures: Counter[str] = field(default_factory=Counter)
    modes: dict[GameMode, ModeMetrics] = field(
        default_factory=lambda: {mode: ModeMetrics() for mode in GameMode}
    )
    stages_ms: Counter[str] = field(default_factory=Counter)
    ticks: int = 0
    transitions_expected: int = 0
    transitions_crossed: int = 0
    transitions_confirmed: int = 0
    confirmation_sum: int = 0
    transition_routes_completed: int = 0

    def add(self, scenario: EvaluationScenario, result: Rollout) -> None:
        self.overall.add(scenario, result)
        self.categories.setdefault(scenario.category.value, _Bucket()).add(scenario, result)
        self.difficulty.setdefault(scenario.difficulty.value, _Bucket()).add(scenario, result)
        if result.failure is not None:
            self.failures[result.failure.value] += 1
        self.ticks += result.ticks
        self.transitions_expected += len(scenario.transitions)
        self.transitions_crossed += len(result.transitions)
        self.transitions_confirmed += len(result.transition_confirmation_ticks)
        self.confirmation_sum += sum(result.transition_confirmation_ticks)
        self.transition_routes_completed += int(
            bool(scenario.transitions) and result.solved
            and scenario.transitions == result.transitions
        )
        for mode, stats in result.modes.items():
            self.modes[mode].merge(stats)
        self.stages_ms.update(result.stages_ms)

    def report(self) -> dict[str, object]:
        return {
            **self.overall.report(),
            "ticks": self.ticks,
            "failures": dict(sorted(self.failures.items())),
            "categories": {key: value.report() for key, value in sorted(self.categories.items())},
            "difficulty": {key: value.report() for key, value in sorted(self.difficulty.items())},
            "modes": {mode.value: stats.report() for mode, stats in self.modes.items()},
            "transitions": {
                "expected": self.transitions_expected,
                "crossed": self.transitions_crossed,
                "confirmed": self.transitions_confirmed,
                "completed_routes": self.transition_routes_completed,
                "average_confirmation_ticks": (
                    self.confirmation_sum / self.transitions_confirmed
                    if self.transitions_confirmed else None
                ),
            },
            "timing": dict(self.stages_ms),
        }


# Lets tuning retain compact, paired gameplay outcomes instead of full traces.
OutcomeObserver = Callable[[EvaluationScenario, EvaluationMode, Rollout], None]


def run_campaign(
    request: CampaignRequest,
    mode: EvaluationMode,
    config: EvaluationConfig | None = None,
    *,
    maximum_failures: int = 20,
    observer: OutcomeObserver | None = None,
) -> dict[str, object]:
    generation = GenerationStats(request.count)
    report = evaluate_cases(
        generate_cases(request, generation),
        mode, config, generation=generation, maximum_failures=maximum_failures,
        observer=observer,
    )
    report["request"] = {
        "seed": request.seed,
        "split": request.split.value,
        "categories": [category.value for category in request.categories],
        "minimum_difficulty": request.minimum_difficulty.value,
        "maximum_difficulty": request.maximum_difficulty.value,
        "mode": mode.value,
        "max_failures": maximum_failures,
    }
    return report


def evaluate_cases(
    scenarios: Iterable[EvaluationScenario],
    mode: EvaluationMode,
    config: EvaluationConfig | None = None,
    *,
    generation: GenerationStats | None = None,
    maximum_failures: int = 20,
    observer: OutcomeObserver | None = None,
    ship_probe: bool = False,
) -> dict[str, object]:
    if not isinstance(mode, EvaluationMode):
        raise ValueError("invalid evaluation mode")
    if type(maximum_failures) is not int or not 0 <= maximum_failures <= MAX_FAILURES:
        raise ValueError("maximum failure records is outside bounds")
    started = perf_counter()
    reports = {path: _PathReport() for path in mode.paths}
    policy = config or EvaluationConfig()
    failures: list[dict[str, object]] = []
    omitted = 0
    paired: Counter[str] = Counter()
    n_cases = 0
    identities = sha256()
    outcome_fingerprint = sha256()
    perception = None
    if EvaluationMode.END_TO_END in reports:
        from geometry_dash_ai.evaluation.perception import PerceptionEvaluator

        perception = PerceptionEvaluator()

    for scenario in scenarios:
        n_cases += 1
        if n_cases > MAX_SCENARIOS:
            raise ValueError("campaign case limit exceeded")
        if ship_probe and n_cases > 1:
            raise ValueError("the ship failure probe takes one replay case")
        identities.update((scenario.case_id + "\n").encode("ascii"))
        results: dict[EvaluationMode, Rollout] = {}
        for path, report in reports.items():
            outcome = evaluate_scenario(
                scenario, path, policy, perception=perception, ship_probe=ship_probe,
            )
            results[path] = outcome
            report.add(scenario, outcome)
            if observer is not None:
                observer(scenario, path, outcome)
            outcome_fingerprint.update(repr((
                path.value, outcome.status.value, outcome.ticks, outcome.transitions,
                outcome.transition_confirmation_ticks, outcome.failure, outcome.diagnostics,
                tuple(
                    (mode.value, sorted(stats.counts.items()))
                    for mode, stats in outcome.modes.items()
                ),
            )).encode("ascii"))
            if outcome.failure is not None or outcome.false_safe:
                if len(failures) >= maximum_failures:
                    omitted += 1
                    continue
                failures.append({
                    "case_id": scenario.case_id,
                    "root_seed": scenario.seed,
                    "case_seed": scenario.case_seed,
                    "split": scenario.split.value,
                    "category": scenario.category.value,
                    "difficulty": scenario.difficulty.value,
                    "path": path.value,
                    "failure": outcome.failure.value if outcome.failure else None,
                    "expected_impossible": scenario.proven_impossible,
                    "false_safe_count": outcome.false_safe,
                    "world": {
                        "length": scenario.level.length,
                        "speed": scenario.config.horizontal_speed,
                        "visual_profile": scenario.visual_profile.value,
                        "expected_transitions": [target.value for target in scenario.transitions],
                    },
                    "diagnostics": outcome.diagnostics,
                })
        if mode is EvaluationMode.BOTH:
            oracle = results[EvaluationMode.ORACLE].solved
            e2e = results[EvaluationMode.END_TO_END].solved
            paired[
                "both_solved" if oracle and e2e else
                "oracle_only_solved" if oracle else
                "end_to_end_only_solved" if e2e else "neither_solved"
            ] += 1

    paths = {path.value: stats.report() for path, stats in reports.items()}
    if perception is not None:
        paths[EvaluationMode.END_TO_END.value]["perception"] = perception.report()
    return {
        "schema_version": SCHEMA_VERSION,
        "requested": generation.requested if generation is not None else n_cases,
        "attempted": generation.attempted if generation is not None else n_cases,
        "generated": generation.generated if generation is not None else n_cases,
        "filtered": generation.filtered if generation is not None else 0,
        "generation_rejections": generation.rejected if generation is not None else 0,
        "evaluated_cases": n_cases,
        "scenario_digest": identities.hexdigest(),
        "gameplay_digest": outcome_fingerprint.hexdigest(),
        "configuration": policy.record(),
        "paths": paths,
        "paired": dict(sorted(paired.items())),
        "failure_examples": failures,
        "omitted_failure_examples": omitted,
        "timing": {
            "elapsed_ms": (perf_counter() - started) * 1000,
            "generation_ms": generation.generation_ms if generation is not None else 0.0,
        },
        "profiling": {"process_peak_rss_kib": process_peak_rss_kib()},
    }


def case_sequence(request: CampaignRequest) -> Sequence[EvaluationScenario]:
    """Materialize at most the configured case bound for repeated paired evaluation."""
    return tuple(generate_cases(request, GenerationStats(request.count)))


def process_peak_rss_kib() -> int | None:
    if platform != "linux":
        return None
    from resource import RUSAGE_SELF, getrusage

    return getrusage(RUSAGE_SELF).ru_maxrss
