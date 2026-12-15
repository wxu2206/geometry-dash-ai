"""Bounded offline search from the onset of a ship's final unsafe streak."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations, product

from geometry_dash_ai.evaluation.reference import ReferenceSimulator
from geometry_dash_ai.planning.ship import ShipPlannerConfig
from geometry_dash_ai.simulation.models import Action, SimulationStatus

LOOKBACK_TICKS = 24
_MAX_PROBE_TICKS = 36
_MAX_EXACT_COMMAND_TICKS = 12
_SPARSE_LOOKBACK_TICKS = (3, 6, 12, LOOKBACK_TICKS)


def _step(reference: ReferenceSimulator, held: bool) -> SimulationStatus:
    return reference.step(Action.HOLD if held else Action.RELEASE).status


def _survives(
    reference: ReferenceSimulator, schedule: tuple[bool, ...], substeps: int = 16,
) -> bool:
    branch = reference.fork(substeps=substeps, measure_clearance=False)
    for held in schedule:
        if branch.status is not SimulationStatus.RUNNING:
            break
        _step(branch, held)
    return branch.status is not SimulationStatus.DEAD


def _coarse(ticks: int, config: ShipPlannerConfig) -> Iterator[tuple[bool, ...]]:
    for actions in product((False, True), repeat=config.segments):
        yield tuple(actions[min(i // config.segment_steps, len(actions) - 1)] for i in range(ticks))


def _sparse(ticks: int, delay: int) -> Iterator[tuple[bool, ...]]:
    # Switching commands which arrive after the deadline cannot change a replay.
    for count in range(3):
        for switches in combinations(range(1, ticks - delay), count):
            for held in (False, True):
                bounds = (0, *switches, ticks)
                yield tuple(
                    held if segment % 2 == 0 else not held
                    for segment, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False))
                    for _ in range(end - start)
                )


def _exact(
    reference: ReferenceSimulator, ticks: int, command_ticks: int,
) -> tuple[bool, ...] | None:
    # Explore each prefix once. A collision removes all schedules extending it.
    def visit(branch: ReferenceSimulator, prefix: tuple[bool, ...]) -> tuple[bool, ...] | None:
        if branch.status is SimulationStatus.DEAD:
            return None
        if len(prefix) == command_ticks or branch.status is SimulationStatus.COMPLETE:
            tail = (prefix[-1] if prefix else False,) * (ticks - len(prefix))
            return prefix + tail if _survives(branch, tail) else None
        for held in (False, True):
            child = branch.fork()
            _step(child, held)
            witness = visit(child, (*prefix, held))
            if witness is not None:
                return witness
        return None

    return visit(reference.fork(substeps=16, measure_clearance=False), ())


def _first_survivor(
    reference: ReferenceSimulator, schedules: Iterable[tuple[bool, ...]],
) -> tuple[bool, ...] | None:
    return next((schedule for schedule in schedules if _survives(reference, schedule)), None)


def probe_ship_failure(
    onset: ReferenceSimulator,
    earlier: Sequence[tuple[int, ReferenceSimulator]],
    ticks: int,
    config: ShipPlannerConfig,
    delay: int,
) -> dict[str, object]:
    """Replay to a shared deadline, retaining the reference's pending input queue.

    Earlier states are ordered newest first and indexed by ticks before onset.
    """
    report: dict[str, object] = {"horizon_ticks": ticks, "exact_onset_search": False}
    if not 1 <= ticks <= _MAX_PROBE_TICKS:
        return {**report, "classification": "horizon_outside_probe_bounds"}

    def evidence(
        classification: str, reference: ReferenceSimulator, schedule: tuple[bool, ...],
        lookback: int, family: str,
    ) -> dict[str, object]:
        if not _survives(reference, schedule, substeps=8):
            return {**report, "classification": "reference_disagreement"}
        return {
            **report, "classification": classification, "witness_lookback_ticks": lookback,
            "witness_family": family, "witness_commands": schedule,
        }

    witness = _first_survivor(onset, _coarse(ticks, config))
    if witness is not None:
        return evidence("additional_coarse_candidate", onset, witness, 0, "coarse")

    command_ticks = max(0, ticks - delay)
    exact = command_ticks <= _MAX_EXACT_COMMAND_TICKS
    report["exact_onset_search"] = exact
    witness = (
        _exact(onset, ticks, command_ticks) if exact else
        _first_survivor(onset, _sparse(ticks, delay))
    )
    if witness is not None:
        family = "per_tick" if exact else "up_to_two_switches"
        return evidence("finer_schedule", onset, witness, 0, family)

    starts = tuple(
        (offset, state) for offset, state in earlier
        if 1 <= offset <= LOOKBACK_TICKS and offset + ticks <= _MAX_PROBE_TICKS
    )
    classification = "earlier_steering" if exact else "earlier_witness_onset_inconclusive"
    for offset, state in starts:
        witness = _first_survivor(state, _coarse(ticks + offset, config))
        if witness is not None:
            return evidence(classification, state, witness, offset, "coarse")
    for offset, state in starts:
        if offset in _SPARSE_LOOKBACK_TICKS:
            witness = _first_survivor(state, _sparse(ticks + offset, delay))
            if witness is not None:
                return evidence(classification, state, witness, offset, "up_to_two_switches")
    return {**report, "classification": "no_witness_within_bounds"}
