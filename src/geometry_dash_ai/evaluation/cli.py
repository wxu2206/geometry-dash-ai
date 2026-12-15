"""Bounded stdout-only interface to the offline evaluation laboratory."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

from geometry_dash_ai.evaluation.campaign import (
    MAX_FAILURES,
    MAX_SCENARIOS,
    CampaignRequest,
    evaluate_cases,
    run_campaign,
)
from geometry_dash_ai.evaluation.runner import EvaluationMode
from geometry_dash_ai.evaluation.scenarios import (
    MAX_SEED,
    Difficulty,
    ScenarioCategory,
    ScenarioGroup,
    ScenarioSplit,
    categories_for_group,
    replay_scenario,
)
from geometry_dash_ai.evaluation.tuning import parameter_grid, run_tuning

MAX_OUTPUT_BYTES = 256 * 1024
_MAX_CLI_ARGUMENTS = 32
_MAX_ARGUMENT_LENGTH = 128


def _bounded_integer(minimum: int, maximum: int, raw: str) -> int:
    if len(raw) > len(str(maximum)) or not raw.isascii() or not raw.isdecimal():
        raise argparse.ArgumentTypeError(f"expected an integer in [{minimum}, {maximum}]")
    value = int(raw)
    if not minimum <= value <= maximum:
        raise argparse.ArgumentTypeError(f"expected an integer in [{minimum}, {maximum}]")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geometry-dash-ai evaluate",
        description="Run offline mechanics evaluation from generated frames or oracle geometry.",
        allow_abbrev=False,
    )
    parser.add_argument("--count", type=lambda raw: _bounded_integer(1, MAX_SCENARIOS, raw))
    parser.add_argument("--seed", type=lambda raw: _bounded_integer(0, MAX_SEED, raw), default=0)
    parser.add_argument("--split", choices=list(ScenarioSplit))
    parser.add_argument("--category", choices=list(ScenarioCategory))
    parser.add_argument("--group", choices=list(ScenarioGroup), default=ScenarioGroup.ALL)
    parser.add_argument("--difficulty-min", choices=list(Difficulty), default=Difficulty.VERY_EASY)
    parser.add_argument(
        "--difficulty-max", choices=list(Difficulty), default=Difficulty.POTENTIALLY_IMPOSSIBLE,
    )
    parser.add_argument("--mode", choices=list(EvaluationMode), default=EvaluationMode.BOTH)
    parser.add_argument("--policy", default="baseline", help="named synthetic configuration")
    parser.add_argument(
        "--ship-latency-ticks", type=lambda raw: _bounded_integer(0, 12, raw), default=0,
        help="synthetic ship actuation delay in 60 Hz ticks",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--max-failures", type=lambda raw: _bounded_integer(0, MAX_FAILURES, raw), default=20,
    )
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--replay", metavar="CASE_ID")
    parser.add_argument(
        "--ship-probe", action="store_true",
        help="probe a single replay's final unsafe ship streak with the independent simulator",
    )
    routes.add_argument("--tune", action="store_true")
    routes.add_argument("--verify-calibration", action="store_true")
    return parser


def bounded_json(report: Mapping[str, object]) -> str:
    """Enforce the stdout budget even when all retained examples are large."""
    output = dict(report)
    examples = list(cast(list[dict[str, object]], output.get("failure_examples", [])))
    if "failure_examples" in output:
        output["failure_examples"] = examples
    omitted = cast(int, output.get("omitted_failure_examples", 0))
    while True:
        encoded = json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) + 1 <= MAX_OUTPUT_BYTES:
            return encoded
        if not examples:
            raise ValueError("evaluation summary exceeds output budget")
        examples.pop()
        omitted += 1
        output["omitted_failure_examples"] = omitted


def _format_human(report: Mapping[str, object]) -> str:
    paths = report.get("paths")
    if not isinstance(paths, dict):
        if "validation_mae_before" in report:
            before = cast(float, report["validation_mae_before"])
            after = cast(float, report["validation_mae_after"])
            return (
                f"Synthetic calibration position error  {before:.3f} to {after:.3f} world units\n"
                f"Observation batches accepted {report['accepted_batches']}, "
                f"rejected {report['rejected_batches']}\n"
                f"Outlier restored the known-good model  {report['outlier_restored_known_good']}"
            )
        rows = [f"Parameter evaluation  {report['reason']}"]
        for split in ("development", "validation", "holdout"):
            trials = cast(list[dict[str, object]], report.get(split, []))
            if trials:
                rows.append(split.capitalize())
            for trial in trials:
                config = cast(dict[str, object], trial["configuration"])
                rows.append(
                    f"  {config['name']}  {trial['solved']}/{trial['outcomes']} solved, "
                    f"{trial['collisions']} collisions, {trial['false_safe']} false-safe, "
                    f"{trial['false_unsafe']} false-unsafe"
                )
        recommendation = cast(dict[str, object] | None, report.get("recommendation"))
        rows.append(f"Recommendation  {recommendation['name'] if recommendation else 'none'}")
        return "\n".join(rows)
    rows = [
        f"Requested {report['requested']}, generated {report['generated']}, "
        f"evaluated {report['evaluated_cases']}",
        f"Filtered {report['filtered']}, generation rejections {report['generation_rejections']}",
        f"Gameplay digest {report['gameplay_digest']}",
    ]
    for path, result in paths.items():
        rows.extend((
            "",
            f"{path}  {result['solved']}/{result['evaluated']} solved, "
            f"{result['collisions']} collisions, {result['false_safe']} false-safe decisions",
        ))
        for category, stats in result["categories"].items():
            rows.append(
                f"  {category:24}  {stats['solved']}/{stats['evaluated']} solved, "
                f"{stats['collisions']} collisions, {stats['false_safe']} false-safe"
            )
        for failure, count in result["failures"].items():
            rows.append(f"  {failure:28} {count}")
        for game_mode, metrics in result["modes"].items():
            counts = metrics["counts"]
            if counts.get("visits", 0):
                clearance = metrics["minimum_clearance"]
                margin = f"{clearance:.2f}" if clearance is not None else "unavailable"
                rows.append(
                    f"  {game_mode}  {counts.get('plans', 0)} plans, "
                    f"{counts.get('false_unsafe', 0)} false-unsafe, minimum clearance {margin}"
                )
        transitions = result["transitions"]
        if transitions["expected"]:
            rows.append(
                f"  Transitions crossed {transitions['crossed']}/{transitions['expected']}, "
                f"confirmed {transitions['confirmed']}, "
                f"routes completed {transitions['completed_routes']}"
            )
        if "perception" in result:
            perception = result["perception"]
            for label, value in (
                ("Player precision", perception["player_detection"]["precision"]),
                ("Player recall", perception["player_detection"]["recall"]),
                ("Tracking continuity", perception["tracking"]["continuity"]),
                ("Mode accuracy", perception["tracking"]["mode_accuracy"]),
            ):
                rows.append(f"  {label}  {value:.1%}" if value is not None else f"  {label}  n/a")
    paired = cast(dict[str, int], report["paired"])
    if paired:
        rows.append("")
        rows.append("Paired outcomes  " + ", ".join(
            f"{name.replace('_', ' ')} {count}" for name, count in paired.items()
        ))
    examples = cast(list[dict[str, object]], report["failure_examples"])
    if examples:
        rows.append("")
        for example in examples:
            rows.append(
                f"  Replay {example['case_id']} ({example['path']}, "
                f"{example['failure'] or 'false-safe decision'})"
            )
            diagnostics = cast(dict[str, object], example["diagnostics"])
            probe = diagnostics.get("ship_failure_probe")
            if isinstance(probe, dict):
                rows.append(f"    Ship failure probe  {probe['classification'].replace('_', ' ')}")
                if "witness_lookback_ticks" in probe:
                    rows.append(
                        f"    {probe['witness_family'].replace('_', ' ')} witness  "
                        f"{probe['witness_lookback_ticks']} ticks before the streak"
                    )
    if report["omitted_failure_examples"]:
        rows.append(f"Omitted diagnostic examples {report['omitted_failure_examples']}")
    timing = cast(dict[str, float], report["timing"])
    rows.append(f"Elapsed {timing['elapsed_ms']:.1f} ms")
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) > _MAX_CLI_ARGUMENTS or any(
        len(argument) > _MAX_ARGUMENT_LENGTH for argument in arguments
    ):
        parser.error("argument count or length exceeds the evaluation limit")
    args = parser.parse_args(arguments)
    try:
        if args.ship_probe and (args.replay is None or args.max_failures == 0):
            raise ValueError("the ship failure probe requires one replay and retained diagnostics")
        mode = EvaluationMode(args.mode)
        policies = {item.name: item for item in parameter_grid(mode)}
        if args.policy not in policies:
            raise ValueError(f"unknown policy {args.policy!r}; choose from {', '.join(policies)}")
        policy = replace(policies[args.policy], ship_latency_ticks=args.ship_latency_ticks)
        group = ScenarioGroup(args.group)
        categories = categories_for_group(group)
        if args.category is not None:
            category = ScenarioCategory(args.category)
            if category not in categories:
                raise ValueError("selected category is outside the requested group")
            categories = (category,)
        minimum, maximum = Difficulty(args.difficulty_min), Difficulty(args.difficulty_max)
        has_filter = (
            args.category is not None or group is not ScenarioGroup.ALL
            or minimum is not Difficulty.VERY_EASY
            or maximum is not Difficulty.POTENTIALLY_IMPOSSIBLE
        )
        if args.verify_calibration:
            if (
                has_filter or args.split or args.count is not None
                or args.policy != "baseline" or args.ship_latency_ticks
            ):
                raise ValueError("calibration verification accepts seed and output format only")
            from geometry_dash_ai.evaluation.calibration import verify_calibration

            report = verify_calibration(args.seed)
        elif args.replay is not None:
            if has_filter or args.split or args.count is not None or args.seed:
                raise ValueError("replay takes scenario selection from its case identifier")
            report = evaluate_cases(
                (replay_scenario(args.replay),), mode, policy, maximum_failures=args.max_failures,
                ship_probe=args.ship_probe,
            )
            request_record: dict[str, object] = {"replay": args.replay, "mode": mode.value}
            if args.ship_probe:
                request_record["ship_probe"] = True
            report["request"] = request_record
        else:
            if args.tune and (
                args.split is not None or args.policy != "baseline" or args.ship_latency_ticks
            ):
                raise ValueError("tuning controls its own split and policy selection")
            count = args.count if args.count is not None else (
                6 if args.tune else len(ScenarioCategory)
            )
            request = CampaignRequest(
                count, args.seed, ScenarioSplit(args.split or ScenarioSplit.DEVELOPMENT),
                categories, minimum, maximum,
            )
            report = run_tuning(request, mode) if args.tune else run_campaign(
                request, mode, policy, maximum_failures=args.max_failures,
            )
        print(bounded_json(report) if args.format == "json" else _format_human(report))
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0
