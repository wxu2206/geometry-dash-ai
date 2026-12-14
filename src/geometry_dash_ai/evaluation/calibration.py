"""Offline verification of repeated cube physics calibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from random import Random
from statistics import fmean


def verify_calibration(seed: int = 0) -> dict[str, object]:
    # Deliberately offset from the default model to exercise actual adaptation.
    from geometry_dash_ai.learning.calibration import AirborneSample, CubePhysicsCalibrator

    rng = Random(seed)
    gravity, impulse = -1_220.0, 455.0

    def reference(seconds: float) -> float:
        return impulse * seconds + 0.5 * gravity * seconds**2

    def error(samples: Sequence[AirborneSample], g: float, v: float) -> float:
        return fmean(abs(sample.y - v * sample.time_seconds - (
            0.5 * g * sample.time_seconds**2
        )) for sample in samples)

    validation = tuple(
        AirborneSample(tick / 70, reference(tick / 70), 1.0) for tick in range(1, 47)
    )
    fitter = CubePhysicsCalibrator(learning_rate=0.15)
    before = error(validation, fitter.current.gravity, fitter.current.jump_velocity)
    accepted = rejected = 0
    for _ in range(12):
        training = tuple(
            AirborneSample(tick / 60, reference(tick / 60) + rng.uniform(-0.25, 0.25), 0.95)
            for tick in range(38)
        )
        candidate = CubePhysicsCalibrator().fit_airborne(training)
        previous, known_good = fitter.current, fitter.last_known_good
        previous_error = error(validation, previous.gravity, previous.jump_velocity)
        proposed = fitter.adapt(candidate, previous_error)
        if error(validation, proposed.gravity, proposed.jump_velocity) < previous_error:
            accepted += 1
        else:
            fitter.current, fitter.last_known_good = previous, known_good
            rejected += 1

    calibrated = fitter.current
    after = error(validation, calibrated.gravity, calibrated.jump_velocity)
    known_good = fitter.last_known_good
    probe = replace(calibrated, gravity=calibrated.gravity + 35.0)
    provisional = fitter.adapt(probe, 12.0)
    restored = fitter.adapt(probe, 100.0)
    return {
        "schema_version": 1,
        "seed": seed,
        "reference": {"gravity": gravity, "jump_velocity": impulse},
        "estimated": {"gravity": calibrated.gravity, "jump_velocity": calibrated.jump_velocity},
        "validation_mae_before": before,
        "validation_mae_after": after,
        "accepted_batches": accepted,
        "rejected_batches": rejected,
        "outlier_restored_known_good": provisional != known_good and restored == known_good,
    }
