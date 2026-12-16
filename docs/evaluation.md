# Offline evaluation laboratory

The laboratory measures cube, ship, and transition mechanics in generated scenes. It uses the same planners and perception components as the local application and an independent synthetic reference for outcomes. Every action is a simulation enum consumed by that reference. The command uses built-in settings and emits its report to stdout.

## Run evaluations

Run these commands from the repository with its virtual environment active.

```bash
geometry-dash-ai evaluate --count 33 --seed 41 --mode both
geometry-dash-ai evaluate --count 100 --seed 41 --split validation --group cube --mode oracle
geometry-dash-ai evaluate --count 30 --seed 41 --group ship --difficulty-min moderate --mode both
geometry-dash-ai evaluate --count 8 --seed 41 --category transition-occlusion --format json
```

Use `geometry-dash-ai evaluate --help` for all categories and named options. The default campaign requests 33 development cases, rotates through the category list, and runs both paths. Pass `--count 33` or more to cover all current categories in a general campaign before accounting for generation rejections or difficulty filters. Counts are limited to 2,000 cases, with at most 600 simulation ticks per rollout. Seeds are decimal integers from 0 through 4,294,967,295. Exit status 0 means the campaign ran and printed its results. Unsolved cases, including expected impossible controls, appear in the report. Invalid arguments exit with usage status 2.

- **Oracle** feeds the planners accurate player kinematics and ground-truth geometry in the synthetic camera viewport.
- **End-to-end** renders a 320 × 180 frame and feeds its pixels to production player and geometry detection, tracking, scroll estimation, and geometry fusion. The lab maps the resulting estimates to synthetic world units with the fixed camera scale. It derives forward speed from player and camera motion and uses a nominal fallback when the estimate is unreliable. Grounding comes from detected support and tracked vertical motion. Ground truth scores results after decisions and is used separately for counterfactual diagnostics.

The same initial state and geometry feed each fresh rollout. Commands use a synthetic 60 Hz clock. The cube applies a one-tick jump only when the selected delay is zero, and the ship applies the selected hold or release for one tick. The planner reconsiders on the next usable frame. Processing times are measurements and cannot advance the simulator. A mode change or withheld observation releases the synthetic input.

## Scenes and reproducibility

The generator builds flat approaches, different spike arrangements, gaps, elevated and narrow landing platforms, overhead hazards, and combinations. Ship templates cover corridor widths, stepped tapering and widening, successive obstacles, vertical shifts, and sustained flight. Transition templates cover both directions, round trips, nearby obstacles, temporary occlusion, and decoys. The `rapid-transitions` template alternates mode at four portals spaced 24–48 world units apart, exercising tracking and planner routing before the next transition. Low contrast and reduced geometry contrast vary rendered difficulty while leaving the physical scene fixed. A floor-to-ceiling wall provides an explicitly impossible control for each standalone mode.

| Generated property | Range or bound |
| --- | --- |
| Level length and global ceiling height | 240–1,200 and 88–176 world units |
| Starting horizontal position and forward speed | 48–72 units and 150–210 units/s |
| Player collision size | 24 × 24 world units |
| Spike width and height | 16–27 and approximately 17–30 units |
| Gap width | 18–110 units |
| Platform height and landing width | 28–54 and 33–126 units |
| Nominal ship openings | 40–176 units |
| Geometry item count and portal count | Up to 24 and 4 |
| Visual geometry uncertainty | 0 to 0.40 |

Bounded generation rejects overlapping or out-of-range geometry, unsupported spikes, invalid starts, and contradictory portals. An independent bounded action search certifies a route for ordinary cases. It confirms the temporary witness at finer resolution and discards it. Eight failed drafts produce a generation rejection. Search exhaustion leaves feasibility unresolved. The difficulty band uses the most restrictive estimated factor among approach time, timing window, geometric landing margin, available corridor clearance, and uncertainty, with speed included. The six bands run from `very-easy` to `potentially-impossible` and describe internal mechanics.

Each ID encodes the generator version, split, root seed, category, case index, accepted draft, and a checksum. Split-specific seed namespaces make development, validation, and holdout reproducible independently. The same ID recreates the same draft even when the route search changes. A generator geometry change requires a version change to protect this guarantee. Keep the original revision to replay an unsupported version. `scenario_digest` identifies the ordered set, and `gameplay_digest` summarizes deterministic outcomes and diagnostics. Runtime and memory observations are outside those digests.

```bash
geometry-dash-ai evaluate --replay "$case_id" --mode both --format json
geometry-dash-ai evaluate --replay "$case_id" --mode oracle --policy cube-timing-dense --format json
geometry-dash-ai evaluate --replay "$case_id" --mode both --ship-probe --format json
```

Copy `case_id` from a failure example and use its recorded configuration. Retain a meaningful failure as a test that replays the compact ID and asserts the specific behavior. Keep generated reports outside Git. JSON failure examples are bounded by `--max-failures` (0–100), and total JSON output is capped at 256 KiB. Reports omit excess examples and report their count.

`--ship-probe` searches from the first tick of a ship collision's final unsafe streak. It tries the full family at the configured segment length, then searches commands at individual ticks. It can exhaust up to 12 commands that reach the ship before the forecast deadline, including when commands are delayed. For longer command windows it samples schedules with at most two switches. If onset search finds no survivor, the probe tries earlier states up to 24 ticks back using the same absolute forecast deadline. Witnesses must survive both reference resolutions. An earlier witness paired with exhaustive onset failure identifies an approach that required an earlier steering decision in the reference model. Each witness covers a local interval. A bounded search can miss an earlier route, and surviving the interval may still leave later obstacles.

For a complex failure, the Python `evaluation.minimize.minimize_scenario` helper tries removing groups of blocks and spikes while an evaluation callback continues to report the same symptom. Save the original case ID and the returned obstacle subset together to replay a reduced case. The search is bounded and reports whether further single-obstacle removal was ruled out within its budget.

## Read the report

Compare `oracle` and `end-to-end` separately before interpreting the paired totals. An oracle-only success points to a difference introduced by perception, tracking, or decisions made under partial observations. A failure in both paths can reveal a model, planner, or action-policy limitation. Use the reported evidence to confirm which explanation applies to the case.

- **Outcome and transitions.** Solved means the reference reaches the level end. Collisions, eligible cases, expected impossible cases, per-mode visits, crossed portals, and confirmed mode changes are counted separately. JSON includes the unconditional completion and collision counts by category and difficulty.
- **Planning safety.** A false-safe forecasts survival over a matched interval whose reference replay collides. A false-unsafe predicts a collision over that interval even though the replay survives. Divide by the corresponding safe or unsafe forecast count. The reference replays the selected candidate as a fixed schedule. The scenario outcome accumulates new decisions after every replan. Forecast comparisons end before a portal or finish. Estimates that disagree at finer reference resolution are indeterminate. All-candidates-unsafe metrics refer to the finite candidate family, while the deliberately blocked cases have a geometric proof.
- **Cube and ship.** A cube lands safely when its box fits on the surface at contact. Gap traversal requires reaching support beyond the gap. Reaction margin is the latest tested safe jump minus the applied delay, and the report counts estimates that are right-censored by the search or horizon. Ship metrics include clearance, switches per flight second, rapid reversals, and unsafe forecast streaks. A rapid reversal happens within two ticks of a previous switch, and three consecutive rapid reversals flag an unstable sequence. Clearance is measured in synthetic world units.
- **Perception.** Area matches require at least 0.5 intersection-over-union. Floor and ceiling matches use 0.5 horizontal overlap relative to the union with a four-pixel surface tolerance. Matching is one-to-one and grouped by geometry type. Inspect precision, recall, coordinate error in rendered pixels, tracking continuity, mode accuracy, and missed or false spikes. A confidence bin reports sample count, mean score, and measured correctness. The existing scores are heuristics. The lab therefore measures their association with correctness and confidence decay or recovery under controlled occlusion.
- **Attribution and cost.** Failure examples retain seed, category, collision evidence, the simulated action, and planner diagnostics. The first false-safe example can include same-state comparisons that substitute true player state, true geometry, or both. A nearby spike miss, loss of tracking, or mode mismatch is diagnostic evidence. It can coexist with a physics error. Stage timings include generation, rendering, perception, planning, and reference work where applicable. Use identical cases and the same report fields when comparing revisions. Treat machine-dependent timings as observations.
- **Ship candidate exhaustion.** When a ship collision follows a continuous streak in which every sampled schedule also collided in the matched reference, the failure includes the streak's first tick, player state, evaluated horizon, candidate count, and selected schedule. This describes the tested candidate family at that state. Other schedules and earlier decisions may still provide a route.

For comparisons in Python, pass two already-decoded JSON reports to
`geometry_dash_ai.evaluation.compare.compare_reports(before, after)`. It checks
the ordered scenario digest and evaluation paths before returning completion,
collision, and false-safe deltas by category. Reports also include Linux process
peak RSS in KiB, which is a process-wide high-water mark.

## Physics checks and parameter tuning

The reference calculates constant-acceleration motion analytically, including ship velocity saturation, and checks a swept rectangle against support surfaces, solid geometry, and spike triangles. The tests compare model predictions at multiple timesteps and cover contact, grazing, tunneling, support, and transitions. Ordinary campaigns use immediate synthetic response. Offline and live ship prediction use the same delayed-command model. Offline time advances in synthetic ticks. The live supervisor builds pending edges from monotonic dispatch times and forecasts from the frame timestamp. Its estimate includes the elapsed time between capture and planning start. The candidate segment count and duration determine the nominal horizon, extended within the configured bounds when a delay applies.

The end-to-end evaluator applies a seven-observation median to the estimated forward speed and resets that history after a missing observation or observed mode change. It uses the same image observations and does not use the simulator's speed. This filter belongs to the offline evaluation adapter and has not been connected to live planning.

Use `--ship-latency-ticks 3` to evaluate a three-frame synthetic ship input delay. The reference and planner keep separate delayed command histories across decisions, including when a pulse is reversed before it takes effect. The option accepts 0–12 ticks and applies equally to the oracle and end-to-end paths. Reports include the selected delay with the evaluation configuration.

```bash
geometry-dash-ai evaluate --tune --group cube --seed 41 --count 6 --mode both --format json
geometry-dash-ai evaluate --verify-calibration --seed 41 --format json
```

Tuning compares a compact grid of one-parameter variants on recurring paired cases. It ranks development variants by fewer false-safe decisions, fewer collisions, more completions, and fewer false-unsafe decisions, in that order. A candidate must improve the objective on development and validation. The gate rejects any increase in either kind of forecast error, any new collision, or any loss of completion for a paired case in any split. The holdout is opened only after selection and validation. Use fresh holdout seeds for later experiments after learning from a holdout result. `--policy` applies a named variant to an individual campaign and prints the full configuration. A recommendation remains report data. The calibration check exercises repeated synthetic cube arcs, evaluates held-back position residuals, and verifies rollback to a known-good model. Both workflows run in memory and leave live calibration and settings unchanged.

The lab isolates mechanics, synthetic visual ambiguity, and inference errors. A high completion figure establishes performance on the named synthetic corpus only. Actual Geometry Dash visuals, physics, capture timing, and input response require a separate user-initiated Observe session. View evaluation reports in the CLI.
