# Usable alpha user guide

## Install and verify

From the repository, use only the local virtual environment:

```bash
cd /var/home/will/geometry-dash-ai
source .venv/bin/activate
python -m pip install -e '.[dev,live]'
geometry-dash-ai doctor
geometry-dash-ai demo
geometry-dash-ai
```

Doctor is read-only. Demo uses generated pixels and mock permission/input; it
does not open or control Geometry Dash. The main command prints a random-port
`http://127.0.0.1:PORT/` URL; open that URL in a local browser. It does not use
Tk, bind to the network, open a browser automatically, or load external assets.

## First launch

The app opens in Setup Required when `config/local.toml` is absent. Click Setup,
enter the crop relative to the surface you intend to select, choose whether the
live-control workflow is allowed, and save. Settings are schema-validated and
stored locally with owner-only permissions. The next launch reuses the crop,
vision tolerance, attempt policy, and diagnostic choice. RemoteDesktop permission
is deliberately never reused.

For player-color sampling, position the player visibly and use:

```bash
geometry-dash-ai calibrate --backend portal \
  --sample-player LEFT TOP WIDTH HEIGHT --write-local
```

Coordinates are relative to the selected source. The command captures one frame,
prints the sampled RGB value, saves no pixels, and exits. If a monitor was chosen,
also pass `--left`, `--top`, `--width`, and `--height`. Reopen the app afterward.

## Capture and Observe

Launch Geometry Dash manually, open Stereo Madness, and click Start Observe. KDE
shows its standard source chooser. Select the Geometry Dash window when available,
or one monitor. The dashboard should show a moving capture/perception rate and a
magenta player box. Floors are green, solids yellow, spikes red, and ceilings
blue. If confidence is poor, adjust crop, player sample, and color tolerance.

Play several normal cube jumps manually. The visual collector needs at least 30
high-confidence arc samples before it writes a validated physics model. No global
keyboard hook is used. Live AI remains gated until that calibration is valid.

## Shadow mode

Click Start Shadow after Observe stabilizes. The banner explicitly says no input.
For cube frames, cyan is the selected trajectory, gray is a useful alternative,
green marks a predicted landing, and red marks a predicted collision. The
dashboard shows action, risk, planner confidence, rate, geometry confidence, and
latency. Standalone shadow mode also writes compact decision telemetry. Its
on-disk file is capped at 5 MiB, then recording stops while observation continues:

```bash
geometry-dash-ai shadow --frames 600 --preview --shadow-log manual-check.jsonl
```

The log stays at `data/runs/manual-check.jsonl` and contains no images.

## Live mode

Live mode is experimental and requires supervision.

1. Enable the live-control workflow in Setup.
2. Select the Geometry Dash window in KDE's capture chooser. Check the preview in
   Observe, then enter Shadow.
3. Read the keyboard-focus warning. Check the acknowledgement, select Request Live
   Control, and approve keyboard access in KDE.
4. Acknowledge the warning again and select Arm AI. The dashboard shows a three-second
   countdown before it checks readiness and arms. Arming leaves input released.
5. Acknowledge the warning and select Start AI. Focus Geometry Dash during the
   three-second countdown. Resume follows the same process.

The backend requests keyboard only and can emit only Space. Cube mode issues
bounded taps from a visually supported position. Ship mode executes only the first
held/released portion of a bounded short-horizon plan, then observes and replans.
When the current detection and smoothed mode disagree, the controller releases
the current action and waits for them to agree before dispatching another action.
The dashboard cannot verify which window has keyboard focus. The capture preview and
the acknowledgement provide no focus measurement. Keep Geometry Dash focused during
live control and use Emergency Stop before switching applications.

Capture freshness, player/mode/geometry/tracking/physics/planner readiness and
permission health are checked before action dispatch. Borderline or unknown state
releases input. For live ship prediction, `[control].ship_response_latency_seconds`
accepts 0 to 0.25 seconds in local configuration. Its default is zero until a response
delay can be measured. The model keeps pending commands and accounts for capture age.
Portal acknowledgements time the notification call. Game application time is modeled.

## Death, retry, completion, and history

Death requires several missing-player frames plus stopped scene motion. A single
miss is not death. Auto retry is off by default. When explicitly enabled for a
supervised session, it uses visual death, a cooldown, healthy keyboard permission,
and a bounded Space tap. The default session limit is 25 attempts and 30 minutes.
Visual completion disarms and prevents another run. Compact summaries are capped
at 5 MiB in `data/runs/history.jsonl`.

The visual signals are conservative preparation and have not yet been validated
across a live full Stereo Madness run. Watch the state banner and intervene when
the run-state classification is wrong.

## Emergency Stop and shutdown

Click the large red Emergency Stop button or run this from another terminal:

```bash
cd /var/home/will/geometry-dash-ai
source .venv/bin/activate
geometry-dash-ai stop
```

The local command writes an owner-only runtime flag. The instance that owns live
control checks it independently of capture. Emergency Stop and application shutdown
release Space and close RemoteDesktop before waiting for capture and dashboard cleanup.
Only one app can own live control. Observe-only instances leave the request for that owner.
The dashboard button and the CLI command are the available stop controls. Legacy
`emergency_stop_key`, `pause_key`, and `manual_override` entries load for compatibility
and are omitted when settings are saved again. F12 has no assigned action.

## Data and reset

`config/local.toml`, `data/calibration`, `data/runs`, and `data/frames` are ignored
by Git. Frames are not uploaded. Diagnostic frame saving is off by default; if
explicitly enabled, event snapshots may contain unrelated screen content when a
monitor source was selected.

Reset Local Data stops capture, releases input, discards pending commands, and
returns the running dashboard to Setup Required with factory defaults. It removes
`config/local.toml` and `data/calibration/physics.json`. Select Include run history
when resetting to also remove `data/runs/history.jsonl`. Diagnostic frames stay on
disk. A cleanup failure leaves the dashboard in Setup Required and reports the
file error. Reset can be retried from there.

Configuration files are capped at 64 KiB each, and physics calibration at 16 KiB.
Reads check the open file and enforce the byte limit during reading. Settings and
calibration publish a complete replacement atomically.

## Troubleshooting

- Capture denied/cancelled: remain in setup/Observe and try again; no input was
  enabled.
- Direct `mss` denied: expected on KDE Wayland; use `portal`.
- GStreamer unavailable: this environment lacks the existing user-space reader;
  do not modify Bazzite. Observe with synthetic demo and report the blocker.
- Player absent: verify crop, sample the player, increase tolerance modestly, and
  check the preview for decorative false matches.
- Physics readiness false: manually play several clean cube jumps in Observe.
- Portal stream ended or desktop locked: live action releases and app degrades.
- Attempt/session limit reached: the app pauses/disarms; deliberately arm again.

## Known limitations

- Live KDE portal capture/control and actual Geometry Dash were not exercised in
  the automated coding environment because permission dialogs require the user.
- Real Stereo Madness perception thresholds, scroll accuracy, and cube parameters
  still need user-mediated live calibration and validation.
- Ship parameter learning is not yet persisted; ship MPC uses conservative
  defaults and is synthetic-tested only.
- Completion/death cues are conservative classical signals and may need tuning.
- Portal capture and RemoteDesktop currently use separate ephemeral sessions.
- The Setup dialog covers common settings; fine-grained player sampling remains
  in the `calibrate` command.
- The cube planner clears the 30 Hz synthetic benchmark target on this machine;
  portal capture and real-game perception still need user-mediated measurement.
- The alpha is designed to attempt Stereo Madness; it is not claimed to beat it.
