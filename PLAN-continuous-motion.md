# Plan: roam without stopping between decisions

Status: implemented on branch `continuous-motion` (`_MotionController` in
`chatbot_roam.py`, switched by `ROAM_CONTINUOUS`); not yet tested on the
robot. Differences from the plan below:

- Chat drive commands don't carry an owner: the navigator is already paused
  whenever someone's talking, so `_tool_drive_robot` just stops the
  controller before a chat move, and chat turns use the controller's gyro
  turn. Chat forward moves stay the bounded 2 s move.
- When the front camera says forward is blocked, the robot stops at once,
  before the side cameras are checked, instead of rolling on its last lease.
- `deploy.sh` now syntax-checks the Python on the Spark and puts the previous
  version back if it fails.

## Why the robot stops now

Each explore step in `_roam_navigate_step` runs strictly in sequence:

| Phase | Time (from the 13:12–13:15 debug log) | Robot |
|---|---|---|
| Capture front camera + laser + gyro | ~0.2 s | stopped |
| Navigator LLM call | ~1–1.5 s | stopped |
| `_tool_drive_robot("forward")` | 2.0 s (`ROAM_MAX_CMD_SEC`) | moving 0.5 m/s |
| `_publish(0, 0, 0)` at the end of the move | — | stops |

So about 1.2–1.7 s of every ~3.3 s step is spent stopped, and the motion is
stop-go-stop-go. The robot code (`RoamDriveInterface`) is not the cause: it
drives as long as `cmd_seq` keeps advancing (0.25 s stale timeout).

## The idea

Split *deciding* from *driving*:

- A **motion thread** owns the drive commands. It runs at 10 Hz, always
  publishing the current command plus the heartbeat, and enforces every
  safety rule itself (laser, disabled, conversation, lease).
- The **navigator thread** keeps doing capture → LLM → decision back to back,
  but a decision no longer *runs* a move. It **updates the motion thread's
  target** ("keep going forward", "turn right 60°", "stop") and immediately
  starts the next decision while the robot keeps moving.

Each forward decision is a **lease**: "forward is OK for the next ~2.5 s".
Every new forward decision renews it. If the navigator stops renewing (LLM
slow, hung, crashed, or it chose something else), the lease runs out and the
robot stops on its own. A slow or silent LLM always fails safe.

## Pieces

### 1. Motion controller (new)

A small class, e.g. `_MotionController`, started once in `roam_main`:

- State: `mode` (`stop` | `forward` | `turn_to_heading`), target speed,
  target heading, `lease_until`, `owner` (`nav` | `chat`).
- Loop every `ROAM_CMD_REFRESH_SEC` (0.1 s):
  1. Stop (publish zero) if: robot disabled / not auto
     (`_robot_drive_block`), conversation active (navigator's `paused()`),
     lease expired, or laser state is `fault`/`none`.
  2. **forward**: speed from the laser (see 3), ramped by an acceleration
     limit (e.g. 0.5 m/s²) so start/stop isn't jerky.
  3. **turn_to_heading**: closed loop on the gyro yaw — rotate until within
     ~5° of the target heading, then switch to `stop` and report done.
     Replaces "rotate for N seconds and hope", which is what currently
     makes turns come up short. Falls back to timed rotation if the gyro
     isn't reporting.
  4. Publish vx/vy/omega + bump `cmd_seq`.
- API: `forward(lease_sec)`, `turn_to(heading, done_event)`, `stop()`,
  `status()` (for the navigator's prompt and the debug page).
- Records distance travelled and heading change into `_nav_history`
  (replacing the per-move records `_tool_drive_robot` makes today).

### 2. Navigator changes (`_roam_navigate_step`)

- **forward** → `motion.forward(lease_sec=2.5)` and return right away; the
  next step starts while the robot rolls. No `_publish(0,0,0)`.
- **turn** (side check, unchanged) → `motion.turn_to(current + degrees)` and
  **wait** for it to finish before the next capture — images taken while
  spinning are blurred and point somewhere in between. Turns are the one
  place the robot still changes what it's doing, but it doesn't stop first:
  the turn starts straight from moving.
- **stop / wait_for_person** → `motion.stop()`.
- Each prompt gets the motion status: "You are currently moving forward at
  0.5 m/s" or "You are stopped", so "forward" means "keep going".
- The image is ~1–1.5 s old by the time a decision lands (≈0.6 m of travel
  at 0.5 m/s). Tell the model that, and rely on the laser and lease for the
  gap (see Safety).

### 3. Laser speed control (in the motion thread, 10 Hz)

Replace the binary 1 m hard stop with a speed ramp:

| Laser | Forward speed |
|---|---|
| live ≥ 2.0 m, or nothing in range | full (0.5 m/s) |
| live 1.0–2.0 m | scaled down linearly toward ~0.15 m/s |
| live < 1.0 m | stop (and reject forward until it's ≥ 1.0 m) |
| unsure (noise) | reduced, e.g. 0.25 m/s |
| fault / none | stop |

The robot slows into obstacles instead of driving full speed until the last
moment, which matters more once nothing pauses to look.

### 4. Chat drive commands

The conversation LLM's `drive_robot` stays a bounded move (it's
"move forward a bit", not exploring), but it goes through the motion
controller with `owner="chat"` so the two can't fight. While chatting, the
navigator is paused, as today.

### 5. Turn scan and over-turning

Fold the over-turning fix in here, since turns move into the motion
controller anyway:

- Turn to a target **heading** (gyro), not a duration.
- A scan is capped: the side-check turn plus at most one extra step of up to
  30°, then forward is required, or stop if forward is blocked.
- The scan ends when the robot has actually travelled ≥ 0.3 m forward
  (measured by the motion controller), instead of when a "Moved…" result
  string comes back.

### 6. Debug page

- One line per decision: `[Explore: forward (lease 2.5 s) — decided in 1.2 s on a 1.4 s old image]`.
- A motion line about once a second while moving: `[Motion: 0.42 m/s, laser 1.7 m, lease 1.3 s]`.
- Log every safety stop with its reason (lease expired / laser / disabled / conversation).

### 7. Config switch

`ROAM_CONTINUOUS = True`. Set it to False to fall back to today's
stop-and-go steps, so a bad day at testing doesn't need a code revert.

## Safety

| Risk | Covered by |
|---|---|
| LLM hangs or is slow | Lease expires → stop within 2.5 s; 15 s timeout unchanged |
| Decision made on a stale image | Laser speed ramp + 1 m stop at 10 Hz; lease short enough that ≤ ~1.3 m travels on one decision |
| Obstacle the laser can't see (low, thin, off to the side) | Same as today: the camera. Mitigated by the slower speed near things the laser does see; lower `ROAM_MAX_LINEAR_MPS` while testing |
| Python process dies | Robot stops itself: `cmd_seq` stale after 0.25 s (unchanged) |
| Someone starts talking | Motion thread checks `paused()` every 0.1 s and stops |
| Robot disabled | `_robot_drive_block()` every 0.1 s (unchanged) |

No robot code changes are needed.

## Rollout

1. **Motion controller + forward lease only**, turns still done the old way.
   Test with the robot on blocks, then on the floor at 0.25 m/s.
2. **Laser speed ramp**; check it slows and stops at the right distances
   against a wall.
3. **Gyro turn-to-heading + scan cap**; check turns land within ~5° and that
   it doesn't spin.
4. **Chat drive commands** through the controller.
5. Raise the speed back to 0.5 m/s once 1–4 behave.

## Open questions

1. **Arcing turns:** when the laser shows room (> 1.5 m), steer while still
   moving forward (vx + omega) instead of turning in place? Smoother, but
   the side cameras then show a view that keeps changing during the turn.
   Suggest: in-place turns first, arcs later.
2. **Speed:** keep 0.5 m/s, or go slower (0.3–0.35 m/s) to give the camera
   more margin with ~1.3 s decisions?
3. **Faster decisions:** smaller front image (e.g. 320×240) and a lower
   `max_tokens` could cut the LLM call below 1 s. Worth measuring first.
