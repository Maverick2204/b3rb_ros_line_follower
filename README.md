# B3RB Autonomous Ambulance Buggy — `b3rb_ros_line_follower`

[![CI](https://github.com/maverick2204/b3rb_ros_line_follower/actions/workflows/ci.yml/badge.svg)](https://github.com/maverick2204/b3rb_ros_line_follower/actions/workflows/ci.yml)
![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-111F68)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

<!-- Add a demo here: a 10-20 s GIF of the buggy completing a pickup, e.g. ![demo](docs/demo.gif) -->

## At a glance

| | |
|---|---|
| **What** | A full autonomy stack for a robot ambulance: perception, planning, control and a server protocol, running as 5 cooperating ROS 2 nodes |
| **Stack** | ROS 2 Humble · Python · OpenCV · Ultralytics YOLO · LIDAR · Mermaid-documented state machines |
| **Scale** | ~2,500 lines of Python, rewritten from NXP's hackathon starter template |
| **Mission** | The full `A → X → B → Y → C → Z → park` run in simulation, past cones, parked cars and fake hospitals <!-- add your real result: lap time, rank, score --> |

**Engineering highlights**

- **Vision without heavy ML where it isn't needed.** Lane edges come from contour geometry. A *fill-ratio* filter (lane line ≈ 0.04, cone ≈ 0.39) rejects obstacles that defeated an elongation filter.
- **Multi-object sign parsing.** One YOLO pass reads a board with several letter-arrow pairs. Pairing is done spatially and restricted to the nearest board, which removed the flip-flopping readings that came from mixing boards.
- **Reactive control instead of dead reckoning.** Two coupled state machines (turn and mission) steer from what the sensors see right now, so the stack works on any track layout.
- **Safety by design.** A layered priority (manual > stopped > collision guard > lane follow), a single Joy publisher, a 1 s teleop deadman and disarm on SIGTERM/SIGHUP.
- **Debugged from evidence.** [16 field bugs](#8-bugs-found-and-fixed) are each documented with the observation that exposed them and the fix.

---

A ROS 2 (Humble) package that drives an NXP **B3RB** buggy through a simulated city as an autonomous ambulance. It follows the road using camera lane edges, avoids obstacles with LIDAR, reads overhead sign boards with a YOLO model to choose which way to turn at each junction, scans QR codes to identify patient and hospital buildings, talks to the Municipality Server, and parks at the end of the mission.

It began as NXP's hackathon starter template. Every node below has been rewritten, and the reasoning behind each fix is written in comments next to the code.

---

## Contents

1. [The mission](#1-the-mission)
2. [System architecture](#2-system-architecture)
3. [Nodes in detail](#3-nodes-in-detail)
   - [Lane edge extraction (`vectors`)](#31-lane-edge-extraction--vectors)
   - [Main controller (`runner`)](#32-main-controller--runner)
   - [Sign board recognition (`detect`)](#33-sign-board-recognition--detect)
   - [QR detection (`qr_detect`)](#34-qr-detection--qr_detect)
   - [Keyboard teleop (`manual`)](#35-keyboard-teleop--manual)
4. [Server protocol](#4-server-protocol)
5. [Topics](#5-topics)
6. [Installing and running](#6-installing-and-running)
7. [Tuning guide](#7-tuning-guide)
8. [Bugs found and fixed](#8-bugs-found-and-fixed)
9. [Known limitations](#9-known-limitations)

---

## 1. The mission

The buggy has to:

1. Start by finding **Patient 1** (`PATIENT_1`, sign letter `A`).
2. At each junction, read the overhead sign board. The board shows several letters (`A B C` for patients, `X Y Z` for hospitals), each with its own arrow (Left / Right / Straight). Take the branch the arrow under the **current target's** letter points to.
3. Drive up to the target building, confirm it by its QR code, stop inside its zone, and report the letter to the server.
4. Get the next target from the server. The fixed order is `A → X → B → Y → C → Z → OK`, which means pick up a patient, then deliver them to a hospital, three times.
5. When the server sends `OK`, drive to the parking area, report `PARKED`, and wait for the final `OK`.

Fake hospitals, roadside trees, cones, postboxes and parked cars are on the track along the way.

---

## 2. System architecture

```mermaid
flowchart LR
    CAM[/camera/image_raw/compressed/]
    SCAN[/scan  LaserScan/]
    SRV[(Municipality Server)]

    CAM --> V[vectors<br/>edge_vectors_publisher]
    CAM --> D[detect<br/>object_recognizer<br/>YOLO]
    CAM --> Q[qr_detect<br/>qr_detector]

    V -- /edge_vectors --> R[runner<br/>line_follower]
    D -- /sign_board_detection<br/>JSON letter→arrow map --> R
    Q -- /qr_detection --> R
    SCAN --> R
    R <-- /ServerCommunication --> SRV

    R -- /lane_keep_hint --> V
    M[manual<br/>keyboard teleop] -- /manual_cmd --> R
    R -- /manual_mode --> M

    R -- /cerebri/in/joy --> CEREBRI[cerebri autopilot]
```

Design rules that apply across the package:

- **Only one node publishes `/cerebri/in/joy`: the `runner`.** In testing, two Joy publishers fought each other until the buggy stood still. Manual teleop sends numbers to the runner, and the runner drives.
- **Every steering decision reacts to what the sensors see right now.** Turns are not dead-reckoned or replayed as recorded arcs. A sign only shifts which lane edge the buggy follows, and the turn itself comes from the camera, so it works on any track geometry.
- **Vision nodes are throttled to about 5 Hz.** YOLO, QR decoding and lane extraction share one CPU. Without throttling, the lane pipeline was starved of CPU time.

---

## 3. Nodes in detail

### 3.1 Lane edge extraction — `vectors`

File: [`b3rb_ros_edge_vectors.py`](b3rb_ros_line_follower/b3rb_ros_edge_vectors.py)

Turns each camera frame into at most two lane-edge vectors (left and right), published as `synapse_msgs/EdgeVectors`.

**Pipeline**

1. Convert to grayscale and threshold at intensity 25 (inverse). This keeps the black lane lines.
2. **Crop to the bottom 22.5 %** of the frame. This short, close crop is deliberate: at an open junction there are no black lines in this region, so the node reports **zero edges**. The controller's turn state machine uses that as its "we're in the junction" signal. A taller crop would see across the junction and break turning.
3. Find external contours, then **reject obstacle silhouettes** using the *fill ratio* (contour area ÷ bounding-box area):
   - A lane line is a thin curve and fills about **0.04** of its box.
   - A cone or postbox base is a solid blob and fills about **0.39**.
   - The threshold `CONTOUR_MAX_FILL_RATIO = 0.25` sits between the two. Elongation does *not* separate them (3.0 vs 2.9), which is why fill ratio is used.
4. Convert each surviving contour to a vector from its top-most to its bottom-most point. Drop vectors shorter than `VECTOR_MAGNITUDE_MINIMUM`.
5. Split candidates into left and right halves of the image and pick one per side:
   - **Temporal continuity** (default): choose the candidate whose midpoint x is closest to the edge chosen last frame. At forks, the road's own edge and a branch road's edge can both appear on one side, and picking the nearest one each frame made the buggy swerve. History is dropped after `MAX_CONTINUITY_GAP_FRAMES = 5` missed frames.
   - **Continuity bypass while turning**: when the runner publishes `/lane_keep_hint = LEFT|RIGHT`, continuity is switched off on that side and the node picks the nearest candidate fresh each frame. Otherwise continuity keeps locking onto the pre-turn edge, which changes less from frame to frame than the diverging branch does, and the turn bias has no effect.
6. Publish debug images: `/debug_images/thresh_image` (binary mask) and `/debug_images/vector_image` (all candidates in blue, chosen edges in green).

### 3.2 Main controller — `runner`

File: [`b3rb_ros_line_follower.py`](b3rb_ros_line_follower/b3rb_ros_line_follower.py)

The control node. It fuses lane edges, LIDAR, signs and QR codes, runs the mission state machine, talks to the server, and publishes the drive command at **10 Hz**.

#### Control priority each tick

```
manual override  >  drive_enabled = False (stopped in a zone)  >  forward-path guard  >  lane-following output
```

#### Lane following

Joy speed is in **metres per second**: cerebri maps `axes[1] = 1.0` straight to 1.0 m/s, the platform maximum.

| Edges visible | Steering | Base speed |
|---|---|---|
| 2 | P-controller on the lane midpoint: `turn = -0.9 × (target_x − centre) / half_width` | `SPEED_CRUISE = 0.45` |
| 1 | Proportional: steer the lone edge towards where it would sit if the buggy were centred (30 % in from its side). Capped at ±0.5 | `SPEED_SINGLE_EDGE = 0.28` |
| 0 | Straight ahead, **or `±0.6` if a sign has committed a turn** (this is where the turn actually happens) | `SPEED_NO_EDGE = 0.22` |

On top of that:

- **Corner slowdown**: speed drops linearly from the base speed to `0.20` as |turn| rises to `0.6`. The buggy slows on its own going into a bend.
- **Approach slowdown**: within `0.95 m` of a building (LIDAR), speed is capped at `0.14`, so the buggy is slow before it reaches the zone.
- **Steering smoothing**: exponential filter, `α = 0.4`, so a single noisy frame can't cause a swerve. The filter is reset on every stop, so each leg starts from neutral.

#### Sign-directed turning (the turn state machine)

```mermaid
stateDiagram-v2
    [*] --> None
    None --> COMMITTED: 2 consecutive agreeing sign readings<br/>for our target letter (LEFT/RIGHT),<br/>board close (size ≥ 0.035, cy ≤ 0.20)
    COMMITTED --> IN_JUNCTION: lane edges drop below 2
    IN_JUNCTION --> None: ≥1 edge seen for 5 frames<br/>(turn complete, re-centre)
    IN_JUNCTION --> None: 8 s timeout since junction entry
    COMMITTED --> None: STRAIGHT / mission-state change
```

- **COMMITTED**: the followed reference point shifts 60 % of the lane half-width towards the kept edge. With one edge visible, an extra ±0.2 nudge is added.
- **IN_JUNCTION**: with no edges visible, the buggy steers `±0.6` under its own authority.
- **Release**: the edge bias is dropped once the lane is reacquired, or after 8 s regardless. If the hug stays latched, the buggy rides the roadside furniture for the whole next leg and risks a Lane Jump penalty.

Two gates on the sign reading:

- `size` (board box height ÷ image height) means the board is close enough to read.
- `cy` (box vertical centre, 0 = top) means the buggy is actually close to passing under it. These are wide overhead gantry signs that are readable from far away, so size alone made the buggy turn on a straight before any branch existed. As the buggy approaches, the board rises in the frame, so a **low** cy means close.

#### Forward-path guard (collision defence)

Always active while driving. It is layered on top of the lane output and never changes the steering filter, so lane following resumes cleanly once the path is clear.

| Condition | Action |
|---|---|
| No `/edge_vectors` for 0.7 s (camera pipeline stalled) | Cap speed at 0.12 |
| Narrow cone (±20°) clear beyond 0.85 m **and** wide cone (±40°) clear beyond 0.60 m | No change |
| Something ahead, but it's **our own destination** (the QR we see matches the target, or we're parking) | Arrive gently at 0.14, no dodge |
| Wide cone < 0.45 m | **Dodge** at 0.12 m/s, turn ±0.7 towards the more open side. If a sign has committed a side and that side is clear, prefer it so the dodge doesn't cost the branch |
| Otherwise | Slow to 0.22 |

The two cones exist because an off-centre obstacle's bearing grows as the buggy closes in. At 2 m it sits inside a narrow cone, but at 0.5 m it has slid out. A guard using only the narrow cone released just before impact and clipped the corner.

LIDAR sectors assume a full 360° scan with index 0 at the rear and the middle of the array straight ahead (REP-103: +90° is left).

#### Mission state machine

```mermaid
stateDiagram-v2
    [*] --> APPROACH_TARGET: expected_target = PATIENT_1
    APPROACH_TARGET --> AT_TARGET_ZONE: LIDAR < 0.60 m AND last QR == target
    AT_TARGET_ZONE --> APPROACH_TARGET: drifted > 0.85 m before registering
    AT_TARGET_ZONE --> WAIT_NEXT_TARGET: send target letter to server
    WAIT_NEXT_TARGET --> APPROACH_TARGET: server pushes next letter
    WAIT_NEXT_TARGET --> APPROACH_TARGET: server says INVALID (retry)
    WAIT_NEXT_TARGET --> DRIVE_TO_PARKING: server says OK (mission complete)
    DRIVE_TO_PARKING --> AT_PARKING_ZONE: LIDAR < 0.60 m
    AT_PARKING_ZONE --> DRIVE_TO_PARKING: drifted > 0.85 m
    AT_PARKING_ZONE --> WAIT_PARK_CONFIRM: send PARKED
    WAIT_PARK_CONFIRM --> DRIVE_TO_PARKING: INVALID
    WAIT_PARK_CONFIRM --> DONE: OK
```

- A **zone** is detected by proximity: the closest LIDAR return in the front, left or right sector. Buildings stand beside the road, not only ahead of it. Entry and exit distances (0.60 m / 0.85 m) differ, so the zone state doesn't flicker at the boundary.
- A zone only counts if the **most recent QR reading matches the current target**. This stops the buggy re-reporting the previous building while it is still parked beside it after a new target arrives, and it means fake hospitals are ignored.
- QR payloads look like `{LOC: PATIENT_2}`, while the server speaks in bare letters (`B`). `normalize_target()` strips the wrapper and `letter_for()` maps building names to letters, so both sides are compared as letters.

#### Safety on shutdown

cerebri has **no command timeout**: once armed, it keeps applying the last Joy message forever. On exit (Ctrl+C, `SIGTERM`, `SIGHUP`), the runner sends a **disarm** Joy message (button 6). Never `kill -9` the runner, because a SIGKILL can't be caught and the buggy will keep driving.

### 3.3 Sign board recognition — `detect`

File: [`b3rb_ros_object_recog.py`](b3rb_ros_line_follower/b3rb_ros_object_recog.py) · Model: [`model.pt`](b3rb_ros_line_follower/model.pt) (Ultralytics YOLO)

Classes: `A, B, C, X, Y, Z, Left, Right, Straight`.

The arena boards show **several letters at once**, each with its own arrow in the same column. A single "most confident label" therefore can't route the buggy. The node has to know *which letter points which way*.

**Pairing algorithm**

1. Run YOLO (confidence ≥ 0.6, throttled to 5 Hz).
2. **Keep only the nearest board**: discard any letter or arrow box shorter than 60 % of the tallest letter. Up to five boards can be visible at once, and without this filter a near board's letter was paired with a far board's arrow. That caused flip-flopping readings such as `A: LEFT` in one frame and `A: RIGHT` in the next.
3. For each letter, find arrows **inside its own tile**: |dx| ≤ 1.2 × letter height and |dy| ≤ 3.0 × letter height. These limits scale with distance. If several arrows qualify, the horizontally closest one wins. A letter with no qualifying arrow is **dropped rather than guessed**.
4. Publish JSON on `/sign_board_detection`:
   ```json
   {"map": {"A": "LEFT", "X": "RIGHT"}, "size": 0.0412, "cy": 0.18}
   ```
   The publish cooldown is 0.2 s. The runner does its own two-reading confirmation.
5. An arrow with **no letter paired to it** is logged and **never published**. On this arena every board has letters, so a lone arrow is a partial read, and nothing says which letter it belongs to. Publishing these used to overwrite correct routing decisions.

Annotated frames go to `/debug_images/sign_detections`.

Parameters: `detection_enabled` (default `true`), `confidence_threshold`, `confirm_frames`, `publish_cooldown_sec`, `inference_interval_sec`, `model_path` (overrides the model search).

The model is looked up in this order: the `model_path` parameter, then next to the `.py` file, then the installed package share directory.

### 3.4 QR detection — `qr_detect`

File: [`b3rb_ros_qr_detector.py`](b3rb_ros_line_follower/b3rb_ros_qr_detector.py)

- Throttled to 5 Hz.
- Tries OpenCV's `QRCodeDetector` first. If that fails, it falls back to **pyzbar** on grayscale, which copes better with motion blur and skew while the buggy is still moving. pyzbar is optional.
- **Debounce**: a *new* payload is published immediately, but the *same* payload is republished at most every 3 s. Before this, a QR sitting in frame was published dozens of times within milliseconds.

### 3.5 Keyboard teleop — `manual`

File: [`b3rb_ros_manual_drive.py`](b3rb_ros_line_follower/b3rb_ros_manual_drive.py)

Use it to recover from situations the autonomous stack can't handle, such as backing off something the buggy has run into (the autonomous controller never reverses) or creeping through a junction by hand.

| Key | Action |
|---|---|
| `w` / `s` | Speed up / slow down. Going below zero reverses (±0.05 per press, limit 0.35 m/s) |
| `a` / `d` | Steer left / right (±0.15 per press) |
| `space` | Zero speed and steering, stay in manual |
| `m` | Force MANUAL |
| `r` | Resume AUTONOMOUS |
| `q` | Quit (the buggy stops through the deadman) |

- The teleop republishes `DRIVE <speed> <turn>` every 0.1 s on `/manual_cmd`. The runner stops the buggy if nothing arrives for **1 s** (deadman), so closing the teleop terminal can't leave the buggy driving.
- Any non-zero DRIVE takes over automatically, so you don't need to press `m` first. Idle zeros don't take control back.
- While manual mode is on, all mission logic is paused (no automatic zone registration). On handback, the runner immediately rechecks whether it is already in a zone.
- You can also send commands by hand: `ros2 topic pub --once /manual_cmd std_msgs/String "data: 'AUTO'"`.

---

## 4. Server protocol

Message type: `synapse_msgs/ServerCommunication` on `/ServerCommunication`.

| Field | Meaning |
|---|---|
| `src` / `dest` | `1` = buggy, `2` = server |
| `uid` | `uint8`, wraps at 256 |
| `ack` | `0` = content, `1` = receipt |
| `msg` | payload |

Flow:

1. **Buggy → server**: `ack=0`, a new uid, `msg=<letter>`. The letter is a bare letter like `A`, **not** `PATIENT_1`. Sending building names always comes back `INVALID`.
2. **Server → buggy**: `ack=1`, same uid, empty msg. This is only a receipt.
3. **Server → buggy** (after it validates): `ack=0`, a **new** uid, `msg=` the next letter, or `INVALID`, or `OK`.
4. **Buggy → server**: `ack=1` with that uid, **always and immediately**, even for duplicates. Duplicate uids are acknowledged but not processed again.

`OK` means two different things depending on the state: "mission complete, go park" in `WAIT_NEXT_TARGET`, and "parking confirmed" in `WAIT_PARK_CONFIRM`. Each meaning is handled in its own method so they can't be confused.

---

## 5. Topics

| Topic | Type | Publisher → Subscriber |
|---|---|---|
| `/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | sim → vectors, detect, qr_detect |
| `/scan` | `sensor_msgs/LaserScan` | sim → runner |
| `/edge_vectors` | `synapse_msgs/EdgeVectors` | vectors → runner |
| `/sign_board_detection` | `std_msgs/String` (JSON) | detect → runner |
| `/qr_detection` | `std_msgs/String` | qr_detect → runner |
| `/ServerCommunication` | `synapse_msgs/ServerCommunication` | runner ↔ server |
| `/cerebri/in/joy` | `sensor_msgs/Joy` | runner → cerebri. `axes[1]` = speed (m/s), `axes[3]` = turn (+ is left), `buttons = [1,0,0,0,0,0,0,1]` |
| `/lane_keep_hint` | `std_msgs/String` | runner → vectors (`LEFT` / `RIGHT` / `NONE`) |
| `/manual_cmd` | `std_msgs/String` | manual → runner |
| `/manual_mode` | `std_msgs/String` | runner → manual (`AUTO` or `MANUAL: <reason>`) |
| `/debug_images/thresh_image` | `sensor_msgs/CompressedImage` | vectors → debug |
| `/debug_images/vector_image` | `sensor_msgs/CompressedImage` | vectors → debug |
| `/debug_images/sign_detections` | `sensor_msgs/CompressedImage` | detect → debug |

---

## 6. Installing and running

**Requirements**: ROS 2 Humble, the CogniPilot `cranium` workspace (for `synapse_msgs` and the B3RB simulation), Python 3.10, OpenCV, NumPy.

```bash
pip install ultralytics      # sign detection (required for detect)
pip install pyzbar           # optional, more robust QR decoding
sudo apt install libzbar0    # needed by pyzbar
```

**Build** (from the workspace root, with this package in `src/`):

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select b3rb_ros_line_follower
source install/setup.bash
```

`--symlink-install` means edits to the `.py` files take effect on the next node restart, without a rebuild.

**Run**: start the simulation, then use one terminal per node:

```bash
ros2 run b3rb_ros_line_follower vectors     # lane edges
ros2 run b3rb_ros_line_follower detect      # sign boards (YOLO)
ros2 run b3rb_ros_line_follower qr_detect   # QR codes
ros2 run b3rb_ros_line_follower runner      # controller — start last
ros2 run b3rb_ros_line_follower manual      # optional keyboard override
```

To run sign detection with debug images only, without publishing steering input:

```bash
ros2 run b3rb_ros_line_follower detect --ros-args -p detection_enabled:=false
```

**Tests** (no ROS install needed, since the ROS modules are stubbed):

```bash
pip install pytest flake8
flake8 --max-line-length=140 b3rb_ros_line_follower test
python -m pytest -v test
```

**Debugging**: view the `/debug_images/*` topics in Foxglove or `rqt_image_view`. The runner logs every state change with a tag: `[turn]`, `[lane keep]`, `[manual]`, `Entered target zone`, `Sent to server`, `Server acked`.

---

## 7. Tuning guide

The constants marked `ADAPT ME` in the source are the main tuning knobs:

| Constant | File | Effect |
|---|---|---|
| `SPEED_CRUISE` (0.45) | runner | Sets lap time. Lower it if the buggy can't correct in time on a new track; the other speeds scale with it |
| `STEER_KP` (0.9) | runner | Too high oscillates, too low drifts wide in curves |
| `SIGN_TRIGGER_CY` (0.20) | runner | When to commit to a turn. Watch the logged `cy` at the real turn point and set this just above it |
| `SIGN_CONFIRM_STREAK` (2) | runner | Raise it if wrong-direction commits still happen |
| `LANE_KEEP_OFFSET_FRAC` (0.6) | runner | How hard to hug the edge before a fork |
| `NO_EDGE_COMMITTED_TURN` (0.6) | runner | Steering inside an open junction |
| `ZONE_ENTRY_DISTANCE` (0.60) | runner | Registering outside the true zone costs points, so keep this conservative |
| `*_SECTOR_FRACTION` | runner | Swap LEFT and RIGHT if the buggy dodges the wrong way |
| `CONTOUR_MAX_FILL_RATIO` (0.25) | vectors | Raise towards 0.35 if real lane lines get dropped, lower towards 0.15 if obstacles show up as edges |
| `VECTOR_IMAGE_HEIGHT_PERCENTAGE` (0.225) | vectors | Height of the lane crop. **Don't raise it casually**, because junction detection depends on the short crop |
| `DOMINANT_BOARD_MIN_HEIGHT_RATIO` (0.6) | detect | Nearest-board filter |
| `confidence_threshold` (0.6) | detect | YOLO confidence threshold |

These rules must hold between distances: `APPROACH_SLOWDOWN_DISTANCE > ZONE_EXIT_DISTANCE > ZONE_ENTRY_DISTANCE`, and `TARGET_APPROACH_SUPPRESS_DISTANCE > FRONT_GUARD_DODGE_DISTANCE`.

---

## 8. Bugs found and fixed

These are tagged `FIX n` / `BUG FIX` in the source, each with the observation that led to it.

| # | Problem seen in testing | Fix |
|---|---|---|
| 1 | Sign letters were paired with arrows from boards further down the road, so readings flip-flopped | Nearest-board filter plus per-tile pairing window. Publish cooldown cut to 0.2 s so enough readings arrive inside the cy window |
| 2 | Cone and postbox silhouettes were treated as lane edges | Contour fill-ratio filter |
| 3 | A lap took about 50 minutes: approach speed applied for the whole leg | Approach speed only applies within 0.95 m of a building |
| 4 | Obstacle avoidance could never fire: the states where it was suppressed covered every driving state | Replaced with an always-on forward-path guard that recognises the destination by its QR |
| 5 | Turn bias stayed latched for a whole leg, dragging the buggy along roadside objects | Release on ≥1 edge, plus an 8 s timeout |
| 6 | Single-edge steering was bang-bang, so the buggy weaved and runs differed | Proportional steering on a single edge |
| 7 | Drove at cruise speed before the first camera frame arrived | Start at speed 0 |
| 8 | Leftover steering-filter state caused a swerve on every departure | Reset the filter on stop |
| 9 | A buggy parked inside a zone by hand was never registered | Recheck zones on handback to autonomous |
| 10 | Killing the runner left the buggy driving | Disarm on SIGTERM / SIGHUP / Ctrl+C |
| 11 | Too few sign readings arrived at higher speed | `SIGN_TRIGGER_CY` 0.15 → 0.20 |
| — | `normalize_target('{LOC: PATIENT_1}')` returned `'P'` (lazy regex), so the correct QR was rejected | Greedy capture group |
| — | Lone arrows (no letter) overwrote correct routing (`LEFT → RIGHT → NONE`) | Lone arrows are never published, and the runner ignores them |
| — | No turn guidance at the first junction | Initial target set to `PATIENT_1` |
| — | Turns never happened: with 0 edges in the junction, steering was fixed at 0 | Committed-turn steering when no edges are visible |
| — | QR codes published dozens of times per second | Throttle plus same-payload debounce |

---

## 9. Known limitations

- Zones and the parking slot are detected **only by LIDAR distance**. Nothing checks the parking-bay lines or alignment.
- The `cy` estimate is noisy from frame to frame. The streak and gate reduce this but can't make it fully repeatable.
- LIDAR sector indices assume a particular scan layout (`angle_min` at the rear). Check them on new hardware.
- Lane detection uses a fixed grayscale threshold of 25, tuned for the simulation's lighting. A real track would need HSV/LAB thresholding or adaptive thresholding.
- Unit tests cover only the pure target-matching logic (`test/`, ROS stubbed, run in CI). Control behaviour was validated in the simulator, using the logs and debug images.

---

## License

Apache-2.0 (see [LICENSE](LICENSE)). Based on NXP's B3RB hackathon template, © 2024-2026 NXP.
