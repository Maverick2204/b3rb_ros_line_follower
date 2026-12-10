# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node
import time
import re
import json
import math
import signal
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String
from synapse_msgs.msg import EdgeVectors, ServerCommunication

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN = -1.0
TURN_MAX = 1.0

# ---------------------------------------------------------------------------
# SCOPE NOTE: lane following, obstacle avoidance, QR-triggered zone
# detection, server registration/ack handling, multi-sign positional
# routing (pairing each letter with its own arrow icon, via object_recog.py),
# the post-mission parking/exit flow, and an operator-driven manual override
# are all implemented.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DRIVING SPEEDS - these are METRES PER SECOND, not an abstract throttle.
# ---------------------------------------------------------------------------
# cerebri maps the Joy thrust axis straight through to velocity:
#   omega_fwd = max_velocity * joy.axes[JOY_AXES_THRUST] / wheel_radius
# (app/b3rb/src/manual.c) with CONFIG_CEREBRI_B3RB_MAX_VELOCITY_MM_S = 1000,
# so 1.0 on the axis is 1.0 m/s and that is the platform's hard ceiling.
#
# FIX 3 - THE 50-MINUTE LAP. SPEED_APPROACH used to be applied whenever
# mission_state was APPROACH_TARGET or DRIVE_TO_PARKING. But APPROACH_TARGET is
# the state for the ENTIRE drive toward each target, not just the final
# close-in, so every leg ran at 0.10 m/s and SPEED_CRUISE was never once used.
# 50 minutes at 10 cm/s is ~300 m of travel: one city lap with six stops. The
# cap is now distance-gated (APPROACH_SLOWDOWN_DISTANCE) so it applies where it
# was always meant to - the last metre before a building.
#
# ADAPT ME: SPEED_CRUISE is the single lap-time knob. It is set to a deliberate
# middle ground, not the 1.0 ceiling: the lane ROI is only the bottom 22.5% of
# the frame (a short preview) and control runs at 10Hz, so there is a real point
# past which the buggy cannot correct in time. If the final track punishes it,
# lower this ONE number and everything else scales with it.
SPEED_CRUISE = 0.45       # straights, both lane edges visible
SPEED_SINGLE_EDGE = 0.28  # slower when only one lane edge is visible (less certain)
SPEED_NO_EDGE = 0.22      # slower still when no lane edges are visible at all
SPEED_APPROACH = 0.14     # final close-in on a target QR/building only

# Only slow to SPEED_APPROACH once a building is genuinely this close.
# Ordering that must hold: this > ZONE_EXIT_DISTANCE > ZONE_ENTRY_DISTANCE, so
# the buggy is already slow before it can register, with braking room to spare.
APPROACH_SLOWDOWN_DISTANCE = 0.95

# Corner slowdown. Rather than one speed that compromises between straights and
# bends, scale with how hard we are steering: full SPEED_CRUISE when tracking
# straight, easing to SPEED_MIN_IN_CURVE at CURVE_TURN_FULL of steering. This is
# what makes a higher straight-line speed safe - the buggy sheds speed by itself
# entering a bend instead of understeering across a lane line.
SPEED_MIN_IN_CURVE = 0.20
CURVE_TURN_FULL = 0.60

# Steering gain for the edge-vector centerline controller. ADAPT ME: tune
# against real footage - too high oscillates/overshoots at curves, too low
# drifts out of lane on tight turns.
STEER_KP = 0.9
# FIX 6 - single-edge steering was bang-bang: a fixed +/-0.5 regardless of how
# far off the edge actually was. With the smoothing filter that produces a weave
# whose phase depends on where it started, which is a direct source of the
# run-to-run trajectory differences. It is now PROPORTIONAL: servo the lone edge
# toward the position it would occupy if we were properly placed in the lane.
# SINGLE_EDGE_BIAS is retained as the authority CAP so the worst case is
# identical to the old behaviour and never more aggressive.
SINGLE_EDGE_BIAS = 0.5
# Where a single visible edge should sit, as a fraction of image width from its
# own side of the frame. 0.30 means "the left line belongs about a third of the
# way across", which is roughly true when centred in a lane.
SINGLE_EDGE_TARGET_FRAC = 0.30

# Exponential smoothing factor for the turn command (0-1). Lower = smoother
# but slower to react; higher = snappier but more sensitive to single-frame
# noise. Safety net against any one noisy/transient vector reading (e.g.
# right as a fork/intersection enters frame) causing an abrupt swerve.
TURN_SMOOTHING_ALPHA = 0.4

# LIDAR sector fractions (of the full ranges array), expressed as (start,
# end) fractions of the array. Assumes a full 360 deg scan where index 0 =
# -180 deg (rear) and angle increases counterclockwise through the array's
# midpoint = 0 deg (straight ahead), per REP-103 (+90 deg = left, -90 deg =
# right of the buggy's forward direction).
# ADAPT ME: verify against your LIDAR's actual angle_min/angle_max/direction
# using the NXP debug tool's LiDAR map view - flip LEFT/RIGHT below if the
# buggy swerves the wrong way around obstacles.
FRONT_SECTOR_FRACTION = (7 / 18, 11 / 18)
RIGHT_SECTOR_FRACTION = (3 / 18, 6 / 18)     # roughly -120 deg to -60 deg
LEFT_SECTOR_FRACTION = (12 / 18, 15 / 18)    # roughly +60 deg to +120 deg

# Scaled with the speed increase: at 0.10 m/s the buggy covered 1 cm per 10Hz
# tick so 0.35 m was ample; at SPEED_CRUISE it covers ~4.5 cm per tick.
OBSTACLE_STOP_DISTANCE = 0.55
OBSTACLE_AVOID_SPEED = 0.15
OBSTACLE_AVOID_TURN = 0.7

# ===========================================================================
# FIX 4 - FORWARD-PATH GUARD: obstacle avoidance that can actually run.
# ===========================================================================
# The old avoidance block required
#   drive_enabled AND obstacle_in_front AND NOT suppress_obstacle_avoid
# but the suppress list covered APPROACH_TARGET, AT_TARGET_ZONE,
# DRIVE_TO_PARKING and AT_PARKING_ZONE - every state in which the buggy moves -
# and in the remaining states drive_enabled is False. There was NO reachable
# state in which it fired, so obstacles were never reacted to at all. That block
# is now deleted outright and replaced by this guard.
#
# The suppression existed for a real reason: a target building IS a close-range
# obstruction we deliberately drive up to, and OBSTACLE_STOP_DISTANCE is larger
# than ZONE_ENTRY_DISTANCE, so a naive always-on avoidance would dodge its own
# destination. The guard solves that with EVIDENCE rather than a state list - it
# stands down only when the QR we can actually read matches the current target
# (or on the final parking approach, which has no QR).
#
# CONE GEOMETRY - this is what fixed the "collides at the very last second"
# pattern. An off-centre obstacle's BEARING GROWS as the buggy closes on it: at
# 2 m it sits inside a narrow forward cone, but at 0.5 m it has slid OUT of it.
# A guard using only the narrow cone therefore released just before impact and
# the buggy re-accelerated into a corner clip. So: the narrow +/-20 deg cone
# watches far ahead, and inside FRONT_GUARD_WIDE_SLOW_DISTANCE the WIDE +/-40 deg
# cone takes over. 0.45 m at 40 deg off-axis is only ~0.29 m lateral - well
# within corner-clip range of the chassis.
FRONT_NARROW_SECTOR_FRACTION = (8 / 18, 10 / 18)   # +/-20 deg around forward

FRONT_GUARD_SLOW_DISTANCE = 0.85      # in-path, far: shed speed early
FRONT_GUARD_SLOW_SPEED = 0.22
FRONT_GUARD_WIDE_SLOW_DISTANCE = 0.60  # close range: switch to the wide cone
FRONT_GUARD_DODGE_DISTANCE = 0.45      # last resort: steer around at creep speed
FRONT_GUARD_DODGE_SPEED = 0.12

# Range within which the guard may stand down for our own destination, and then
# only with positive QR evidence. Must stay above FRONT_GUARD_DODGE_DISTANCE and
# above ZONE_ENTRY_DISTANCE so a genuine target always registers before the
# guard could interfere - a FAKE hospital never matches, so it gets dodged.
TARGET_APPROACH_SUPPRESS_DISTANCE = 0.90

# Sensor-liveness failsafe. If the camera/vector pipeline stalls (the vectors
# node shares CPU with YOLO inference; starvation was observed directly),
# control_loop keeps replaying the last steering command blind. Cap speed until
# frames resume.
VECTORS_STALE_SEC = 0.7
VECTORS_STALE_SPEED = 0.12

# Distance (m) from a building's LIDAR return (front OR side - buildings
# sit alongside the road, not necessarily dead ahead) at which we consider
# ourselves "inside" its zone. There's no dedicated zone topic in this
# framework, so proximity is the proxy. Per the comms protocol doc, sending
# a message outside the true zone gets INVALID + a score deduction, so tune
# conservatively (require closer proximity) rather than optimistically.
# ADAPT ME: tune against the actual arena using the NXP debug tool.
ZONE_ENTRY_DISTANCE = 0.60
ZONE_EXIT_DISTANCE = 0.85   # hysteresis so we don't flicker in/out at the edge

# Separate distance pair for "inside the final parking slot" - same
# LIDAR-proximity proxy approach as ZONE_ENTRY/EXIT_DISTANCE (no dedicated
# parking geometry/topic exists either), kept as its own constants since a
# marked parking bay's real geometry may differ from a building zone's.
# ADAPT ME: tune against the actual arena's parking slot.
PARKING_ZONE_ENTRY_DISTANCE = 0.60
PARKING_ZONE_EXIT_DISTANCE = 0.85

# Per the comms protocol doc: after the final hospital delivery is acked,
# the server's next push carries this sentinel instead of a new target
# label (mission complete -> proceed to parking). The same literal string
# is reused later as the server's final park confirmation - these are two
# different contexts, only ever interpreted correctly because each is
# handled in its own mission-state-gated branch (see _handle_server_push
# vs _handle_parking_push). Never compare against this constant elsewhere.
SERVER_OK_MSG = "OK"

# Payload sent once inside the parking zone, per the protocol doc's bonus step.
PARKED_PAYLOAD = "PARKED"

# Sign-directed CONTOUR FOLLOWING (Left/Right/Straight only - see SCOPE
# NOTE). Earlier designs tried to dead-reckon the turn itself open-loop
# (fixed pulse -> one-shot latch -> yaw-based release via odometry) and,
# even once the mechanics worked reliably, kept ending up off the pavement -
# because a fixed-curvature blind arc has no visual knowledge of the real
# road's curve, and tuning a "correct" radius for one specific curve is
# exactly the kind of track-specific hardcoding that breaks the moment the
# next round uses a different track.
#
# Instead: bias the lane-following reference point itself toward whichever
# edge we're meant to be hugging (self.lane_keep_side, set in
# sign_board_callback), and let normal lane-following - which reacts to
# whatever the camera actually sees - do the steering. At a fork, hugging
# the left edge naturally continues onto whichever branch that edge
# belongs to; this works on ANY track's curve shape because it's reactive,
# not a memorized arc. See edge_vectors_callback for the implementation.
#
# Fraction of the lane's half-width (in image pixels) to shift the followed
# reference point toward the kept edge, when both lane edges are visible.
# ADAPT ME: too large risks touching/crossing the line (Lane Jump penalty);
# too small won't meaningfully bias which branch gets taken at a fork.
LANE_KEEP_OFFSET_FRAC = 0.6

# Extra steering nudge added toward the kept side when only ONE lane edge
# is visible (on top of edge_vectors_callback's existing single-edge
# fallback) - keeps favoring the intended branch even when the other edge
# has temporarily dropped out of view (expected right at a fork).
LANE_KEEP_SINGLE_EDGE_NUDGE = 0.2

# Steering authority applied when NO lane edges are visible at all AND a sign
# has committed us to a turn.
#
# This is where the turn actually gets EXECUTED, and its absence was why
# sign-directed routing never worked. Confirmed directly in testing: right at
# a fork the edge-vector node reports
# "candidates_left=0 candidates_right=0 chosen_x=[None, None]" - an open
# junction is a wide white area with no black boundary anywhere in the bottom
# crop, so vector_count drops to 0. The edge-hugging bias above lives only in
# the 2-edge branch, so at precisely the moment the turn was needed there were
# no edges left to bias and this branch hardcoded turn=0.0 - the buggy sailed
# straight through the junction no matter what the sign board said, then
# reached the wrong building (observed: drove to PATIENT_2 while the board
# clearly read A=LEFT for PATIENT_1).
#
# Sign convention: POSITIVE turn = LEFT (consistent with the 2-edge branch,
# where a leftward target_x yields a negative error and turn = -STEER_KP *
# error, and with LANE_KEEP_SINGLE_EDGE_NUDGE being added for LEFT).
# ADAPT ME: too low won't clear the junction before edges reappear; too high
# risks over-rotating past the branch. TURN_SMOOTHING_ALPHA ramps it in over
# ~3 frames rather than applying it as a step.
NO_EDGE_COMMITTED_TURN = 0.6

# Consecutive frames with BOTH lane edges visible again, after having entered
# a junction, before the turn is considered finished and the edge-hugging bias
# is released back to centered.
#
# Without this release the bias persisted for the whole approach (it's only
# reset on a mission-state transition), so after completing a turn the buggy
# kept hugging that edge at LANE_KEEP_OFFSET_FRAC (60% of the lane's
# half-width) all the way down the next straight - directly risking the Lane
# Jump penalty for touching/crossing the black boundary. Releasing once both
# edges are stably reacquired means the aggressive hug only lasts as long as
# the turn genuinely needs it. Purely reactive (no odometry, no dead
# reckoning): "both edges stable again" IS the geometric signal that we've
# settled into a single lane on the new road.
TURN_RELEASE_STREAK = 5

# ===========================================================================
# FIX 5 - the turn bias could latch for an entire leg.
# ===========================================================================
# Release used to require TURN_RELEASE_STREAK consecutive frames with BOTH edges
# visible. The contour detector frequently reports 0 or 1 edges even on good
# road, so the streak kept resetting: in one run log '[turn] complete' never
# appeared at all and the LEFT hug persisted for the whole next leg (~80 s),
# pinning the buggy against the roadside exactly where trees and postboxes
# stand, and risking a Lane Jump the entire way.
#
# Two changes, both needed:
#   a) accept >= 1 edge as "settled in a lane" - one reacquired boundary is what
#      this track actually provides, and demanding two is what starved it.
#   b) an absolute timeout from junction entry, so ANY failure of the reactive
#      release still ends the hug. A junction crossing takes a few seconds at
#      in-junction speeds, so this can never cut a real turn short - and the
#      streak release still fires first whenever the detector cooperates.
TURN_RELEASE_MIN_EDGES = 1
TURN_RELEASE_TIMEOUT_SEC = 8.0

# Minimum apparent sign-board size (tallest relevant detection box's height,
# as a fraction of image height) required before we act on its directional
# guidance. Without this gate, the buggy swerves toward a sign the INSTANT
# it enters the camera frame - often far down the road, well before the
# actual junction (observed in testing as an early, unwarranted turn).
# ADAPT ME: tune against the arena - the board should be close/legible, not
# just barely detected.
SIGN_TRIGGER_SIZE = 0.035

# Maximum vertical box-center position (fraction of image height, 0=top,
# 1=bottom) before we act on a sign's directional guidance. These are
# overhead gantry signs - wide, so they're legible/large from a distance
# while the buggy is still on a straight stretch well before the real
# junction (confirmed directly in testing: SIGN_TRIGGER_SIZE alone was
# crossed immediately, and the buggy turned before any physical branch
# existed yet). cy is a geometric proxy for "how close am I to actually
# driving under this board": as the buggy approaches and passes underneath,
# the board rises toward the top of frame (cy shrinks toward 0) - so a LOW
# cy means close, not a high one. Both SIGN_TRIGGER_SIZE and SIGN_TRIGGER_CY
# must be satisfied together (size = legible, cy = actually near).
# ADAPT ME: tune against the arena - watch the cy values logged in "Heard
# Sign Board" / "Detected sign mapping" as the buggy approaches a real
# junction and set this just above the cy seen right at the turn point.
#
# Lowered from 0.30: a run that turned too early (off the pavement, before
# any real branch existed) triggered in the SAME cy~0.25-0.29 range as a
# run that turned correctly - the vision-based cy estimate itself carries
# enough frame-to-frame noise (consistent with the letter/direction
# flickering seen elsewhere in testing) that 0.30 didn't reliably mean "the
# same physical distance" every run. Tightening buys more margin against
# that noise, though it can't make cy perfectly deterministic on its own.
# FIX 11 - raised 0.15 -> 0.20 to match the higher cruise speed. The runner needs
# SIGN_CONFIRM_STREAK qualifying readings inside this window; at 0.45 m/s the
# buggy covers ~1.5x more ground between readings than at the old 0.20 m/s, so
# the old window yielded too few samples and a correctly-read turn was sometimes
# never committed. 0.20 stays clearly below the 0.25-0.29 band where the
# historical too-early turns occurred - and unlike then, committing no longer
# steers immediately: the hard turn still waits for the lane edges to drop out
# (_update_turn_phase), so an early commit only engages the gentle bias sooner.
SIGN_TRIGGER_CY = 0.20

# Consecutive size-qualifying readings that must agree on the SAME direction
# for our target letter before we actually act on it. Observed directly in
# testing: the letter<->arrow pairing in object_recog.py can flip (e.g. our
# target letter reads LEFT one frame, RIGHT the next) on boards with several
# icons packed close together, especially before the buggy is close/square-on
# to the board. Acting on a single frame risks committing to a noisy reading;
# requiring a short streak filters that out at the cost of a little latency.
# ADAPT ME: raise if you still see wrong-direction commits; a real detection
# pipeline improvement (e.g. cropping/magnifying the board before inference)
# would fix the pairing noise at the source, but this is the cheap mitigation.
SIGN_CONFIRM_STREAK = 2

# Per the comms protocol: the server retries up to 5x if it doesn't get our
# ack for something IT sent us - we don't need to retry our own outgoing
# sends. This timeout is purely for logging/visibility.
SERVER_ACK_WARN_TIMEOUT_SEC = 3.0


# ===========================================================================
# MANUAL OVERRIDE
# ===========================================================================
# A human takes the wheel, and ONLY ever because they asked to. There is
# deliberately no automatic handover (e.g. auto-detecting a collision or an
# unresolvable intersection) - that couldn't be identified reliably enough to
# be trusted with interrupting a run. Manual mode engages solely on an
# operator command over /manual_cmd - an explicit MANUAL, or simply steering
# (any non-zero DRIVE).
#
# Typical uses: backing out of something the buggy has run into (the
# autonomous controller has no reverse behaviour at all), and creeping
# through a junction by hand rather than letting it guess.
#
# line_follower stays the ONLY publisher of /cerebri/in/joy in both modes;
# the teleop node (b3rb_ros_manual_drive.py) just supplies numbers. Two Joy
# publishers were already observed fighting each other into a standstill.

# Deadman: if no /manual_cmd arrives for this long while in manual mode, the
# buggy is stopped. Without it, losing the teleop (closed terminal, killed
# node) would leave cerebri latching the last human command indefinitely -
# the same latching behaviour that _publish_disarm exists to defend against.
MANUAL_CMD_TIMEOUT_SEC = 1.0

# Ceiling on manual speed, applied on top of whatever the teleop sends.
MANUAL_SPEED_LIMIT = 0.35


# QR payloads observed in practice are wrapped like '{LOC: PATIENT_2}', but
# the server's next-target pushes use bare labels (e.g. 'HOSPITAL_1', or per
# the protocol doc's own example, single letters like 'X'). Comparing these
# directly with strict string equality silently fails to match - this
# pattern strips the wrapper (if present) so both sides compare on equal
# footing regardless of which format either one happens to use.
#
# BUG FIX: the capture group was non-greedy ([^}]+?) with a fully OPTIONAL
# trailing '\}?' - since nothing after the group is mandatory, the regex
# engine satisfied the whole pattern with the shortest possible capture
# (ONE character). normalize_target('{LOC: PATIENT_1}') was returning 'P',
# not 'PATIENT_1' - confirmed directly, this silently broke every QR-vs-
# target comparison against a wrapped reading (the buggy could scan the
# CORRECT QR and still get rejected as a mismatch). [^}] already excludes
# the closing brace, so greedy ([^}]+) naturally stops at the first '}' (or
# end of string) without needing non-greedy at all - this is the fix.
LOC_WRAPPER_PATTERN = re.compile(r'\{?\s*LOC\s*:\s*([^}]+)\s*\}?', re.IGNORECASE)


def normalize_target(text):
    """Strip an optional '{LOC: ...}' wrapper and normalize case/whitespace
    for robust comparison between QR payloads and server-assigned targets."""
    if text is None:
        return None
    match = LOC_WRAPPER_PATTERN.search(text)
    core = match.group(1) if match else text
    return core.strip().upper()


# Confirmed sign-to-building map (per NXP challenge description): sign
# boards show letters A/B/C for patient buildings and X/Y/Z for hospitals.
BUILDING_TO_LETTER = {
    "PATIENT_1": "A", "PATIENT_2": "B", "PATIENT_3": "C",
    "HOSPITAL_1": "X", "HOSPITAL_2": "Y", "HOSPITAL_3": "Z",
}
SIGN_LETTERS = {"A", "B", "C", "X", "Y", "Z"}


def letter_for(normalized_text):
    """
    Resolve an already-normalize_target()'d string to its canonical sign
    letter, whether it's a full building name (from a QR scan, e.g.
    'PATIENT_1') or already a bare letter (from the server, e.g. 'A') -
    the Municipality Server protocol (confirmed via the official
    run_server.py test tool and its mission pairing table
    A->X->B->Y->C->Z->OK) communicates EXCLUSIVELY in bare letters, never
    building names. Used to compare a QR reading against a server-assigned
    target on equal footing regardless of which form either side is in, and
    to translate a scanned QR's building name into what must actually be
    SENT to the server. Returns None if unrecognized.
    """
    if normalized_text in BUILDING_TO_LETTER:
        return BUILDING_TO_LETTER[normalized_text]
    if normalized_text in SIGN_LETTERS:
        return normalized_text
    return None


# Per the ASK workflow doc, the mission always starts by locating Patient 1.
# Setting this as the initial expected_target (rather than None/"accept any
# QR") matters beyond just correctness: _target_letter()/sign_board_callback
# only apply sign-directed steering once expected_target is set, so leaving
# it None until the first QR is scanned meant the buggy got NO turn guidance
# at all at the very first junction - it would drive straight through
# regardless of what the sign boards said.
FIRST_PATIENT_TARGET = "PATIENT_1"


class Mission:
    """Mission phase constants for the buggy's internal state machine."""
    APPROACH_TARGET = "APPROACH_TARGET"              # driving toward a QR matching self.expected_target
    AT_TARGET_ZONE = "AT_TARGET_ZONE"                # in zone, sent QR text, waiting for server ack
    WAIT_NEXT_TARGET = "WAIT_NEXT_TARGET"            # acked; waiting for server's next-target push
    DRIVE_TO_PARKING = "DRIVE_TO_PARKING"            # mission complete signalled; driving to parking, no expected_target/QR involved
    AT_PARKING_ZONE = "AT_PARKING_ZONE"              # in parking-zone proximity; sent PARKED, waiting for generic ack
    WAIT_PARK_CONFIRM = "WAIT_PARK_CONFIRM"          # PARKED acked; waiting for server's final "OK" confirmation push
    DONE = "DONE"                                     # terminal - parked & confirmed, mission complete


class LineFollower(Node):
    """
    Core controller Node for the B3RB buggy.
    Implements: lane following, obstacle avoidance, QR-triggered zone
    detection + server registration/ack handling, directional sign
    steering bias, the post-mission parking/exit flow, and an
    operator-driven manual override - see SCOPE NOTE above.
    """
    def __init__(self):
        super().__init__('line_follower')

        # ------------------ Subscriptions ------------------
        self.subscription_vectors = self.create_subscription(
            EdgeVectors, '/edge_vectors', self.edge_vectors_callback, QOS_PROFILE_DEFAULT)
        self.subscription_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, QOS_PROFILE_DEFAULT)
        self.subscription_server = self.create_subscription(
            ServerCommunication, '/ServerCommunication',
            self.server_communication_callback, QOS_PROFILE_DEFAULT)
        self.subscription_qr = self.create_subscription(
            String, '/qr_detection', self.qr_detection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection', self.sign_board_callback, QOS_PROFILE_DEFAULT)
        # Human teleop input - see the MANUAL OVERRIDE note above.
        self.subscription_manual = self.create_subscription(
            String, '/manual_cmd', self.manual_cmd_callback, QOS_PROFILE_DEFAULT)

        # ------------------ Publishers ------------------
        self.publisher_joy = self.create_publisher(Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_server = self.create_publisher(
            ServerCommunication, '/ServerCommunication', QOS_PROFILE_DEFAULT)
        # Tells edge_vectors_publisher which side (if any) we're deliberately
        # hugging right now, so IT can stop preferring frame-to-frame
        # continuity on that side while we're mid-turn - see b3rb_ros_edge_vectors.py.
        self.publisher_lane_keep_hint = self.create_publisher(
            String, '/lane_keep_hint', QOS_PROFILE_DEFAULT)
        # Current drive mode, so the teleop (and any debug panel) can show
        # whether the buggy is under human or autonomous control.
        self.publisher_manual_mode = self.create_publisher(
            String, '/manual_mode', QOS_PROFILE_DEFAULT)

        # ------------------ Driving state ------------------
        # FIX 7 - starts at ZERO, not SPEED_CRUISE. control_loop publishes at
        # 10Hz immediately, so the old init drove the buggy at cruise speed
        # before the first camera frame had even arrived - blind. The first
        # edge-vector frame sets the real speed a fraction of a second later.
        self.target_speed = 0.0
        self.target_turn = 0.0
        self._smoothed_turn = 0.0
        self.drive_enabled = True   # False while stopped/registering inside a zone
        self._last_vectors_at = time.time()   # sensor liveness - see VECTORS_STALE_SEC

        # ------------------ LIDAR state ------------------
        self.front_min_dist = float('inf')
        self.left_min_dist = float('inf')
        self.right_min_dist = float('inf')
        self.front_narrow_dist = float('inf')  # +/-20 deg in-path cone - see the guard
        self.min_building_dist = float('inf')  # min of front/left/right - zone-proximity proxy
        self.obstacle_in_front = False

        # ------------------ Sign-directed contour following ------------------
        self.lane_keep_side = None              # None (centered) / "LEFT" / "RIGHT" - persists for
                                                 # the rest of the current approach; reset wherever
                                                 # mission_state (re)enters APPROACH_TARGET or
                                                 # DRIVE_TO_PARKING (see LANE_KEEP_OFFSET_FRAC)
        self._sign_candidate_letter = None      # letter+direction awaiting confirmation streak
        self._sign_candidate_direction = None
        self._sign_candidate_streak = 0
        # Turn execution phase: None (not turning) -> "COMMITTED" (a confirmed
        # sign told us to turn; waiting to actually reach the junction) ->
        # "IN_JUNCTION" (lane edges have dropped out, turn being executed) ->
        # released back to None once both edges are stably reacquired.
        # See NO_EDGE_COMMITTED_TURN / TURN_RELEASE_STREAK.
        self._turn_phase = None
        self._lane_reacquired_streak = 0
        self._in_junction_since = 0.0   # for TURN_RELEASE_TIMEOUT_SEC

        # ------------------ Manual override ------------------
        # See the MANUAL OVERRIDE note above the constants.
        self.manual_mode = False
        self._manual_reason = None
        self._manual_speed = 0.0
        self._manual_turn = 0.0
        self._last_manual_cmd_at = 0.0

        # ------------------ Mission state ------------------
        self.mission_state = Mission.APPROACH_TARGET
        self.expected_target = FIRST_PATIENT_TARGET
        self.last_qr_seen = None

        # ------------------ Server protocol bookkeeping ------------------
        # uid is uint8 (0-255) per ServerCommunication.msg - roll over.
        self.uid_counter = 0
        self.pending_uid = None
        self.pending_payload = None
        self.pending_msg_sent_at = 0.0
        self.processed_incoming_uids = set()  # avoid double-processing duplicate pushes
        self._warned_stale_uid = None

        # Timer to publish drive commands at 10Hz
        self.control_timer = self.create_timer(0.1, self.control_loop)

        self.get_logger().info(
            "Line Follower controller initialized. Lane-following + obstacle avoidance "
            "+ QR/server registration + parking/exit flow active. Manual override "
            "available: run 'ros2 run b3rb_ros_line_follower manual'.")

    # =====================================================================
    # Low-level drive helpers
    # =====================================================================
    def rover_move_manual_mode(self, speed, turn):
        self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
        self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

    def stop_rover(self):
        self.rover_move_manual_mode(0.0, 0.0)
        # FIX 8 - also flush the steering filter. Without this, the first frames
        # after a zone stop resume from whatever the filter held on the PREVIOUS
        # leg, giving a run-dependent swerve on every single departure. That
        # compounds into visibly different trajectories between runs.
        self._smoothed_turn = 0.0

    # =====================================================================
    # Forward-path guard - see the FIX 4 note by the constants
    # =====================================================================
    def _target_approach_expected(self):
        """
        True when the mass filling the path ahead is, on actual evidence, the
        destination we are meant to drive up to - so the guard stands down and
        the normal arrival/registration behaviour runs untouched.
        """
        if self.mission_state in (Mission.AT_TARGET_ZONE, Mission.AT_PARKING_ZONE):
            return True
        if self.mission_state == Mission.APPROACH_TARGET:
            # Evidence = the QR we can actually read matches our current target.
            # A wrong building or a FAKE hospital dead ahead does not qualify, so
            # those get steered around instead of approached.
            target_letter = self._target_letter()
            return (target_letter is not None
                    and letter_for(normalize_target(self.last_qr_seen)) == target_letter)
        if self.mission_state == Mission.DRIVE_TO_PARKING:
            # Parking has no QR to confirm against; proximity is the only cue.
            return self.min_building_dist < PARKING_ZONE_EXIT_DISTANCE
        return False

    def _forward_path_guard(self, speed, turn):
        """
        The active collision defence. Layered ON TOP of the normal lane/turn
        output every control tick, and deliberately transparent to the steering
        filter (_smoothed_turn is never polluted by a dodge), so the instant the
        path clears, lane following resumes exactly where it left off. Never
        touches mission state.
        """
        # No fresh lane frames means we are steering blind - cap speed until the
        # pipeline recovers.
        if (time.time() - self._last_vectors_at) > VECTORS_STALE_SEC:
            speed = min(speed, VECTORS_STALE_SPEED)

        narrow = self.front_narrow_dist
        wide = self.front_min_dist
        # Clear only if far in the narrow cone AND clear at close range in the
        # wide cone. Both checks matter - see the cone geometry note in FIX 4.
        if narrow >= FRONT_GUARD_SLOW_DISTANCE and wide >= FRONT_GUARD_WIDE_SLOW_DISTANCE:
            return speed, turn

        if self._target_approach_expected():
            # Our own destination fills the path - arrive gently, never dodge.
            return min(speed, SPEED_APPROACH), turn

        if wide < FRONT_GUARD_DODGE_DISTANCE:
            # Last resort: creep around it. Wide cone on purpose - by this range
            # an about-to-be-clipped obstacle has usually slid out of the narrow
            # one. Prefer the side a sign has committed us to when that side is
            # clear, so a dodge inside a junction does not cost us the branch (a
            # tree in a junction mouth was struck exactly that way).
            if self.lane_keep_side == "LEFT" and self.left_min_dist > FRONT_GUARD_DODGE_DISTANCE:
                return FRONT_GUARD_DODGE_SPEED, OBSTACLE_AVOID_TURN
            if self.lane_keep_side == "RIGHT" and self.right_min_dist > FRONT_GUARD_DODGE_DISTANCE:
                return FRONT_GUARD_DODGE_SPEED, -OBSTACLE_AVOID_TURN
            dodge = (OBSTACLE_AVOID_TURN if self.left_min_dist >= self.right_min_dist
                     else -OBSTACLE_AVOID_TURN)
            return FRONT_GUARD_DODGE_SPEED, dodge

        # In-path but not yet critical: shed speed so that if the dodge tier does
        # engage, it starts from a slow, controllable speed. Covers both triggers
        # - distant-but-centred (narrow) and close-but-off-centre (wide).
        return min(speed, FRONT_GUARD_SLOW_SPEED), turn

    # =====================================================================
    # Manual override - see the MANUAL OVERRIDE note above the constants
    # =====================================================================
    def manual_cmd_callback(self, message):
        """
        Handle a teleop command. Accepts plain text so it can equally be sent
        from the CLI or a debug panel:
            DRIVE <speed> <turn>   drive (negative speed reverses)
            STOP                   zero the controls, stay in manual
            MANUAL                 take over
            AUTO                   hand control back to the autonomous stack
        """
        raw = (message.data or "").strip()
        if not raw:
            return
        parts = raw.split()
        verb = parts[0].upper()

        if verb == "AUTO":
            self._exit_manual("teleop requested resume")
            return

        if verb == "MANUAL":
            self._enter_manual("requested by operator")
            return

        if verb == "STOP":
            self._manual_speed = 0.0
            self._manual_turn = 0.0
            self._last_manual_cmd_at = time.time()
            return

        if verb == "DRIVE":
            try:
                speed = float(parts[1])
                turn = float(parts[2])
            except (IndexError, ValueError):
                self.get_logger().warn(
                    f"Malformed manual command '{raw}' - expected 'DRIVE <speed> <turn>'.")
                return
            # A DRIVE command is itself a takeover request: reaching for the
            # keys should not also require pressing 'm' first. But an idle
            # teleop republishing zeros must NOT keep yanking control back
            # after the operator has resumed autonomous.
            if not self.manual_mode and (abs(speed) > 1e-3 or abs(turn) > 1e-3):
                self._enter_manual("operator took the controls")
            self._manual_speed = max(-MANUAL_SPEED_LIMIT, min(MANUAL_SPEED_LIMIT, speed))
            self._manual_turn = max(TURN_MIN, min(TURN_MAX, turn))
            self._last_manual_cmd_at = time.time()
            return

        self.get_logger().warn(f"Unknown manual command '{raw}'.")

    def _enter_manual(self, reason):
        if self.manual_mode:
            return
        self.manual_mode = True
        self._manual_reason = reason
        self._manual_speed = 0.0
        self._manual_turn = 0.0
        self._last_manual_cmd_at = time.time()
        self.stop_rover()
        self.get_logger().warn(
            f"[manual] MANUAL MODE - {reason}. Autonomous driving is suspended; "
            f"drive with the 'manual' teleop node, press 'r' to resume.")
        self._publish_manual_mode()

    def _exit_manual(self, reason):
        if not self.manual_mode:
            return
        self.manual_mode = False
        self._manual_reason = None
        self._manual_speed = 0.0
        self._manual_turn = 0.0
        self.get_logger().info(f"[manual] AUTONOMOUS resumed ({reason}).")
        self._publish_manual_mode()
        # FIX 9 - the mission callbacks are suspended while a human drives, so a
        # buggy parked inside a target zone by hand would sit there unregistered
        # until the next LIDAR or QR event happened to re-trigger. Re-evaluate
        # immediately on handback.
        self._maybe_enter_target_zone()
        self._maybe_enter_parking_zone()

    def _publish_manual_mode(self):
        message = String()
        message.data = (f"MANUAL: {self._manual_reason}" if self.manual_mode else "AUTO")
        self.publisher_manual_mode.publish(message)

    def control_loop(self):
        """
        Timer callback (10Hz). Publishes the current drive command and does
        time-based bookkeeping (stale-ack warnings). Priority order each
        tick: manual override > obstacle avoidance > drive_enabled=False
        (stopped in a zone) > normal lane-following output.
        """
        if self.pending_uid is not None:
            stale = (time.time() - self.pending_msg_sent_at) > SERVER_ACK_WARN_TIMEOUT_SEC
            if stale and self._warned_stale_uid != self.pending_uid:
                self.get_logger().warn(
                    f"Still no ack for our uid={self.pending_uid} ('{self.pending_payload}') "
                    f"after {SERVER_ACK_WARN_TIMEOUT_SEC}s.")
                self._warned_stale_uid = self.pending_uid

        self._publish_manual_mode()

        # MANUAL takes priority over everything: no obstacle avoidance, no
        # drive_enabled gating. The operator is driving deliberately (very
        # possibly reversing out of something the autonomous stack would have
        # tried to steer around), so nothing may override them.
        if self.manual_mode:
            stale = (time.time() - self._last_manual_cmd_at) > MANUAL_CMD_TIMEOUT_SEC
            speed = 0.0 if stale else self._manual_speed
            turn = 0.0 if stale else self._manual_turn
            msg = Joy()
            msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
            msg.axes = [0.0, speed, 0.0, turn]
            self.publisher_joy.publish(msg)
            return

        speed = self.target_speed
        turn = self.target_turn

        # FIX 4 - the old state-based obstacle block lived here and was
        # unreachable in every driving state (see the FORWARD-PATH GUARD note).
        # It is gone; the guard below is the single, always-active collision
        # defence, and it distinguishes a real obstacle from our own destination
        # by evidence rather than by mission state.
        if not self.drive_enabled:
            speed = 0.0
            turn = 0.0
        else:
            turn = max(min(turn, TURN_MAX), TURN_MIN)
            speed, turn = self._forward_path_guard(speed, turn)

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]  # Manual override button configuration
        msg.axes = [0.0, speed, 0.0, turn]
        self.publisher_joy.publish(msg)

        hint_msg = String()
        hint_msg.data = self.lane_keep_side or "NONE"
        self.publisher_lane_keep_hint.publish(hint_msg)

    # =====================================================================
    # Edge vectors -> lane centering
    # =====================================================================
    def edge_vectors_callback(self, message):
        # Liveness first, before any early return: this timestamps the SENSOR
        # pipeline, not the control state - see VECTORS_STALE_SEC.
        self._last_vectors_at = time.time()

        if not self.drive_enabled or self.manual_mode:
            return

        width = message.image_width
        if width == 0:
            return
        half_width = width / 2.0

        # Advance the turn state machine BEFORE steering on it, so a released
        # bias takes effect on this very frame rather than one frame late.
        self._update_turn_phase(message.vector_count)

        if message.vector_count == 2:
            left_x = message.vector_1[1].x
            right_x = message.vector_2[1].x
            midpoint_x = (left_x + right_x) / 2.0
            # Contour following: bias the followed reference point toward
            # whichever edge we're meant to be hugging (see LANE_KEEP_OFFSET_FRAC's
            # comment for why) instead of always centering. Reacts to
            # whatever edges the camera actually sees, so it works on any
            # track's curve shape rather than a memorized turn.
            lane_half_width_px = (right_x - left_x) / 2.0
            if self.lane_keep_side == "LEFT":
                target_x = midpoint_x - LANE_KEEP_OFFSET_FRAC * lane_half_width_px
            elif self.lane_keep_side == "RIGHT":
                target_x = midpoint_x + LANE_KEEP_OFFSET_FRAC * lane_half_width_px
            else:
                target_x = midpoint_x
            error = (target_x - half_width) / half_width
            turn = -STEER_KP * error
            speed = SPEED_CRUISE

        elif message.vector_count == 1:
            # FIX 6 - proportional instead of bang-bang. Infer which side this
            # lone edge is on from its position, then servo it toward where it
            # would sit if we were properly placed in the lane. Capped at
            # SINGLE_EDGE_BIAS so the worst case matches the old behaviour.
            edge_x = message.vector_1[1].x
            if edge_x < half_width:
                desired_x = SINGLE_EDGE_TARGET_FRAC * width          # left edge
            else:
                desired_x = (1.0 - SINGLE_EDGE_TARGET_FRAC) * width  # right edge
            error = (edge_x - desired_x) / half_width
            turn = -STEER_KP * error
            turn = max(min(turn, SINGLE_EDGE_BIAS), -SINGLE_EDGE_BIAS)
            # Keep favoring the intended side even with only one edge
            # visible (expected right at a fork, as the far edge rotates
            # out of frame) - a modest nudge on top of the existing
            # fallback, not a full replacement of it.
            if self.lane_keep_side == "LEFT":
                turn += LANE_KEEP_SINGLE_EDGE_NUDGE
            elif self.lane_keep_side == "RIGHT":
                turn -= LANE_KEEP_SINGLE_EDGE_NUDGE
            turn = max(min(turn, TURN_MAX), TURN_MIN)
            speed = SPEED_SINGLE_EDGE

        else:
            # No lane edges visible at all - this is exactly what an open
            # intersection/fork looks like from the bottom crop. If a
            # confirmed sign has committed us to a direction, steer that way
            # under our own authority: this is the ONLY place the turn can
            # actually be executed, because there are no edges left to bias.
            # See NO_EDGE_COMMITTED_TURN for the full rationale.
            if self.lane_keep_side == "LEFT":
                turn = NO_EDGE_COMMITTED_TURN
            elif self.lane_keep_side == "RIGHT":
                turn = -NO_EDGE_COMMITTED_TURN
            else:
                turn = 0.0
            speed = SPEED_NO_EDGE

        # Shed speed in proportion to how hard we're steering - see
        # SPEED_MIN_IN_CURVE. Applied before the approach cap so a bend near a
        # building slows for both reasons, taking whichever is lower.
        turn_fraction = min(1.0, abs(turn) / CURVE_TURN_FULL)
        if speed > SPEED_MIN_IN_CURVE:
            speed = SPEED_MIN_IN_CURVE + (speed - SPEED_MIN_IN_CURVE) * (1.0 - turn_fraction)

        # FIX 3 - the final close-in on a target, now DISTANCE-gated. Applying
        # this for the whole of APPROACH_TARGET is what capped every leg at
        # 0.10 m/s and made a lap take ~50 minutes.
        if (self.mission_state in (Mission.APPROACH_TARGET, Mission.DRIVE_TO_PARKING)
                and self.min_building_dist < APPROACH_SLOWDOWN_DISTANCE):
            speed = min(speed, SPEED_APPROACH)

        self._smoothed_turn = (TURN_SMOOTHING_ALPHA * turn
                                + (1 - TURN_SMOOTHING_ALPHA) * self._smoothed_turn)
        self.rover_move_manual_mode(speed, self._smoothed_turn)

    def _update_turn_phase(self, vector_count):
        """
        Track a sign-directed turn through the junction so the aggressive
        edge-hugging bias is held exactly as long as the turn needs it and
        no longer - see TURN_RELEASE_STREAK for why holding it indefinitely
        is a Lane Jump risk.

        COMMITTED   -> a confirmed sign set a direction; still on the
                       approach with both lane edges visible.
        IN_JUNCTION -> edges have dropped out; we're crossing the junction
                       and NO_EDGE_COMMITTED_TURN is doing the steering.
        released    -> both edges stably reacquired: we're established in a
                       lane on the new road, so re-center.
        """
        # Self-heal: any mission-state transition that clears lane_keep_side
        # directly (re-approach, next-target assignment, parking) also
        # invalidates an in-progress turn, so drop the phase with it.
        if self.lane_keep_side is None:
            self._turn_phase = None
            self._lane_reacquired_streak = 0
            return

        if self._turn_phase == "COMMITTED" and vector_count < 2:
            self._turn_phase = "IN_JUNCTION"
            self._lane_reacquired_streak = 0
            self._in_junction_since = time.time()   # starts TURN_RELEASE_TIMEOUT_SEC
            self.get_logger().info(
                f"[turn] junction reached (lane edges dropped out) - executing "
                f"{self.lane_keep_side} turn")
        elif self._turn_phase == "IN_JUNCTION":
            # FIX 5b - absolute fallback. Without it, a detector that never
            # produces the required run of frames leaves the edge hug latched for
            # the whole next leg, dragging the buggy along the roadside furniture.
            if (time.time() - self._in_junction_since) > TURN_RELEASE_TIMEOUT_SEC:
                self.get_logger().info(
                    f"[turn] releasing {self.lane_keep_side} bias "
                    f"{TURN_RELEASE_TIMEOUT_SEC:.0f}s after junction entry "
                    f"(edge-streak release never fired) - re-centering in lane")
                self.lane_keep_side = None
                self._turn_phase = None
                self._lane_reacquired_streak = 0
            # FIX 5a - >= 1 edge counts as settled, not strictly 2.
            elif vector_count >= TURN_RELEASE_MIN_EDGES:
                self._lane_reacquired_streak += 1
                if self._lane_reacquired_streak >= TURN_RELEASE_STREAK:
                    self.get_logger().info(
                        f"[turn] complete - lane reacquired for "
                        f"{TURN_RELEASE_STREAK} frames, releasing "
                        f"{self.lane_keep_side} bias and re-centering in lane")
                    self.lane_keep_side = None
                    self._turn_phase = None
                    self._lane_reacquired_streak = 0
            else:
                self._lane_reacquired_streak = 0

    # =====================================================================
    # LIDAR -> obstacle avoidance + building-proximity ("zone") detection
    # =====================================================================
    def _sector_min_dist(self, ranges, num_readings, frac_range):
        start = int(num_readings * frac_range[0])
        end = int(num_readings * frac_range[1])
        sector = [r for r in ranges[start:end] if r > 0.0 and not math.isinf(r)]
        return min(sector) if sector else float('inf')

    def lidar_callback(self, message):
        num_readings = len(message.ranges)
        if num_readings == 0:
            return

        ranges = message.ranges
        self.front_min_dist = self._sector_min_dist(ranges, num_readings, FRONT_SECTOR_FRACTION)
        self.left_min_dist = self._sector_min_dist(ranges, num_readings, LEFT_SECTOR_FRACTION)
        self.right_min_dist = self._sector_min_dist(ranges, num_readings, RIGHT_SECTOR_FRACTION)
        self.front_narrow_dist = self._sector_min_dist(
            ranges, num_readings, FRONT_NARROW_SECTOR_FRACTION)
        self.obstacle_in_front = self.front_min_dist < OBSTACLE_STOP_DISTANCE

        # Buildings sit alongside the road, not necessarily dead ahead, so
        # check all three sectors for zone-proximity purposes.
        self.min_building_dist = min(self.front_min_dist, self.left_min_dist, self.right_min_dist)

        # Mission-state machinery is suspended while a human is driving - the
        # operator may be reversing out of a zone or repositioning, and
        # auto-registering mid-recovery would send spurious server traffic.
        if self.manual_mode:
            return

        if self.mission_state == Mission.APPROACH_TARGET and self.min_building_dist < ZONE_ENTRY_DISTANCE:
            self._maybe_enter_target_zone()
        elif self.mission_state == Mission.AT_TARGET_ZONE and self.min_building_dist > ZONE_EXIT_DISTANCE:
            self.get_logger().warn("Left target zone proximity before registering - re-approaching.")
            self.mission_state = Mission.APPROACH_TARGET
            self.drive_enabled = True
            self.lane_keep_side = None
        elif (self.mission_state == Mission.DRIVE_TO_PARKING
                and self.min_building_dist < PARKING_ZONE_ENTRY_DISTANCE):
            self._maybe_enter_parking_zone()
        elif self.mission_state == Mission.AT_PARKING_ZONE and self.min_building_dist > PARKING_ZONE_EXIT_DISTANCE:
            # Symmetric to the AT_TARGET_ZONE case above: drifted out of
            # parking-zone proximity before our PARKED send got acked -
            # re-approach rather than stall.
            self.get_logger().warn("Left parking zone proximity before PARKED was acked - re-approaching.")
            self.mission_state = Mission.DRIVE_TO_PARKING
            self.drive_enabled = True
            self.lane_keep_side = None

    def in_target_zone_now(self):
        return self.min_building_dist < ZONE_ENTRY_DISTANCE

    def in_parking_zone_now(self):
        return self.min_building_dist < PARKING_ZONE_ENTRY_DISTANCE

    # =====================================================================
    # QR detection -> target identification
    # =====================================================================
    def qr_detection_callback(self, message):
        self.last_qr_seen = message.data
        self.get_logger().info(f"Heard QR code: {message.data}")

        if self.manual_mode:
            return

        if self.mission_state == Mission.APPROACH_TARGET:
            # Compare by LETTER, not raw string: the QR gives a full
            # building name (e.g. 'PATIENT_1') while expected_target may
            # already be a bare letter (e.g. 'A', once assigned by the
            # server - see letter_for()'s docstring). A direct string
            # comparison between those two forms would never match.
            scanned_letter = letter_for(normalize_target(message.data))
            if scanned_letter is not None and scanned_letter == self._target_letter():
                self._maybe_enter_target_zone()
            else:
                self.get_logger().warn(
                    f"Scanned '{message.data}' but expecting '{self.expected_target}' - continuing.")

    def _maybe_enter_target_zone(self):
        """
        Only actually stop/send once we're near enough per the LIDAR
        proximity proxy AND the most recent QR we've actually read matches
        what we're currently supposed to be looking for. The second check
        matters because this is called from BOTH qr_detection_callback and
        lidar_callback - without it, being physically close to the
        PREVIOUS target's zone (e.g. right after a next-target gets
        assigned but before the buggy has driven away yet) would re-send a
        stale QR reading forever instead of actually driving toward the
        new target.
        """
        if self.mission_state != Mission.APPROACH_TARGET:
            return
        if not self.in_target_zone_now():
            return
        # Compare by letter - see qr_detection_callback for why a raw
        # string comparison between a QR building name and a possibly
        # bare-letter expected_target would be wrong.
        if letter_for(normalize_target(self.last_qr_seen)) != self._target_letter():
            return

        self.get_logger().info(
            f"Entered target zone (QR='{self.last_qr_seen}'). Stopping and reporting.")
        self.mission_state = Mission.AT_TARGET_ZONE
        self.drive_enabled = False
        self.stop_rover()
        self._send_scanned_qr(self.last_qr_seen)

    def _maybe_enter_parking_zone(self):
        """
        Mirrors _maybe_enter_target_zone, minus the QR/expected_target
        matching guard - parking has no QR to check (per the README hint,
        the parking slot is identified purely by LIDAR proximity/
        alignment), so entry is purely proximity-gated.
        """
        if self.mission_state != Mission.DRIVE_TO_PARKING:
            return
        if not self.in_parking_zone_now():
            return

        self.get_logger().info("Entered parking zone. Stopping and reporting PARKED.")
        self.mission_state = Mission.AT_PARKING_ZONE
        self.drive_enabled = False
        self.stop_rover()
        self._send_parked()

    # =====================================================================
    # Sign board -> intersection routing bias, using multi-sign positional
    # pairing (letter -> its own arrow direction) when available, falling
    # back to bare Left/Right/Straight for simple single-arrow signs.
    # =====================================================================
    def _target_letter(self):
        """Map self.expected_target (a building name or already-bare
        letter) to its sign-board letter. Returns None if there's no
        current target or it doesn't map to a known letter."""
        if self.expected_target is None:
            return None
        return letter_for(normalize_target(self.expected_target))

    def sign_board_callback(self, message):
        self.get_logger().info(f"Heard Sign Board: {message.data}")

        # A human is steering - sign guidance must not fight them.
        if self.manual_mode:
            return

        try:
            payload = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            payload = None

        if isinstance(payload, dict) and "map" in payload:
            # Multi-sign case: object_recog.py publishes a JSON
            # letter->direction mapping plus the board's apparent size/
            # vertical position (e.g. '{"map": {"A": "LEFT", "X": "RIGHT"},
            # "size": 0.04, "cy": 0.25}') when it can pair multiple letters
            # with their own arrow icons in one frame. Look up whichever
            # letter corresponds to our CURRENT target - but don't act until
            # the board is both legible (size gate) AND we're actually close
            # to it (cy gate); a distant-but-large overhead sign is not yet
            # the junction we're at.
            mapping = payload.get("map")
            size = float(payload.get("size", 0.0))
            cy = float(payload.get("cy", 1.0))
            if not isinstance(mapping, dict):
                return
            letter = self._target_letter()
            if letter is None or letter not in mapping:
                self.get_logger().info(
                    f"Sign mapping {mapping} doesn't cover our target letter "
                    f"({letter}) - ignoring this reading.")
                return
            if size < SIGN_TRIGGER_SIZE or cy > SIGN_TRIGGER_CY:
                return
            direction = str(mapping[letter]).upper()
            if not self._confirm_sign_direction(letter, direction):
                return
            self._set_lane_keep_side(direction)
            return

        if isinstance(payload, dict) and "label" in payload:
            # An arrow with NO letter attached to it. object_recog.py no
            # longer publishes these at all, but keep refusing them here as
            # defence in depth: on this arena every sign board carries
            # letters, so an unattributed arrow is a partial read of a
            # multi-letter board and there is no way to know whether it
            # belongs to OUR target letter or to one of the other five.
            #
            # BUG FIX (confirmed in testing): applying these unconditionally
            # is what destroyed correct routing. A correct '{"A": "LEFT"}'
            # reading set the bias, then an unattributed 'RIGHT' from the
            # same board immediately overwrote it and an unattributed
            # 'STRAIGHT' cleared it - logged as
            # '[lane keep hint] LEFT -> RIGHT -> NONE' - and the buggy drove
            # straight past the fork toward the wrong patient building.
            self.get_logger().info(
                f"Ignoring unattributed arrow sign '{payload.get('label')}' - carries no "
                f"letter context, cannot be attributed to our target.")
            return

        if isinstance(payload, dict):
            # Unknown JSON dict shape with no size info to gate on - apply
            # immediately rather than silently dropping it.
            letter = self._target_letter()
            if letter is not None and letter in payload:
                self._set_lane_keep_side(str(payload[letter]).upper())
            return

        # Plain string, no size info available - unchanged fallback.
        self._set_lane_keep_side((message.data or "").upper())

    def _confirm_sign_direction(self, letter, direction):
        """
        Require SIGN_CONFIRM_STREAK consecutive size-qualifying readings
        agreeing on the same (letter, direction) before acting on it.
        Observed directly in testing: the letter<->arrow pairing in
        object_recog.py can flip frame-to-frame (our target letter reading
        LEFT one frame, RIGHT the next) on boards with several icons packed
        close together - acting on a single reading risks committing to a
        noisy one and taking the wrong turn.
        """
        if letter == self._sign_candidate_letter and direction == self._sign_candidate_direction:
            self._sign_candidate_streak += 1
        else:
            self._sign_candidate_letter = letter
            self._sign_candidate_direction = direction
            self._sign_candidate_streak = 1
        return self._sign_candidate_streak >= SIGN_CONFIRM_STREAK

    def _set_lane_keep_side(self, label):
        """
        Update which lane edge to hug based on a confirmed sign reading.
        Persists in self.lane_keep_side until explicitly reset (at the next
        mission-state transition) or overridden by a later sign - no timer,
        no latch, no odometry: edge_vectors_callback reacts to this on every
        frame, so simply re-affirming the same direction is harmless.
        """
        previous = self.lane_keep_side
        if "LEFT" in label:
            self.lane_keep_side = "LEFT"
        elif "RIGHT" in label:
            self.lane_keep_side = "RIGHT"
        elif "STRAIGHT" in label:
            self.lane_keep_side = None
        # else: unrecognized (e.g. a bare letter with no mapping context) - ignore,
        # leave lane_keep_side as whatever it currently is.

        if self.lane_keep_side != previous:
            self.get_logger().info(
                f"[lane keep] side {previous} -> {self.lane_keep_side} (sign said '{label}')")

        # Arm the turn state machine on a fresh commitment. Guarded on
        # _turn_phase being None so that re-affirming the same direction
        # while already crossing the junction doesn't knock us back out of
        # IN_JUNCTION and lose the release tracking.
        if self.lane_keep_side in ("LEFT", "RIGHT"):
            if self._turn_phase is None:
                self._turn_phase = "COMMITTED"
                self._lane_reacquired_streak = 0
                self.get_logger().info(
                    f"[turn] committed to {self.lane_keep_side} at the upcoming junction")
        else:
            # STRAIGHT (or unrecognized): no turn pending, stay centered.
            self._turn_phase = None
            self._lane_reacquired_streak = 0

    # =====================================================================
    # Server communication protocol
    #
    # Per the confirmed Buggy-Server Communication Protocol:
    #   - src=1/dest=2 is Buggy->Server, src=2/dest=1 is Server->Buggy.
    #   - When WE send data (a scanned QR string), we set ack=0 and a fresh
    #     uid. The server replies almost immediately with ack=1, msg="",
    #     same uid - that's purely a receipt.
    #   - Separately (after a brief validation delay), the server PUSHES the
    #     next target as a new message: ack=0, a NEW uid, msg=<next label>
    #     (or msg="INVALID" if our last send was wrong-zone/wrong-QR). We
    #     must promptly reply ack=1 with that same uid.
    #   - The server retries up to 5x if it doesn't get our ack - the only
    #     thing WE must never fail to do is ack promptly. We do not retry
    #     our own outgoing sends.
    # =====================================================================
    def server_communication_callback(self, message):
        if message.dest != 1:
            return  # not addressed to the buggy - ignore

        self.get_logger().info(
            f"Received Server Message: uid={message.uid} ack={message.ack} msg='{message.msg}'")

        if message.ack == 1:
            if message.uid == self.pending_uid:
                self.get_logger().info(f"Server acked our uid={message.uid}")
                self.pending_uid = None
                self.pending_payload = None
            return

        # Content push from the server (next target, or INVALID) - ack it
        # immediately regardless of whether we've seen this uid before.
        self._send_ack(message.uid)

        if message.uid in self.processed_incoming_uids:
            return  # duplicate push (e.g. our ack was lost) - don't reprocess
        self.processed_incoming_uids.add(message.uid)

        self._handle_server_push(message.msg)

    def _send_ack(self, uid):
        ack_msg = ServerCommunication()
        ack_msg.src = 1
        ack_msg.dest = 2
        ack_msg.uid = uid
        ack_msg.ack = 1
        ack_msg.msg = ""
        self.publisher_server.publish(ack_msg)

    def _next_uid(self):
        self.uid_counter = (self.uid_counter + 1) % 256  # uint8 rollover
        return self.uid_counter

    def _publish_server_message(self, payload):
        uid = self._next_uid()
        server_msg = ServerCommunication()
        server_msg.src = 1
        server_msg.dest = 2
        server_msg.uid = uid
        server_msg.ack = 0
        server_msg.msg = payload
        self.publisher_server.publish(server_msg)

        self.pending_uid = uid
        self.pending_payload = payload
        self.pending_msg_sent_at = time.time()
        self._warned_stale_uid = None
        self.get_logger().info(f"Sent to server (uid={uid}): '{payload}'")

    def send_server_update(self, text_msg):
        """Public helper matching original stub's name/signature."""
        self._publish_server_message(text_msg)

    def _send_scanned_qr(self, qr_text):
        """
        Translate the scanned QR's building name to its bare sign letter
        before sending - the Municipality Server protocol communicates
        EXCLUSIVELY in bare letters (confirmed via the official
        run_server.py test tool's mission pairing table, e.g. ("A", "X")),
        never full building names. Sending 'PATIENT_1' instead of 'A' is
        explicitly called out by NXP as a common scoring-losing mistake -
        it won't match any pairing and the server will fall through to
        INVALID every time.
        """
        letter = letter_for(normalize_target(qr_text))
        if letter is None:
            # Shouldn't happen (we only get here after _target_letter()
            # already matched this exact reading) - fail loud rather than
            # silently sending something the server can't parse.
            self.get_logger().error(
                f"Could not resolve '{qr_text}' to a sign letter - sending raw as a last resort.")
            letter = qr_text
        self._publish_server_message(letter)
        self.mission_state = Mission.WAIT_NEXT_TARGET

    def _send_parked(self):
        self._publish_server_message(PARKED_PAYLOAD)
        self.mission_state = Mission.WAIT_PARK_CONFIRM

    def _handle_server_push(self, raw_msg):
        if raw_msg is None:
            raw_msg = ""
        upper = raw_msg.upper().strip()

        # Parking-confirmation pushes are handled entirely separately so
        # the "OK" sentinel below can never be conflated between the two
        # contexts (mission-complete vs. final-park-confirmation).
        if self.mission_state == Mission.WAIT_PARK_CONFIRM:
            self._handle_parking_push(upper)
            return

        if self.mission_state != Mission.WAIT_NEXT_TARGET:
            return

        if "INVALID" in upper:
            self.get_logger().warn(
                f"Server said INVALID for our last send (target was "
                f"'{self.expected_target}') - re-attempting.")
            self.drive_enabled = True
            self.mission_state = Mission.APPROACH_TARGET
            self.lane_keep_side = None
            return

        if upper == SERVER_OK_MSG:
            # Mission complete: per the protocol doc, after the final
            # hospital delivery the server pushes "OK" instead of a new
            # target label. Must NOT be assigned to expected_target and
            # chased as a QR label - that was the original bug here.
            self.get_logger().info("Server signalled mission complete - proceeding to parking area.")
            self.expected_target = None
            self.drive_enabled = True
            self.mission_state = Mission.DRIVE_TO_PARKING
            self.lane_keep_side = None
            return

        # A real next-target label.
        self.expected_target = raw_msg  # exact label, not upper()'d - compare verbatim to QR text
        self.get_logger().info(f"Next target assigned: '{self.expected_target}'")
        self.drive_enabled = True
        self.mission_state = Mission.APPROACH_TARGET
        self.lane_keep_side = None

    def _handle_parking_push(self, upper):
        """
        Handles the server's response to our PARKED send. Deliberately a
        separate method (not another branch inside _handle_server_push) so
        the target-tracking "OK" (mission complete) and this park-
        confirmation "OK" can never share a code path, even though they're
        the same literal string per the protocol doc.
        """
        if "INVALID" in upper:
            # Symmetric to the target-tracking INVALID retry: we reported
            # PARKED but the server determined we weren't actually inside
            # the parking zone - back off and re-approach.
            self.get_logger().warn("Server said INVALID for our PARKED send - re-attempting parking approach.")
            self.drive_enabled = True
            self.mission_state = Mission.DRIVE_TO_PARKING
            self.lane_keep_side = None
            return

        if upper == SERVER_OK_MSG:
            self.get_logger().info("Server confirmed parked - mission complete.")
            self.drive_enabled = False
            self.stop_rover()
            self.mission_state = Mission.DONE
            return

        self.get_logger().warn(
            f"Unexpected server response while awaiting park confirmation: '{upper}' - ignoring.")

    def _publish_disarm(self):
        """
        Cerebri firmware has no subscriber-timeout failsafe - once armed, it
        keeps applying the LAST Joy command it received forever, even after
        this node stops publishing entirely (observed directly: killing this
        node left the buggy still driving at its last commanded speed/turn).
        Button index 6 is JOY_BUTTON_DISARM per cerebri's synapse_topic_list.h
        (0=MANUAL,1=AUTO,2=CMD_VEL,3=CALIBRATION,4=LIGHTS_OFF,5=LIGHTS_ON,
        6=DISARM,7=ARM). Sending this once on shutdown ensures stopping this
        node actually stops the buggy instead of latching its last command.
        """
        msg = Joy()
        msg.buttons = [0, 0, 0, 0, 0, 0, 1, 0]
        msg.axes = [0.0, 0.0, 0.0, 0.0]
        self.publisher_joy.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()

    # FIX 10 - cerebri latches the last Joy command forever once armed, so any
    # exit path that skips the disarm leaves the buggy driving with no publisher.
    # The finally block below covers a clean exit and Ctrl+C; this adds SIGTERM
    # (plain `kill`, IDE stop buttons, shutdown scripts). SIGKILL still cannot be
    # caught by any process - never use `kill -9` on this node.
    def _disarm_and_exit(_signum, _frame):
        raise KeyboardInterrupt
    for _sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(_sig, _disarm_and_exit)
        except (ValueError, OSError):
            pass   # not on the main thread / unsupported platform - harmless

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_disarm()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()