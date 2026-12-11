# Copyright 2024-2026 NXP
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
#
# ============================================================================
# DESIGN NOTES
# ============================================================================
# This node runs a trained YOLO (ultralytics) model for sign board detection.
# NXP's labeled dataset defines 9 classes: A, B, C, X, Y, Z, Left, Right,
# Straight. Arena sign boards show MULTIPLE letters at once, each with its
# OWN small arrow icon in the same column (confirmed via arena screenshot -
# e.g. "A B C X Y Z" with a distinct arrow directly above/below each
# letter). So a single "most confident label" is not enough to route
# correctly - we need to know WHICH letter points WHICH way in a given
# frame. This version pairs each detected letter box with whichever
# direction-arrow box is horizontally closest to it, and publishes that
# pairing as a JSON mapping (e.g. '{"A": "LEFT", "X": "RIGHT"}') when both
# letters and directions are present in the same frame. For simple signs
# with only a bare arrow (no letters), it falls back to publishing the
# single label as before, unchanged.
#
# SETUP REQUIRED BEFORE THIS WILL WORK:
#   1. Place your trained model.pt file in this same directory
#      (b3rb_ros_line_follower/b3rb_ros_line_follower/model.pt, alongside
#      this .py file).
#   2. Register it as package data in setup.py so it survives `colcon build`.
#   3. pip install ultralytics
#
# PERFORMANCE NOTE: inference is throttled to inference_interval_sec
# (default 0.2s = 5Hz) regardless of camera FPS, dropping frames rather than
# queuing them.
#
# SAFETY: detection_enabled now defaults to True (confirmed working against
# the real arena) - override with -p detection_enabled:=false if needed.
# ============================================================================

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np
import os
import time
import json
from collections import deque
from ament_index_python.packages import get_package_share_directory

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

LETTER_CLASSES = {"A", "B", "C", "X", "Y", "Z"}
DIRECTION_CLASSES = {"LEFT", "RIGHT", "STRAIGHT"}

# ===========================================================================
# FIX 1 - restrict pairing to the NEAREST board before matching arrows.
# ===========================================================================
# Up to five sign boards are visible in a single frame on this arena. The old
# pairing picked, for each letter, the horizontally nearest arrow ANYWHERE in
# the frame - no grouping by board, no distance limit - so a letter on the near
# board was routinely paired with an arrow belonging to a board far down the
# road. Observed directly: the same approach reporting 'A': 'LEFT' in one frame
# and 'A': 'RIGHT' in the next, plus impossible readings like
# {'X':'LEFT','Z':'LEFT'}. That noise is what made turns fire inconsistently.
#
# Apparent box height is the distance proxy: a board further away produces
# proportionally smaller boxes. Keep only detections at least this fraction of
# the tallest letter's height - i.e. the nearest board and nothing else.
DOMINANT_BOARD_MIN_HEIGHT_RATIO = 0.6

# Each tile carries its letter directly above its own arrow, so a valid pair is
# nearly vertically aligned and close by. Limits are expressed in multiples of
# the letter's own box height, so they scale with distance automatically. A
# letter with no arrow inside this window is DROPPED rather than paired with a
# guess.
MAX_PAIR_DX_RATIO = 1.2
MAX_PAIR_DY_RATIO = 3.0


class ObjectRecognizer(Node):
    """
    ROS 2 Node that runs a trained YOLO model on camera frames to detect
    NXP CUP sign boards. When multiple letters + direction arrows are
    visible in one frame, publishes a JSON letter->direction mapping on
    `/sign_board_detection` (e.g. '{"A": "LEFT", "X": "RIGHT"}'). For a
    simple single-arrow sign with no letters, publishes the bare label
    string as before (e.g. 'LEFT'), after `confirm_frames` consecutive
    consistent readings. Only publishes once `detection_enabled` is on.
    """

    PACKAGE_NAME = 'b3rb_ros_line_follower'  # ADAPT ME if your package name differs
    MODEL_FILENAME = 'model.pt'              # ADAPT ME if you name your model differently

    def __init__(self):
        super().__init__('object_recognizer')

        self.declare_parameter(
            'detection_enabled', True,
            ParameterDescriptor(description=(
                'Master switch. Defaults True now that real detections have '
                'been confirmed correct via the logs / /sign_board_detection - '
                'override with -p detection_enabled:=false to go back to '
                'debug-images-only.')))
        self.declare_parameter('confidence_threshold', 0.6)
        self.declare_parameter('confirm_frames', 3)
        # Gap between successive letter->direction publishes. Kept short
        # because line_follower.py requires SIGN_CONFIRM_STREAK consecutive
        # readings that BOTH contain our specific target letter before it
        # will act, and real frames are often partial (observed back-to-back:
        # {'X','B','C','Y','Z','A'} then {'X','Z','Y'} - the second carries no
        # 'A' at all and cannot advance an 'A' streak). Since the runner only
        # accepts readings taken close to the board (its cy gate), the window
        # in which a streak can complete is short, so publish often enough
        # that partial frames don't burn it. Inference itself is throttled
        # separately by inference_interval_sec.
        # FIX 1c - lowered 0.3 -> 0.2 (matching the inference interval). The
        # runner needs SIGN_CONFIRM_STREAK qualifying readings that BOTH contain
        # the target letter, inside its close-range cy window. At 0.3 s some
        # approaches simply did not produce enough readings before the board was
        # passed, so a correctly-read turn was never committed.
        self.declare_parameter('publish_cooldown_sec', 0.2)
        self.declare_parameter('inference_interval_sec', 0.2)
        self.declare_parameter('model_path', '')

        self.subscription_camera = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed',
            self.camera_image_callback, 10)

        self.publisher_sign = self.create_publisher(String, '/sign_board_detection', 10)

        self.publisher_debug_annotated = self.create_publisher(
            CompressedImage, '/debug_images/sign_detections', 10)

        self.model = None
        self._load_model()

        self._recent_labels = deque(maxlen=10)
        self._last_publish_time = 0.0
        self._last_inference_time = 0.0
        # Separate clock for the arrow-only diagnostic log, kept apart from
        # _last_publish_time on purpose so logging can never delay a real
        # letter->direction publish (see _maybe_log_unattributed_arrow).
        self._last_unattributed_log_time = 0.0

        self.get_logger().info(
            "Object Recognizer Node started. detection_enabled=True by default - "
            "publishing to /sign_board_detection. Pass -p detection_enabled:=false "
            "to fall back to debug-images-only.")

    def _find_model_path(self):
        override = self.get_parameter('model_path').get_parameter_value().string_value
        if override:
            return override if os.path.exists(override) else None

        dir_path = os.path.dirname(os.path.abspath(__file__))
        local_candidate = os.path.join(dir_path, self.MODEL_FILENAME)
        if os.path.exists(local_candidate):
            return local_candidate

        try:
            share_dir = get_package_share_directory(self.PACKAGE_NAME)
            share_candidate = os.path.join(share_dir, self.MODEL_FILENAME)
            if os.path.exists(share_candidate):
                return share_candidate
        except Exception:
            pass

        return None

    def _load_model(self):
        if YOLO is None:
            self.get_logger().error(
                "ultralytics is not installed - sign detection will be inert. "
                "Install with: pip install ultralytics")
            return

        model_path = self._find_model_path()
        if model_path is None:
            self.get_logger().error(
                f"Could not find {self.MODEL_FILENAME} - checked model_path param, "
                f"alongside this file, and the installed package share directory. "
                f"Sign detection will be inert until this is resolved.")
            return

        try:
            self.model = YOLO(model_path)
            self.get_logger().info(f"Loaded YOLO model from {model_path}. "
                                   f"Classes: {self.model.names}")
        except Exception as e:
            self.get_logger().error(f"Failed to load YOLO model from {model_path}: {e}")
            self.model = None

    def camera_image_callback(self, message):
        if self.model is None:
            return

        now = time.time()
        interval = self.get_parameter('inference_interval_sec').get_parameter_value().double_value
        if (now - self._last_inference_time) < interval:
            return
        self._last_inference_time = now

        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return

        label, confidence, annotated, letter_map, map_size, map_cy, label_size, label_cy = self._run_inference(image)
        if annotated is not None:
            self._publish_debug_image(annotated)

        enabled = self.get_parameter('detection_enabled').get_parameter_value().bool_value
        if not enabled:
            return  # still log/publish debug frames above, but don't act on detections yet

        if letter_map:
            # Multi-sign case: publish the structured mapping directly
            # (cooldown-limited, no multi-frame confirm here - line_follower.py
            # applies its own SIGN_CONFIRM_STREAK across readings before it
            # will commit to a turn, so debouncing on this side too would only
            # add latency to a window that is already short).
            # `size` (tallest paired box, as a fraction of image height) lets
            # line_follower.py gate on proximity - without it, a board seen
            # from far down the road gets acted on immediately, swerving
            # well before the actual junction. `cy` (vertical box center, as
            # a fraction of image height) is the more precise timing signal:
            # these are overhead gantry signs - wide, so legible/large from
            # a distance while still on a straight stretch - and only rise
            # toward the top of frame as the buggy actually approaches and
            # passes underneath. size alone was confirmed in testing to
            # trigger a turn while still on straight road, well before any
            # actual branch existed; cy tells line_follower.py how close we
            # really are to being AT the junction.
            cooldown = self.get_parameter('publish_cooldown_sec').get_parameter_value().double_value
            if now - self._last_publish_time >= cooldown:
                msg = String()
                msg.data = json.dumps({"map": letter_map, "size": round(map_size, 4), "cy": round(map_cy, 4)})
                self.publisher_sign.publish(msg)
                self.get_logger().info(
                    f"Detected sign mapping: {letter_map} (size={map_size:.3f} cy={map_cy:.2f})")
                self._last_publish_time = now
        else:
            # An arrow was detected but NO letter was paired with it this
            # frame. On this arena that is NOT a "simple single-arrow sign"
            # - every board carries letters (A B C X Y Z), each with its own
            # arrow - so this is a PARTIAL read of a multi-letter board where
            # the letter boxes were missed (too far away, motion blur, or
            # off-angle). An unattributed arrow carries no information about
            # WHICH letter it belongs to, so it must never reach
            # line_follower.py as a steering command.
            #
            # BUG FIX (confirmed in testing): this path used to publish the
            # bare label, and line_follower.py's "label" branch applied it
            # unconditionally with no letter filter. A correct reading of
            # '{"A": "LEFT", ...}' was repeatedly destroyed moments later by
            # an unattributed 'RIGHT'/'STRAIGHT' from this path, logged in
            # line_follower as '[lane keep hint] LEFT -> RIGHT -> NONE' -
            # the buggy then drove straight past the fork it should have
            # turned at. Publishing here also bumped _last_publish_time,
            # starving the genuine multi-letter publishes above of their
            # cooldown window. Log it for visibility, publish nothing.
            if label is not None and label.upper() in DIRECTION_CLASSES:
                self._recent_labels.append((label.upper(), label_size, label_cy))
            else:
                self._recent_labels.append((None, 0.0, 1.0))
            self._maybe_log_unattributed_arrow()

    def _run_inference(self, image):
        """Run YOLO inference, return (best_label_or_None, confidence,
        annotated_frame, letter_map, map_size, map_cy, label_size, label_cy).
        size = relevant box's height as a fraction of image height (used to
        gate on proximity/legibility). cy = relevant box's vertical center as
        a fraction of image height, 0=top/1=bottom (used to gate on whether
        we're actually close to passing under an overhead sign, not just
        whether it's legible from a distance) - defaults to 1.0 (bottom, i.e.
        "not overhead") when nothing was detected, so absence of a reading
        never accidentally looks like "we're right under it"."""
        conf_threshold = self.get_parameter(
            'confidence_threshold').get_parameter_value().double_value
        try:
            results = self.model.predict(image, conf=conf_threshold, verbose=False)
        except Exception as e:
            self.get_logger().debug(f"Inference failed: {e}")
            return None, 0.0, None, {}, 0.0, 1.0, 0.0, 1.0

        if not results:
            return None, 0.0, None, {}, 0.0, 1.0, 0.0, 1.0

        result = results[0]
        annotated = result.plot()

        if result.boxes is None or len(result.boxes) == 0:
            return None, 0.0, annotated, {}, 0.0, 1.0, 0.0, 1.0

        image_height = image.shape[0]
        letter_map, map_size, map_cy = self._pair_letters_with_directions(result, image_height)

        confidences = result.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confidences))
        best_conf = float(confidences[best_idx])
        class_id = int(result.boxes.cls.cpu().numpy()[best_idx])
        label = self.model.names.get(class_id, None) if isinstance(self.model.names, dict) \
            else self.model.names[class_id]
        best_box = result.boxes.xyxy.cpu().numpy()[best_idx]
        label_size = ((best_box[3] - best_box[1]) / image_height) if image_height else 0.0
        label_cy = (((best_box[1] + best_box[3]) / 2.0) / image_height) if image_height else 1.0

        return label, best_conf, annotated, letter_map, map_size, map_cy, label_size, label_cy

    def _pair_letters_with_directions(self, result, image_height):
        """
        Pair each detected letter box with whichever direction-arrow box is
        horizontally closest to it (arena signs show each letter directly
        above/below its own arrow icon in the same column - confirmed via
        arena screenshot). Returns ({}, 0.0, 1.0) if letters or directions
        aren't BOTH present in this frame (i.e. nothing to pair, or it's a
        simple single-arrow sign - falls back to the bare-label path
        instead).
        """
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        names = self.model.names

        letters = []
        directions = []
        for box, cls_id in zip(boxes_xyxy, classes):
            label = names.get(int(cls_id), None) if isinstance(names, dict) else names[int(cls_id)]
            if label is None:
                continue
            label_up = label.upper()
            center_x = (box[0] + box[2]) / 2.0
            center_y = (box[1] + box[3]) / 2.0
            height = box[3] - box[1]
            if label_up in LETTER_CLASSES:
                letters.append((center_x, label_up, height, center_y))
            elif label_up in DIRECTION_CLASSES:
                directions.append((center_x, label_up, height, center_y))

        if not letters or not directions:
            return {}, 0.0, 1.0

        # FIX 1a - keep only the NEAREST board. Apparent height is the distance
        # proxy, so anything much shorter than the tallest letter belongs to a
        # board further away and must not contribute an arrow to this reading.
        tallest_letter = max(letter[2] for letter in letters)
        height_floor = DOMINANT_BOARD_MIN_HEIGHT_RATIO * tallest_letter
        letters = [letter for letter in letters if letter[2] >= height_floor]
        directions = [d for d in directions if d[2] >= height_floor]
        if not letters or not directions:
            return {}, 0.0, 1.0

        mapping = {}
        max_height = 0.0
        y_centers = []
        for letter_x, letter, letter_h, letter_cy in letters:
            # FIX 1b - the arrow must lie in THIS letter's own tile: nearly
            # directly above/below it and close by, measured relative to the
            # letter's own height so the test is distance-invariant. No
            # qualifying arrow means we drop the letter instead of guessing.
            candidates = [
                d for d in directions
                if abs(d[0] - letter_x) <= MAX_PAIR_DX_RATIO * letter_h
                and abs(d[3] - letter_cy) <= MAX_PAIR_DY_RATIO * letter_h
            ]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda d: abs(d[0] - letter_x))
            mapping[letter] = nearest[1]
            max_height = max(max_height, letter_h, nearest[2])
            y_centers.extend((letter_cy, nearest[3]))

        if not mapping:
            return {}, 0.0, 1.0
        size = (max_height / image_height) if image_height else 0.0
        cy = (sum(y_centers) / len(y_centers) / image_height) if y_centers and image_height else 1.0
        return mapping, size, cy

    def _maybe_log_unattributed_arrow(self):
        """
        Log (never publish) a stable run of arrow-only detections - see the
        BUG FIX note in camera_image_callback for why these must not reach
        line_follower.py as steering commands. Deliberately does NOT touch
        _last_publish_time, so this diagnostic path can never starve the
        genuine letter->direction publishes of their cooldown window.
        """
        confirm_n = self.get_parameter('confirm_frames').get_parameter_value().integer_value
        if len(self._recent_labels) < confirm_n:
            return

        last_n = list(self._recent_labels)[-confirm_n:]
        first_label = last_n[0][0]
        if first_label is None or not all(entry[0] == first_label for entry in last_n):
            return

        now = time.time()
        cooldown = self.get_parameter('publish_cooldown_sec').get_parameter_value().double_value
        if now - self._last_unattributed_log_time < cooldown:
            return

        size = max(entry[1] for entry in last_n)
        cy = min(entry[2] for entry in last_n)  # highest-in-frame (closest) reading in the window
        self.get_logger().info(
            f"Ignoring unattributed arrow '{first_label}' (no letter paired with it; "
            f"confirmed over {confirm_n} frames, size={size:.3f}, cy={cy:.2f}) - "
            f"not a routing decision, see camera_image_callback's BUG FIX note.")
        self._last_unattributed_log_time = now
        self._recent_labels.clear()

    def _publish_debug_image(self, annotated_bgr_image):
        msg = CompressedImage()
        _, encoded = cv2.imencode('.jpg', annotated_bgr_image)
        msg.format = "jpeg"
        msg.data = encoded.tobytes()
        self.publisher_debug_annotated.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
