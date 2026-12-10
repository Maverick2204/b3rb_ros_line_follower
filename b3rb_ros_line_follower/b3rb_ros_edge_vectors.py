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
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import numpy as np
import cv2
import math
import time
from synapse_msgs.msg import EdgeVectors

QOS_PROFILE_DEFAULT = 10
PI = math.pi

RED_COLOR = (0, 0, 255)
BLUE_COLOR = (255, 0, 0)
GREEN_COLOR = (0, 255, 0)

# HINT: You can adjust what percentage of the image from the bottom is analyzed.
# Lower portions are closer to the buggy, while upper portions see further ahead.
VECTOR_IMAGE_HEIGHT_PERCENTAGE = 0.225
VECTOR_MAGNITUDE_MINIMUM = 2.25

# ===========================================================================
# FIX 2 - reject obstacle silhouettes that are not lane lines.
# ===========================================================================
# The threshold keeps everything darker than 25, which is the black lane lines
# AND the dark base of any object standing on the road - cones, postboxes, tree
# trunks, parked cars. Those were being turned into "lane edge" vectors and fed
# to the controller, which then steered off them (observed: chosen_x = 4 px,
# a cone silhouette at the frame border, treated as the left lane boundary).
#
# Measured discriminator on real frames: FILL RATIO = contour area / bounding
# box area. A lane line is a thin curve that barely fills its box (measured
# 0.04); a cone is a solid blob that fills much of it (measured 0.39). That is
# a ~10x separation, so a threshold in between is safe. Elongation does NOT
# separate them (3.0 vs 2.9), which is why fill is used instead.
#
# The ROI is deliberately left at the bottom 22.5%: that low, near crop is what
# makes an open junction read as "no edges at all", which is the signal the
# controller's turn state machine depends on. Raising it would see across the
# junction and break turning.
# ADAPT ME: raise toward 0.35 if genuine lane lines are being discarded; lower
# toward 0.15 if obstacles still leak through as edges.
CONTOUR_MAX_FILL_RATIO = 0.25
CONTOUR_MIN_AREA_PX = 6

# If a side has no candidate vector at all for this many consecutive
# frames, forget its previous position rather than keep "snapping back" to
# a stale location once a line reappears (e.g. after a real turn).
MAX_CONTINUITY_GAP_FRAMES = 5

class EdgeVectorsPublisher(Node):
    """
    ROS 2 Node that processes raw camera images to detect the lane edges (left/right bounds).
    It publishes the detected boundaries as synapse_msgs/EdgeVectors.
    """
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            QOS_PROFILE_DEFAULT)

        # Which side (if any) line_follower is deliberately hugging right
        # now ("LEFT"/"RIGHT"/"NONE") - see lane_keep_hint_callback for why
        # this needs to suppress temporal continuity on that side.
        self.subscription_lane_keep_hint = self.create_subscription(
            String,
            '/lane_keep_hint',
            self.lane_keep_hint_callback,
            QOS_PROFILE_DEFAULT)
        self.lane_keep_hint = "NONE"
        self._last_bypass_log = 0.0

        # Publisher for edge vectors.
        self.publisher_edge_vectors = self.create_publisher(
            EdgeVectors,
            '/edge_vectors',
            QOS_PROFILE_DEFAULT)

        # Publisher for thresh image (for debugging thresholding/segmentation).
        self.publisher_thresh_image = self.create_publisher(
            CompressedImage,
            "/debug_images/thresh_image",
            QOS_PROFILE_DEFAULT)

        # Publisher for vector image (for debugging vector drawing).
        self.publisher_vector_image = self.create_publisher(
            CompressedImage,
            "/debug_images/vector_image",
            QOS_PROFILE_DEFAULT)

        self.image_height = 0
        self.image_width = 0
        self.lower_image_height = 0
        self.upper_image_height = 0

        # Temporal continuity state: remembers where the chosen left/right
        # vector's midpoint x-coordinate was last frame. At forks/
        # intersections, multiple valid black-line contours can appear on
        # the same side in a single frame (the continuing lane edge AND a
        # branch road's edge) - picking purely by distance-to-buggy can
        # cause it to snap onto the wrong one frame-to-frame, which reads as
        # a sudden swerve. Preferring continuity with the previous frame's
        # position keeps it locked onto the same physical line through an
        # intersection instead. Reset to None if that side loses tracking
        # for too long (see MAX_CONTINUITY_GAP_FRAMES) so it doesn't lock
        # onto a stale position forever.
        self.prev_left_x = None
        self.prev_right_x = None
        self.left_miss_streak = 0
        self.right_miss_streak = 0

        # Confirms (via log, at startup) that a freshly-restarted process is
        # running code that actually knows about /lane_keep_hint - useful
        # since a symlink-installed .py edit only takes effect once the
        # node process running it is restarted, and this node is normally
        # started in its own terminal separately from line_follower's.
        self.get_logger().info(
            "EdgeVectorsPublisher initialized (lane_keep_hint continuity-bypass active).")

    def lane_keep_hint_callback(self, message):
        if message.data != self.lane_keep_hint:
            self.get_logger().info(
                f"[lane keep hint] {self.lane_keep_hint} -> {message.data}")
        self.lane_keep_hint = message.data

    def publish_debug_image(self, publisher, image):
        """Helper function to publish OpenCV debug images to ROS topics."""
        message = CompressedImage()
        _, encoded_data = cv2.imencode('.jpg', image)
        message.format = "jpeg"
        message.data = encoded_data.tobytes()
        publisher.publish(message)

    def get_vector_angle_in_radians(self, vector):
        """Calculates the slope angle of a vector in radians."""
        if ((vector[0][0] - vector[1][0]) == 0):  # Prevent division by zero
            theta = PI / 2
        else:
            slope = (vector[1][1] - vector[0][1]) / (vector[0][0] - vector[1][0])
            theta = math.atan(slope)
        return theta

    def compute_vectors_from_image(self, image, thresh):
        """
        Analyzes the binary threshold image and extracts left and right lane edge vectors.
        This uses basic contour finding and coordinates calculations.
        
        You can optimize this algorithm or implement alternative methods here.
        """
        # Find contours around black edge stripes detected in the binary threshold image.
        contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

        vectors = []
        for i in range(len(contours)):
            coordinates = contours[i][:, 0, :]

            # FIX 2 - is this a lane LINE, or a solid object standing on the
            # road? A thin line barely fills its bounding box; a cone or
            # postbox silhouette fills much of it. See CONTOUR_MAX_FILL_RATIO.
            _bx, _by, _bw, _bh = cv2.boundingRect(contours[i])
            _box_area = float(_bw * _bh)
            _area = float(cv2.contourArea(contours[i]))
            if _box_area > 0 and _area >= CONTOUR_MIN_AREA_PX:
                if (_area / _box_area) > CONTOUR_MAX_FILL_RATIO:
                    continue   # blob-like -> an obstacle, not a lane boundary

            # Get coordinates representing the boundaries of the contour
            min_y_value = np.min(coordinates[:, 1])
            max_y_value = np.max(coordinates[:, 1])

            min_y_coords = np.array(coordinates[coordinates[:, 1] == min_y_value])
            max_y_coords = np.array(coordinates[coordinates[:, 1] == max_y_value])

            min_y_coord = min_y_coords[0]
            max_y_coord = max_y_coords[0]

            # Calculate contour vector magnitude
            magnitude = np.linalg.norm(min_y_coord - max_y_coord)
            if (magnitude > VECTOR_MAGNITUDE_MINIMUM):
                # Calculate distance from the camera center at the bottom of the crop
                rover_point = [self.image_width / 2, self.lower_image_height]
                middle_point = (min_y_coord + max_y_coord) / 2
                distance = np.linalg.norm(middle_point - rover_point)

                # Correct point coordinates based on vector slope angle
                angle = self.get_vector_angle_in_radians([min_y_coord, max_y_coord])
                if angle > 0:
                    min_y_coord[0] = np.max(min_y_coords[:, 0])
                else:
                    max_y_coord[0] = np.max(max_y_coords[:, 0])

                # Store vectors with distance metadata for sorting
                vectors.append([list(min_y_coord), list(max_y_coord), distance])

            # Draw all detected raw vectors in blue on the debug image
            cv2.line(image, tuple(min_y_coord), tuple(max_y_coord), BLUE_COLOR, 2)

        return vectors, image

    def process_image_for_edge_vectors(self, image):
        """
        Applies basic preprocessing (Grayscale + Thresholding) and extracts lane vectors.
        
        OPTIMIZATION HINTS:
        - White road with 2 black boundaries: Gray-level thresholding is highly sensitive to lighting.
          You can try converting the image to HSV or LAB color space to isolate the black lane boundaries
          more reliably under different lighting conditions.
        - Inverse Perspective Mapping (IPM) / Perspective Warp: Transforming the image into a 
          "birds-eye view" before processing makes steering math linear and much easier to calculate.
        - Regions of Interest (ROI): Make sure to filter out the sky, horizon, or the buggy's own chassis
          to avoid spurious noise.
        - Sliding Windows / Polynomial Fitting: Instead of simple lines, you could fit a quadratic curve
          (y = Ax^2 + Bx + C) to handle bends, curves, and intersections more smoothly.
        """
        self.image_height, self.image_width, _ = image.shape
        self.lower_image_height = int(self.image_height * VECTOR_IMAGE_HEIGHT_PERCENTAGE)
        self.upper_image_height = int(self.image_height - self.lower_image_height)

        # 1. Convert to Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 2. Binary Thresholding (aiming to isolate the black stripes of the track)
        # Note: In the simulation, black stripes will result in low intensity values (close to 0).
        threshold_black = 25
        thresh = cv2.threshold(gray, threshold_black, 255, cv2.THRESH_BINARY_INV)[1]

        # 3. Crop the image to focus on the lower section close to the buggy
        thresh_cropped = thresh[self.image_height - self.lower_image_height:]
        image_cropped = image[self.image_height - self.lower_image_height:].copy()

        # 4. Compute vectors from the binary image contours
        vectors, debug_img = self.compute_vectors_from_image(image_cropped, thresh_cropped)

        # 5. Sort vectors based on distance from buggy (we prioritize vectors closer to us)
        vectors = sorted(vectors, key=lambda x: x[2])

        # 6. Split vectors based on left/right halves of the image
        half_width = self.image_width / 2
        vectors_left = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) < half_width]
        vectors_right = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) >= half_width]

        final_vectors = []
        # Select the vector from each side using temporal continuity: if we
        # have a recent previous position for this side, prefer whichever
        # candidate's midpoint x is closest to it (staying locked onto the
        # SAME physical line through an intersection, where multiple valid
        # contours can appear on one side at once). Fall back to the
        # original nearest-to-buggy heuristic when there's no usable
        # history yet (startup, or after losing tracking on that side for
        # more than MAX_CONTINUITY_GAP_FRAMES).
        #
        # EXCEPTION: while line_follower is deliberately hugging this side
        # (self.lane_keep_hint, pushed via /lane_keep_hint - see
        # lane_keep_hint_callback), continuity is exactly the wrong
        # behavior - at a fork, the pre-turn line and the new branch's line
        # are both valid candidates on the same side, and "closest to last
        # frame" keeps re-picking the pre-turn line since it deviates less
        # frame-to-frame than the diverging branch does. That reads as the
        # bias in line_follower's edge_vectors_callback having no effect -
        # it's being fed the same straight-ahead edge every frame no matter
        # what it asks for. Bypassing continuity on the hugged side forces
        # fresh nearest-to-buggy re-evaluation every frame for as long as
        # the turn is active, so it can actually pick up the branch line
        # instead of staying locked onto the old one.
        prev_x_by_side = [self.prev_left_x, self.prev_right_x]
        chosen_x_by_side = [None, None]
        side_names = ["LEFT", "RIGHT"]
        for side_idx, side_vectors in enumerate([vectors_left, vectors_right]):
            if len(side_vectors) == 0:
                continue

            prev_x = prev_x_by_side[side_idx]
            if self.lane_keep_hint == side_names[side_idx]:
                prev_x = None
            if prev_x is not None:
                def continuity_key(v):
                    midpoint_x = (v[0][0] + v[1][0]) / 2.0
                    return abs(midpoint_x - prev_x)
                best_vector = min(side_vectors, key=continuity_key)
            else:
                # No recent history for this side - fall back to nearest-
                # to-buggy (side_vectors is already sorted by distance).
                best_vector = min(side_vectors, key=lambda v: v[2])

            chosen_x_by_side[side_idx] = (best_vector[0][0] + best_vector[1][0]) / 2.0

            # Draw the selected key lane vector in green on the debug image
            cv2.line(debug_img, tuple(best_vector[0]), tuple(best_vector[1]), GREEN_COLOR, 2)

            # Transform coordinates back to the original uncropped image space
            best_vector[0][1] += self.upper_image_height
            best_vector[1][1] += self.upper_image_height
            final_vectors.append(best_vector[:2])

        if self.lane_keep_hint != "NONE" and (time.time() - self._last_bypass_log) >= 0.5:
            self._last_bypass_log = time.time()
            self.get_logger().info(
                f"[lane keep bypass] hint={self.lane_keep_hint} "
                f"candidates_left={len(vectors_left)} candidates_right={len(vectors_right)} "
                f"chosen_x={chosen_x_by_side}")

        # Update continuity state: remember this frame's chosen x per side,
        # or count a miss and forget stale history after too many misses.
        for side_idx, (prev_x, chosen_x) in enumerate(zip(prev_x_by_side, chosen_x_by_side)):
            if chosen_x is not None:
                if side_idx == 0:
                    self.prev_left_x = chosen_x
                    self.left_miss_streak = 0
                else:
                    self.prev_right_x = chosen_x
                    self.right_miss_streak = 0
            else:
                if side_idx == 0:
                    self.left_miss_streak += 1
                    if self.left_miss_streak > MAX_CONTINUITY_GAP_FRAMES:
                        self.prev_left_x = None
                else:
                    self.right_miss_streak += 1
                    if self.right_miss_streak > MAX_CONTINUITY_GAP_FRAMES:
                        self.prev_right_x = None

        # Publish visual debugging images (viewable in tools like Foxglove)
        self.publish_debug_image(self.publisher_thresh_image, thresh_cropped)
        self.publish_debug_image(self.publisher_vector_image, debug_img)

        return final_vectors

    def camera_image_callback(self, message):
        """Processes incoming camera frames and publishes detected EdgeVectors."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        vectors = self.process_image_for_edge_vectors(image)

        # Construct and publish the ROS 2 EdgeVectors message
        vectors_message = EdgeVectors()
        vectors_message.image_height = image.shape[0]
        vectors_message.image_width = image.shape[1]
        vectors_message.vector_count = 0

        # Vector 1 (usually representing Left boundary)
        if len(vectors) > 0:
            vectors_message.vector_1[0].x = float(vectors[0][0][0])
            vectors_message.vector_1[0].y = float(vectors[0][0][1])
            vectors_message.vector_1[1].x = float(vectors[0][1][0])
            vectors_message.vector_1[1].y = float(vectors[0][1][1])
            vectors_message.vector_count += 1

        # Vector 2 (usually representing Right boundary)
        if len(vectors) > 1:
            vectors_message.vector_2[0].x = float(vectors[1][0][0])
            vectors_message.vector_2[0].y = float(vectors[1][0][1])
            vectors_message.vector_2[1].x = float(vectors[1][1][0])
            vectors_message.vector_2[1].y = float(vectors[1][1][1])
            vectors_message.vector_count += 1

        self.publisher_edge_vectors.publish(vectors_message)

def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()