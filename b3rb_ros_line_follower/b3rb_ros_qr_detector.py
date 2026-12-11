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

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np
import time

# pyzbar tends to be more robust than cv2's built-in detector at an angle or
# under motion blur, which matters since the buggy is still moving while
# scanning. Falls back to OpenCV alone if pyzbar isn't installed.
# Install with: pip install pyzbar
try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None

# Same "don't process every frame blindly" principle NXP flagged for sign
# detection applies here too - without this, a QR sitting in frame for even
# a few hundred ms gets published on every single camera frame (observed:
# dozens of identical publishes within milliseconds), which would flood the
# server with duplicate registration attempts once that logic is wired up.
INFERENCE_INTERVAL_SEC = 0.2  # ~5Hz, independent of camera FPS


class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.
    It publishes the detected QR code payload on the `/qr_detection` topic.

    Throttled to INFERENCE_INTERVAL_SEC and debounced so the SAME payload
    is only republished once per REPUBLISH_COOLDOWN_SEC, rather than every
    processed frame - a QR sitting in frame doesn't need to be reported
    over and over while the buggy is still approaching/parked at it.
    """

    REPUBLISH_COOLDOWN_SEC = 3.0  # min gap between republishing the SAME payload

    def __init__(self):
        super().__init__('qr_detector')

        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10)

        self._last_inference_time = 0.0
        self._last_payload = None
        self._last_publish_time = 0.0

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        now = time.time()
        if (now - self._last_inference_time) < INFERENCE_INTERVAL_SEC:
            return
        self._last_inference_time = now

        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return

        qr_data = self.detect_qr_code(image)
        if qr_data is None:
            return

        # Debounce: publish immediately on a NEW payload (different QR than
        # last time), but only republish the SAME payload after cooldown -
        # this way a changing QR (approaching a different building) is
        # never delayed, while a static one doesn't flood.
        changed = (qr_data != self._last_payload)
        cooled_down = (now - self._last_publish_time) >= self.REPUBLISH_COOLDOWN_SEC
        if not (changed or cooled_down):
            return

        msg = String()
        msg.data = qr_data
        self.publisher_qr.publish(msg)
        self.get_logger().info(f"Published QR Data: {qr_data}")
        self._last_payload = qr_data
        self._last_publish_time = now

    def detect_qr_code(self, image):
        """
        Detect and decode QR code in the image.

        OPTIMIZATION HINTS:
        - OpenCV has a built-in QR Code detector: cv2.QRCodeDetector().
        - Alternatively, you can use Pyzbar (a popular and robust library for barcode/QR code reading).
        - Ensure to pre-process the image (e.g., convert to grayscale, thresholding, cropping to region
          of interest where the building/QR board is expected to appear) to improve speed and reliability.
        """
        # --- Method 1: Using OpenCV Built-in QR Detector ---
        try:
            detector = cv2.QRCodeDetector()
            data, bbox, straight_qrcode = detector.detectAndDecode(image)
            if bbox is not None and data != "":
                return data
        except Exception as e:
            self.get_logger().debug(f"OpenCV QR Detection failed: {e}")

        # --- Method 2: Pyzbar fallback (more tolerant of blur/skew) ---
        if pyzbar is not None:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                decoded_objects = pyzbar.decode(gray)
                for obj in decoded_objects:
                    return obj.data.decode('utf-8')
            except Exception as e:
                self.get_logger().debug(f"Pyzbar QR Detection failed: {e}")

        return None


def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
