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
# KEYBOARD TELEOP for the manual-override mode in b3rb_ros_line_follower.py.
# ============================================================================
# Publishes plain-text commands on /manual_cmd; line_follower remains the node
# that actually drives, so /cerebri/in/joy keeps exactly ONE publisher. That
# matters: two nodes publishing Joy concurrently was already observed to produce
# conflicting drive commands that cancelled each other out, and cerebri simply
# latches whatever arrived last.
#
# Because line_follower applies a deadman (MANUAL_CMD_TIMEOUT_SEC), this node
# republishes the current command every tick rather than only on key press - if
# this node dies or its terminal is closed, the buggy stops by itself instead of
# running on with the last command.
#
# Keys:
#   w / s   forward / backward   (s past zero gives REVERSE - use it to back
#                                 off something the buggy has run into)
#   a / d   steer left / right
#   space   zero speed and steering (stay in manual)
#   r       resume AUTONOMOUS driving
#   m       force MANUAL mode (take over at any time)
#   q       quit this teleop (buggy stops via the deadman)
# ============================================================================

import sys
import termios
import tty
import select

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# Deliberately gentle: manual mode exists for recovery and for creeping through
# an intersection, not for fast driving.
SPEED_STEP = 0.05
SPEED_LIMIT = 0.35
TURN_STEP = 0.15
TURN_LIMIT = 1.0

# Must stay comfortably shorter than line_follower's MANUAL_CMD_TIMEOUT_SEC so
# the deadman only trips when this node has genuinely stopped.
PUBLISH_PERIOD_SEC = 0.1

HELP = """
Manual drive - keys:
  w / s   forward / backward (s past zero = REVERSE, to back off an obstacle)
  a / d   steer left / right
  space   stop (stay in manual)
  r       resume AUTONOMOUS
  m       force MANUAL
  q       quit
"""


class ManualDrive(Node):
    """Reads the keyboard and publishes /manual_cmd for line_follower to act on."""

    def __init__(self):
        super().__init__('manual_drive')
        self.publisher_cmd = self.create_publisher(String, '/manual_cmd', 10)
        # Mirrors line_follower's own view of the mode, including the cases
        # where IT handed control over automatically (a collision, or an
        # intersection it could not resolve).
        self.subscription_mode = self.create_subscription(
            String, '/manual_mode', self.mode_callback, 10)

        self.speed = 0.0
        self.turn = 0.0
        self._last_mode = None

        self._old_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

        self.timer = self.create_timer(PUBLISH_PERIOD_SEC, self.tick)
        self.get_logger().info(HELP)

    def mode_callback(self, message):
        if message.data != self._last_mode:
            self.get_logger().info(f"[mode] {message.data}")
            self._last_mode = message.data

    def _read_keys(self):
        """Drain whatever is waiting on stdin without ever blocking."""
        keys = []
        while select.select([sys.stdin], [], [], 0)[0]:
            keys.append(sys.stdin.read(1))
        return keys

    def _send(self, payload):
        message = String()
        message.data = payload
        self.publisher_cmd.publish(message)

    def tick(self):
        for key in self._read_keys():
            if key == 'w':
                self.speed = min(SPEED_LIMIT, self.speed + SPEED_STEP)
            elif key == 's':
                self.speed = max(-SPEED_LIMIT, self.speed - SPEED_STEP)
            elif key == 'a':
                self.turn = min(TURN_LIMIT, self.turn + TURN_STEP)
            elif key == 'd':
                self.turn = max(-TURN_LIMIT, self.turn - TURN_STEP)
            elif key == ' ':
                self.speed = 0.0
                self.turn = 0.0
            elif key == 'r':
                self.speed = 0.0
                self.turn = 0.0
                self._send("AUTO")
                self.get_logger().info("Requested AUTONOMOUS resume.")
            elif key == 'm':
                self._send("MANUAL")
                self.get_logger().info("Requested MANUAL takeover.")
            elif key == 'q':
                raise KeyboardInterrupt

        # Republish every tick so the deadman stays satisfied while this node is
        # alive, and trips promptly once it is not.
        self._send(f"DRIVE {self.speed:.3f} {self.turn:.3f}")

    def restore_terminal(self):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_term)


def main(args=None):
    rclpy.init(args=args)
    node = ManualDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.restore_terminal()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
