"""Stub the ROS 2 modules so the pure-Python logic can be tested without a ROS install."""
import sys
import types
from unittest.mock import MagicMock


class _Node:  # LineFollower subclasses Node at import time, so it must be a real class
    pass


for name in ['rclpy', 'rclpy.node', 'sensor_msgs', 'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg',
             'synapse_msgs', 'synapse_msgs.msg']:
    sys.modules.setdefault(name, MagicMock())
sys.modules['rclpy.node'] = types.SimpleNamespace(Node=_Node)
