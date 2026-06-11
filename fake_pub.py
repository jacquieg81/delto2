#!/usr/bin/env python3

import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class FakeGripper(Node):

    def __init__(self):
        super().__init__("fake_gripper")

        self.pub = self.create_publisher(
            String,
            "/gripper_state",
            10
        )

        self.timer = self.create_timer(
            0.1,
            self.publish_state
        )

        self.start_time = time.time()

    def publish_state(self):

        elapsed = time.time() - self.start_time

        #
        # State sequence:
        #
        # 0-5 sec   -> close
        # 5-10 sec  -> rebias
        # 10-15 sec -> wait_force
        # 15-20 sec -> open_hold
        #

        if elapsed < 1:
            auto_phase = "close"
            grip_state = "auto_close"

        elif elapsed < 2:
            auto_phase = "rebias"
            grip_state = "auto_rebias"

        elif elapsed < 15:
            auto_phase = "wait_force"
            grip_state = "auto_wait_force"

        elif elapsed < 16:
            auto_phase = "open_hold"
            grip_state = "auto_release"

        else:
            self.start_time = time.time()
            return

        payload = {
            "grip_state": grip_state,
            "auto_phase": auto_phase,
            "grabbed": False,
            "ft_z": 0.0,
            "ft_rel_z": 0.0,
            "contact_detected": True
        }

        msg = String()
        msg.data = json.dumps(payload)

        self.pub.publish(msg)

        print(payload)


def main():
    rclpy.init()

    node = FakeGripper()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()