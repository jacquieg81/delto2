#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Delto 3F Driver + Soft Grasp Torque Controller

New capability:
    Soft grasp mode (position → torque regulation loop)
    Auto-open on displacement detection

Keyboard:
    c : close
    o : open
    g : start soft grasp
    s : stop soft grasp
    quit/exit : quit
"""

import math
import time
import threading
import sys
import os
from typing import Tuple, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import JointState

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


OPEN_DEG  = [0,0,0,0]*3
CLOSE_DEG = [0,0,70,100,  -60,0,70,100,   60,0,70,100]

IDX_F1M4 = 3
IDX_F2M4 = 7
IDX_F3M4 = 11


class DeltoSoftGrasp(Node):

    def __init__(self):
        super().__init__('delto_soft_grasp')

        # ===== Parameters =====
        self.declare_parameter('ip',"169.254.186.72")
        self.declare_parameter('port',10000)
        self.declare_parameter('slaveID',1)
        self.declare_parameter('dummy',False)

        # torque proxy
        self.declare_parameter('kt_nm_per_a',0.98)

        # grasp controller
        self.declare_parameter('grasp_tau_des',0.05)   # desired torque Nm
        self.declare_parameter('grasp_kp',0.9)         # torque → position gain
        self.declare_parameter('grasp_rate_hz',80.0)

        # displacement detection
        self.declare_parameter('displacement_threshold_deg',1)  # degrees
        self.declare_parameter('displacement_window_samples',10)  # samples to average

        # ===== State =====
        self.delto_client = delto_TCP.Communication()
        self.is_dummy = bool(self.get_parameter('dummy').value)
        self.is_connected = False

        self.current_joint_state = [0.0]*12
        self.last_currents_a = [0.0]*12

        self._tau_lock = threading.Lock()
        self._latest_tau_hat = (0.0,0.0,0.0)

        self._grasp_active = False
        self._shutdown_requested = False

        # displacement tracking
        self._grasp_start_pos = [0.0]*12
        self._pos_history = [[] for _ in range(3)]  # history for F1M4, F2M4, F3M4

        qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE,
                         history=QoSHistoryPolicy.KEEP_LAST, depth=1)

        self.joint_pub = self.create_publisher(JointState,'gripper/joint_states',qos)
        self.torque_pub = self.create_publisher(Float32MultiArray,'gripper/torque_hat_m4',qos)

        self.create_timer(0.01,self.read_joint_callback)
        self.create_timer(0.01,self.read_currents_callback)

        # threads
        threading.Thread(target=self._keyboard_loop,daemon=True).start()
        threading.Thread(target=self._grasp_loop,daemon=True).start()

    def open_gripper_slow(self, duration_sec=2.0, waypoints=None):
        
        self.set_position_deg([OPEN_DEG[i] * 0.5 if OPEN_DEG[i] != 0 else 0 
                            for i in range(12)])
        time.sleep(1.0)
        # Then fully open
        self.set_position_deg(OPEN_DEG)
        # =========================
    # Hardware IO
    # =========================
    def connect(self):
        if self.is_dummy:
            self.is_connected=True
            return True
        ok=self.delto_client.connect(self.get_parameter('ip').value,
                                     self.get_parameter('port').value,
                                     self.get_parameter('slaveID').value)
        self.is_connected=bool(ok)
        return ok

    def get_position_deg(self):
        if self.is_dummy:
            return [math.degrees(x) for x in self.current_joint_state]
        return self.delto_client.get_position()

    def set_position_deg(self,deg):
        if self.is_dummy:
            self.current_joint_state=[math.radians(x) for x in deg]
            return
        self.delto_client.set_position(deg)

    def get_currents_a(self):
        if self.is_dummy:
            return [0.0]*12
        return self.delto_client.get_electric_current()

    # =========================
    # Joint state + torque proxy
    # =========================
    def read_joint_callback(self):
        if not self.is_connected and not self.is_dummy:
            return
        pos=self.get_position_deg()
        if pos is None: return
        self.current_joint_state=[math.radians(x) for x in pos]

        msg=JointState()
        msg.name=[f'F{i}M{j}' for i in range(1,4) for j in range(1,5)]
        msg.position=self.current_joint_state
        self.joint_pub.publish(msg)

    def read_currents_callback(self):
        if not self.is_connected and not self.is_dummy:
            return

        currents=self.get_currents_a()
        if currents is None: return
        self.last_currents_a=currents

        kt=float(self.get_parameter('kt_nm_per_a').value)
        tau=(kt*currents[IDX_F1M4],
             kt*currents[IDX_F2M4],
             kt*currents[IDX_F3M4])

        with self._tau_lock:
            self._latest_tau_hat=tau

        msg=Float32MultiArray()
        msg.data=list(tau)
        self.torque_pub.publish(msg)

    # =========================
    # Displacement detection
    # =========================
    def _check_displacement(self) -> bool:
        """
        Check if any finger has displaced beyond threshold.
        Returns True if displacement detected, False otherwise.
        """
        threshold = float(self.get_parameter('displacement_threshold_deg').value)
        window = int(self.get_parameter('displacement_window_samples').value)

        for finger_idx, (m4_idx, history) in enumerate([(IDX_F1M4, self._pos_history[0]),
                                                          (IDX_F2M4, self._pos_history[1]),
                                                          (IDX_F3M4, self._pos_history[2])]):
            if len(history) < window:
                continue

            # Calculate average displacement over the window
            avg_recent = sum(history[-window:]) / window
            start_pos = self._grasp_start_pos[m4_idx]
            displacement = abs(avg_recent - start_pos)

            if displacement > threshold:
                self.get_logger().info(
                    f"Displacement detected on Finger {finger_idx+1}: "
                    f"{displacement:.2f}° > {threshold:.2f}° (from {start_pos:.2f}° to {avg_recent:.2f}°)"
                )
                return True

        return False

    # =========================
    # Soft grasp controller
    # =========================
    def _grasp_loop(self):
        rate=float(self.get_parameter('grasp_rate_hz').value)
        dt=1.0/rate

        tau_des=float(self.get_parameter('grasp_tau_des').value)
        Kp=float(self.get_parameter('grasp_kp').value)

        while not self._shutdown_requested:
            if not self._grasp_active:
                time.sleep(0.02)
                # Clear position history when not grasping
                for history in self._pos_history:
                    history.clear()
                continue

            pos=self.get_position_deg()
            if pos is None:
                time.sleep(dt)
                continue

            # Record position history for displacement detection
            self._pos_history[0].append(pos[IDX_F1M4])
            self._pos_history[1].append(pos[IDX_F2M4])
            self._pos_history[2].append(pos[IDX_F3M4])

            # Check for displacement (object no longer in gripper)
            if self._check_displacement():
                print("Object lost! Opening gripper fully...")
                self.open_gripper_slow(2)
                self._grasp_active = False
                continue

            with self._tau_lock:
                tau1,tau2,tau3=self._latest_tau_hat

            e1,e2,e3=tau1-tau_des, tau2-tau_des, tau3-tau_des

            pos[IDX_F1M4] += -Kp*e1
            pos[IDX_F2M4] += -Kp*e2
            pos[IDX_F3M4] += -Kp*e3

            self.set_position_deg(pos)
            time.sleep(dt)

    # =========================
    # Keyboard UI
    # =========================
    def _keyboard_loop(self):
        print("\nKeyboard:")
        print("c close | o open | g soft grasp | s stop | quit")

        while True:
            cmd=input().strip().lower()

            if cmd in ('quit','exit'):
                rclpy.shutdown(); return
            elif cmd=='c':
                self.set_position_deg(CLOSE_DEG)
            elif cmd=='o':
                self.set_position_deg(OPEN_DEG)
            elif cmd=='g':
                print("Soft grasp ON")
                self.set_position_deg(CLOSE_DEG)
                time.sleep(1.0)
                # Record starting position for displacement tracking
                pos = self.get_position_deg()
                if pos is not None:
                    self._grasp_start_pos = pos
                self._grasp_active=True
            elif cmd=='s':
                print("Soft grasp OFF")
                self._grasp_active=False


def main():
    rclpy.init()
    node=DeltoSoftGrasp()
    node.connect()

    executor=MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()

if __name__=="__main__":
    main()