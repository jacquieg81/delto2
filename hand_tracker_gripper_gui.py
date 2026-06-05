#!/usr/bin/env python3
"""
Basic gripper GUI with ROS2 hand gesture control.

- Connect/Stop buttons for the gripper socket.
- Subscribes to /hand_tracker/hands and expects std_msgs/String labels.
- If the label contains "fist", the gripper closes.
- If the label contains "five", the gripper opens.

This script uses the same low-level packet format as the existing gripper
controllers in this workspace.
"""

import signal
import socket
import struct
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

HOST = "169.254.186.72"
PORT = 10000
CONTROL_DT = 0.02

Kp = 2.0
Kd = 0.003

STANDARD_CLOSED_TARGETS = {
    1: 0, 2: 0, 3: 600, 4: 800,
    5: -600, 6: 0, 7: 600, 8: 800,
    9: 600, 10: 0, 11: 600, 12: 800,
}

STANDARD_OPEN_TARGETS = {
    1: 0, 2: 0, 3: 350, 4: 400,
    5: -600, 6: 0, 7: 350, 8: 400,
    9: 600, 10: 0, 11: 350, 12: 400,
}


def crc16_arc(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def build_read():
    pkt = bytes([0x01, 0x05, 0xEE])
    return pkt + struct.pack("<H", crc16_arc(pkt))


def build_duty(duties):
    pkt = bytearray([0x03, 0x28])
    for i in range(1, 13):
        pkt.append(i)
        pkt += struct.pack(">h", duties.get(i, 0))
    pkt += struct.pack("<H", crc16_arc(pkt))
    return pkt


def parse(data):
    pos = {}
    cur = {}
    i = 2
    for _ in range(12):
        motor_id = data[i]
        pos[motor_id] = int.from_bytes(data[i + 1 : i + 3], "big", signed=True)
        cur[motor_id] = int.from_bytes(data[i + 3 : i + 5], "big", signed=True)
        i += 5
    return pos, cur


class GripperApp:
    def __init__(self):
        self.sock = None
        self.connected = False
        self.running = True

        self.pos = {i: 0 for i in range(1, 13)}
        self.cur = {i: 0 for i in range(1, 13)}
        self.prev_pos = {i: 0 for i in range(1, 13)}
        self.prev_err = {i: 0 for i in range(1, 13)}
        self.prev_time = time.time()

        self.target_pose = STANDARD_OPEN_TARGETS.copy()
        self.last_hand_label = "none"
        self.status = "DISCONNECTED"

        self._status_lock = threading.Lock()

        self.ros_ready = False
        self._rclpy = None
        self._ros_node = None
        self._ros_executor = None
        self._ros_thread = None
        self._gesture_sub = None

        self._start_ros()

        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.control_thread.start()

    def _set_status(self, value):
        with self._status_lock:
            self.status = value

    def _start_ros(self):
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from std_msgs.msg import String

            rclpy.init()
            self._rclpy = rclpy
            self._ros_node = Node("hand_tracker_gripper_gui")
            self._gesture_sub = self._ros_node.create_subscription(
                String,
                "/hand_tracker/hands",
                self._hand_cb,
                10,
            )
            self._ros_executor = SingleThreadedExecutor()
            self._ros_executor.add_node(self._ros_node)
            self._ros_thread = threading.Thread(target=self._ros_executor.spin, daemon=True)
            self._ros_thread.start()
            self.ros_ready = True
            print("ROS2 subscriber ready on /hand_tracker/hands")
        except Exception as exc:
            self.ros_ready = False
            self._set_status(f"ROS2 unavailable: {exc}")
            print(f"ROS2 unavailable: {exc}")

    def connect(self):
        try:
            self._set_status("CONNECTING...")
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
            self.sock = socket.socket()
            self.sock.settimeout(5)
            self.sock.connect((HOST, PORT))
            self.sock.settimeout(1)
            self.connected = True
            self._set_status("CONNECTED")
            print("Connected")
        except Exception as exc:
            self.connected = False
            self._set_status(f"CONNECT FAILED: {exc}")
            print(exc)
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None

    def _hand_cb(self, msg):
        try:
            label = str(getattr(msg, "data", msg)).strip().lower()
        except Exception:
            return

        if "fist" in label:
            self.last_hand_label = "fist"
            self.target_pose = STANDARD_CLOSED_TARGETS.copy()
            self._set_status("HAND: fist -> close")
            print("HAND TRACKER: fist -> closing")
        elif "five" in label:
            self.last_hand_label = "five"
            self.target_pose = STANDARD_OPEN_TARGETS.copy()
            self._set_status("HAND: five -> open")
            print("HAND TRACKER: five -> opening")

    def read_state(self):
        self.sock.send(build_read())
        data_raw = self.sock.recv(1024)
        self.pos, self.cur = parse(data_raw)

    def send_duties(self, duties):
        self.sock.send(build_duty(duties))

    def pd_control(self, targets, dt):
        duties = {}
        for m in range(1, 13):
            error = targets[m] - self.pos[m]
            d_error = (error - self.prev_err[m]) / max(dt, 1e-3)
            u = Kp * error + Kd * d_error
            duties[m] = int(np.clip(u, -500, 500))
            self.prev_err[m] = error
        return duties

    def control_loop(self):
        while self.running:
            if not self.connected or self.sock is None:
                time.sleep(0.1)
                continue

            try:
                self.read_state()

                now = time.time()
                dt = now - self.prev_time
                self.prev_time = now

                duties = self.pd_control(self.target_pose, dt)
                self.send_duties(duties)
                self.prev_pos = self.pos.copy()
                time.sleep(CONTROL_DT)
            except Exception as exc:
                self._set_status(f"ERROR: {exc}")
                print(exc)
                time.sleep(0.1)

    def stop(self):
        self.running = False
        try:
            if self.sock is not None:
                stop_pkt = build_duty({i: 0 for i in range(1, 13)})
                for _ in range(5):
                    try:
                        self.sock.send(stop_pkt)
                    except Exception:
                        break
                    time.sleep(0.05)
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
        finally:
            self.connected = False

            try:
                if self._ros_executor is not None:
                    try:
                        self._ros_executor.shutdown()
                    except Exception:
                        pass
                if self._ros_node is not None:
                    try:
                        self._ros_node.destroy_node()
                    except Exception:
                        pass
                if self._rclpy is not None:
                    try:
                        self._rclpy.shutdown()
                    except Exception:
                        pass
            except Exception:
                pass


class GripperGUI:
    def __init__(self, root):
        self.root = root
        self.app = GripperApp()

        root.title("Hand Tracker Gripper GUI")
        root.geometry("420x240")

        self.status_var = tk.StringVar(value="DISCONNECTED")
        self.hand_var = tk.StringVar(value="HAND: none")

        title = ttk.Label(root, text="Hand Tracker Gripper", font=("TkDefaultFont", 16, "bold"))
        title.pack(pady=(16, 8))

        self.status_label = ttk.Label(root, textvariable=self.status_var)
        self.status_label.pack(pady=4)

        self.hand_label = ttk.Label(root, textvariable=self.hand_var)
        self.hand_label.pack(pady=4)

        button_row = ttk.Frame(root)
        button_row.pack(pady=18)

        self.connect_btn = ttk.Button(button_row, text="CONNECT", command=self.on_connect)
        self.connect_btn.grid(row=0, column=0, padx=8)

        self.stop_btn = ttk.Button(button_row, text="STOP", command=self.on_stop)
        self.stop_btn.grid(row=0, column=1, padx=8)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.refresh_ui()

    def on_connect(self):
        threading.Thread(target=self.app.connect, daemon=True).start()

    def on_stop(self):
        self.app.stop()
        self.root.after(50, self.root.destroy)

    def on_close(self):
        self.on_stop()

    def refresh_ui(self):
        self.status_var.set(self.app.status)
        self.hand_var.set(f"HAND: {self.app.last_hand_label}")
        if self.app.running:
            self.root.after(100, self.refresh_ui)


def main():
    root = tk.Tk()
    gui = GripperGUI(root)
    
    def on_sigint(signum, frame):
        print("\nReceived Ctrl+C, disconnecting...")
        gui.on_stop()
    
    signal.signal(signal.SIGINT, on_sigint)
    root.mainloop()


if __name__ == "__main__":
    main()
