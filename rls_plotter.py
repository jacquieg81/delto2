#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone Torque Plotter for DELTO M4 torque proxy (raw vs RLS estimate).

Subscribes:
  - gripper/torque_raw_m4 (Float32MultiArray len=3)  [F1M4, F2M4, F3M4]
  - gripper/torque_hat_m4 (Float32MultiArray len=3)  [F1M4, F2M4, F3M4]

Run in a separate terminal (recommended):
  ros2 run delto_3f_driver delto_torque_plotter.py

Run "as background GUI" (detached):
  nohup ros2 run delto_3f_driver delto_torque_plotter.py > /tmp/plot.log 2>&1 & disown
"""

import time
import threading
from collections import deque
from typing import Deque, Tuple, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from std_msgs.msg import Float32MultiArray


class TorquePlotter(Node):
    def __init__(self):
        super().__init__('delto_torque_plotter')

        self.declare_parameter('plot_hz', 30.0)
        self.declare_parameter('plot_window_s', 8.0)

        self._lock = threading.Lock()
        self._buf: Deque[Tuple[float, List[float], List[float]]] = deque(maxlen=12000)
        self._last_raw: Optional[List[float]] = None
        self._last_hat: Optional[List[float]] = None

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=50,
            history=QoSHistoryPolicy.KEEP_LAST
        )

        self.sub_raw = self.create_subscription(
            Float32MultiArray, 'gripper/torque_raw_m4', self._on_raw, qos
        )
        self.sub_hat = self.create_subscription(
            Float32MultiArray, 'gripper/torque_hat_m4', self._on_hat, qos
        )

    def _push_if_ready(self):
        if self._last_raw is None or self._last_hat is None:
            return
        t = time.monotonic()
        with self._lock:
            self._buf.append((t, list(self._last_raw), list(self._last_hat)))

    def _on_raw(self, msg: Float32MultiArray):
        if len(msg.data) >= 3:
            self._last_raw = [float(msg.data[0]), float(msg.data[1]), float(msg.data[2])]
            self._push_if_ready()

    def _on_hat(self, msg: Float32MultiArray):
        if len(msg.data) >= 3:
            self._last_hat = [float(msg.data[0]), float(msg.data[1]), float(msg.data[2])]
            self._push_if_ready()

    def run_plot_mainthread(self):
        # GUI must be the main thread of THIS process.
        import matplotlib.pyplot as plt

        plt.ion()
        fig, ax = plt.subplots()
        ax.set_title("DELTO M4 Torque Proxy: Raw vs RLS Estimate")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Torque proxy (Nm)")

        (l_r1,) = ax.plot([], [], label="F1M4 raw")
        (l_h1,) = ax.plot([], [], label="F1M4 hat")
        (l_r2,) = ax.plot([], [], label="F2M4 raw")
        (l_h2,) = ax.plot([], [], label="F2M4 hat")
        (l_r3,) = ax.plot([], [], label="F3M4 raw")
        (l_h3,) = ax.plot([], [], label="F3M4 hat")
        ax.legend(loc="upper right")
        fig.tight_layout()

        t0 = None
        shutting_down = False

        def _on_close(_evt):
            nonlocal shutting_down
            shutting_down = True
            try:
                rclpy.shutdown()
            except Exception:
                pass

        fig.canvas.mpl_connect('close_event', _on_close)

        while rclpy.ok() and not shutting_down:
            plot_hz = max(1.0, float(self.get_parameter('plot_hz').value))
            window_s = max(0.5, float(self.get_parameter('plot_window_s').value))
            period = 1.0 / plot_hz

            with self._lock:
                data = list(self._buf)

            if len(data) >= 2:
                ts = [d[0] for d in data]
                if t0 is None:
                    t0 = ts[0]
                xs = [ti - t0 for ti in ts]

                x_max = xs[-1]
                x_min = max(0.0, x_max - window_s)

                def slice_xy(x, y):
                    outx, outy = [], []
                    for xi, yi in zip(x, y):
                        if xi >= x_min:
                            outx.append(xi)
                            outy.append(yi)
                    return outx, outy

                raw1 = [d[1][0] for d in data]; raw2 = [d[1][1] for d in data]; raw3 = [d[1][2] for d in data]
                hat1 = [d[2][0] for d in data]; hat2 = [d[2][1] for d in data]; hat3 = [d[2][2] for d in data]

                x1, y1 = slice_xy(xs, raw1); x2, y2 = slice_xy(xs, hat1)
                x3, y3 = slice_xy(xs, raw2); x4, y4 = slice_xy(xs, hat2)
                x5, y5 = slice_xy(xs, raw3); x6, y6 = slice_xy(xs, hat3)

                l_r1.set_data(x1, y1); l_h1.set_data(x2, y2)
                l_r2.set_data(x3, y3); l_h2.set_data(x4, y4)
                l_r3.set_data(x5, y5); l_h3.set_data(x6, y6)

                ax.set_xlim(x_min, max(x_max, x_min + 1e-3))

                ys_vis = y1 + y2 + y3 + y4 + y5 + y6
                if ys_vis:
                    y_lo = min(ys_vis)
                    y_hi = max(ys_vis)
                    if abs(y_hi - y_lo) < 1e-6:
                        y_hi = y_lo + 1e-3
                    pad = 0.1 * (y_hi - y_lo)
                    ax.set_ylim(y_lo - pad, y_hi + pad)

                fig.canvas.draw_idle()
                plt.pause(0.001)
            else:
                plt.pause(0.01)

            time.sleep(period)

        try:
            plt.ioff()
            plt.close(fig)
        except Exception:
            pass


def main():
    rclpy.init()

    node = TorquePlotter()
    node.get_logger().info("Torque plotter running (close the plot window to exit)")

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    # Spin ROS in a background thread so matplotlib owns the main thread.
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.run_plot_mainthread()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            executor.shutdown()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
