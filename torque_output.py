#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.duration import Duration

from std_msgs.msg import Bool, Float32MultiArray
from sensor_msgs.msg import JointState

import pinocchio as pin


def damped_pinv(A: np.ndarray, lam: float) -> np.ndarray:
    """
    Damped least-squares pseudoinverse.
    For A (m x n), returns A^+ (n x m).
    """
    m, n = A.shape
    if m <= n:
        # A^+ = A^T (A A^T + lam^2 I)^-1
        return A.T @ np.linalg.inv(A @ A.T + (lam * lam) * np.eye(m))
    else:
        # A^+ = (A^T A + lam^2 I)^-1 A^T
        return np.linalg.inv(A.T @ A + (lam * lam) * np.eye(n)) @ A.T


class FingertipForceEstimator(Node):
    def __init__(self):
        super().__init__('delto_fingertip_force_estimator')

        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=5,
            lifespan=Duration(seconds=1),
            history=QoSHistoryPolicy.KEEP_LAST
        )

        # ---- params ----
        self.declare_parameter('urdf_path', '/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf')  # REQUIRED
        self.declare_parameter('base_frame', 'base_link')  # used only conceptually
        self.declare_parameter('kt_nm_per_a', 0.98)

        # These MUST match link/frame names in your URDF
        # If your URDF uses different names, change these params.
        self.declare_parameter('tip_frame_f1', 'F1_04')
        self.declare_parameter('tip_frame_f2', 'F2_04')
        self.declare_parameter('tip_frame_f3', 'F3_04')

        # Damping for force solve (stability)
        self.declare_parameter('force_damping', 0.02)

        # whether to print every cycle while enabled
        self.declare_parameter('verbose', True)

        # ---- state ----
        self.enabled = False
        self.q = None               # full pinocchio q
        self.currents = None        # len 12
        self.have_model = False

        # Load model
        urdf_path = str(self.get_parameter('urdf_path').value)
        if not urdf_path or not os.path.exists(urdf_path):
            self.get_logger().error("Parameter 'urdf_path' must be set to an existing URDF file.")
            return

        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # Map expected joint names to model indices
        self.expected_joint_names = [
            'F1M1','F1M2','F1M3','F1M4',
            'F2M1','F2M2','F2M3','F2M4',
            'F3M1','F3M2','F3M3','F3M4'
        ]
        self.idx_in_model = []
        for jn in self.expected_joint_names:
            if jn not in self.model.names:
                self.get_logger().error(f"URDF model missing joint name: {jn}")
                return
            self.idx_in_model.append(self.model.getJointId(jn))

        # Tip frames
        self.tip_names = [
            str(self.get_parameter('tip_frame_f1').value),
            str(self.get_parameter('tip_frame_f2').value),
            str(self.get_parameter('tip_frame_f3').value),
        ]
        self.tip_fids = []
        for nm in self.tip_names:
            if not self.model.existFrame(nm):
                self.get_logger().error(f"URDF model missing frame/link: {nm} (set tip_frame_f* params)")
                return
            self.tip_fids.append(self.model.getFrameId(nm))

        self.have_model = True
        self.get_logger().info(f"Loaded URDF with {self.model.nq} nq, {self.model.nv} nv. Tips={self.tip_names}")

        # Subs
        self.create_subscription(JointState, 'gripper/joint_states', self.on_joint_state, fast_qos)
        self.create_subscription(Float32MultiArray, 'gripper/motor_currents', self.on_currents, fast_qos)
        self.create_subscription(Bool, 'gripper/torque_watch_enabled', self.on_enabled, fast_qos)

        # Timer compute loop
        self.timer = self.create_timer(0.02, self.compute_loop)  # 50 Hz compute

    def on_enabled(self, msg: Bool):
        self.enabled = bool(msg.data)
        if self.enabled:
            self.get_logger().info("Force estimator ENABLED (torque watch ON)")
        else:
            self.get_logger().info("Force estimator DISABLED (torque watch OFF)")

    def on_currents(self, msg: Float32MultiArray):
        if len(msg.data) >= 12:
            self.currents = np.array(msg.data[:12], dtype=float)

    def on_joint_state(self, msg: JointState):
        # msg.name order in your driver is fixed; msg.position is radians for 12 joints
        if len(msg.position) < 12:
            return
        q12 = np.array(msg.position[:12], dtype=float)

        # Build full pinocchio q (assume fixed base, only these 12 joints)
        # Most URDFs will have nq == number of joints (12) for fixed base.
        # If your model has extra joints, you’ll need to extend this mapping.
        if self.model.nq == 12:
            self.q = q12.copy()
        else:
            # Best-effort: fill zeros then assign by joint ids’ idx_q
            qfull = np.zeros(self.model.nq)
            for i, jname in enumerate(self.expected_joint_names):
                jid = self.model.getJointId(jname)
                idxq = self.model.joints[jid].idx_q
                nqj = self.model.joints[jid].nq
                if nqj == 1:
                    qfull[idxq] = q12[i]
            self.q = qfull

    def compute_loop(self):
        if not self.have_model or not self.enabled:
            return
        if self.q is None or self.currents is None:
            return

        kt = float(self.get_parameter('kt_nm_per_a').value)
        lam = float(self.get_parameter('force_damping').value)
        verbose = bool(self.get_parameter('verbose').value)

        # torque proxy per motor
        tau12 = kt * self.currents  # Nm (proxy)

        # Forward kinematics
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

        # Per-finger joint indices in the 12-vector
        fingers = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
        ]

        forces = []
        for f_idx, (fid, jidxs) in enumerate(zip(self.tip_fids, fingers)):
            # 6 x nv Jacobian in WORLD coordinates
            J6 = pin.computeFrameJacobian(self.model, self.data, self.q, fid, pin.ReferenceFrame.WORLD)

            # We want translational force only: relate joint torques to force at tip.
            # tau = J^T * wrench, where wrench = [Fx,Fy,Fz,Tx,Ty,Tz]
            # Use only force part (first 3 rows): tau ≈ Jv^T * F
            Jv = J6[0:3, :]  # 3 x nv

            # Extract the 4 joint torques for this finger (as a vector tau_f of size 4)
            # But Jv is 3 x nv; we need the columns corresponding to those joints.
            # For a 1-DOF revolute joint, the corresponding column in nv is at joint.idx_v
            cols = []
            for i12 in jidxs:
                jname = self.expected_joint_names[i12]
                jid = self.model.getJointId(jname)
                idxv = self.model.joints[jid].idx_v
                cols.append(idxv)

            Jv_f = Jv[:, cols]          # 3 x 4
            tau_f = tau12[jidxs]        # 4,

            # Solve Jv_f^T F ≈ tau_f  =>  A F ≈ tau  where A = Jv_f^T (4x3)
            A = Jv_f.T                  # 4 x 3
            F = damped_pinv(A, lam) @ tau_f  # (3x4)(4,) -> (3,)

            forces.append(F)

        F1, F2, F3 = forces
        Fsum = F1 + F2 + F3

        if verbose:
            self.get_logger().info(
                f"F1=[{F1[0]:+.2f},{F1[1]:+.2f},{F1[2]:+.2f}] N  "
                f"F2=[{F2[0]:+.2f},{F2[1]:+.2f},{F2[2]:+.2f}] N  "
                f"F3=[{F3[0]:+.2f},{F3[1]:+.2f},{F3[2]:+.2f}] N  "
                f"SUM=[{Fsum[0]:+.2f},{Fsum[1]:+.2f},{Fsum[2]:+.2f}] N"
            )
            time.sleep(1)


def main(args=None):
    rclpy.init(args=args)
    node = FingertipForceEstimator()

    if not getattr(node, "have_model", False):
        # model failed to load; exit cleanly
        node.destroy_node()
        rclpy.shutdown()
        return

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
