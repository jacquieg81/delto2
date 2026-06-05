#!/usr/bin/env python3
"""
ROS2 Node for computing motor torques using Pinocchio
Subscribes to joint states and publishes computed torques using inverse dynamics

Usage:
    ros2 run delto_3f_driver pinocchio_torque_estimator.py
"""

import sys
import os
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray
import time

# Pinocchio
try:
    import pinocchio
    PINOCCHIO_AVAILABLE = True
except ImportError:
    PINOCCHIO_AVAILABLE = False
    print("ERROR: Pinocchio not available. Install with: pip install pin")
    sys.exit(1)

# Matplotlib for plotting
try:
    import matplotlib
    # Use non-blocking backend (TkAgg, Qt5Agg, etc.)
    # This prevents matplotlib from blocking the main thread
    matplotlib.use('TkAgg')  # Try TkAgg first (usually available)
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not available. Plotting disabled.")
except Exception as e:
    # If TkAgg fails, try default backend
    try:
        import matplotlib.pyplot as plt
        MATPLOTLIB_AVAILABLE = True
        print(f"WARNING: Could not set TkAgg backend, using default: {e}")
    except ImportError:
        MATPLOTLIB_AVAILABLE = False
        print("WARNING: matplotlib not available. Plotting disabled.")

# ROS2 package utilities
try:
    from ament_index_python.packages import get_package_share_directory
    PACKAGE_UTILS_AVAILABLE = True
except ImportError:
    PACKAGE_UTILS_AVAILABLE = False
    print("WARNING: ament_index_python not available. URDF path resolution may fail.")


class PinocchioTorqueEstimator(Node):
    """ROS2 node that computes motor torques using Pinocchio inverse dynamics"""
    
    def __init__(self):
        super().__init__('pinocchio_torque_estimator')
        
        # Declare parameters
        self.declare_parameter('urdf_path', '')
        self.declare_parameter('publish_rate', 100.0)  # Hz
        self.declare_parameter('gear_ratio', 1.0)  # Gear ratio to convert joint torques to motor torques
        self.declare_parameter('torque_scale', 1.0)  # Optional scaling factor for debugging
        self.declare_parameter('damping_coefficient', 1.1)  # Damping coefficient (Nm·s/rad)
        self.declare_parameter('friction_coefficient', 1.1)  # Static/Coulomb friction coefficient (Nm)
        self.declare_parameter('enable_plotting', True)  # Enable real-time plotting
        self.declare_parameter('normalize_gravity_to_finger_frame', False)  # Normalize gravity torques to finger-local frame
        self.declare_parameter('velocity_deadband', 0.001)  # Velocity threshold below which to treat as zero (rad/s)
        self.declare_parameter('plot_joint_index', -1)  # Joint index to plot (-1 = all joints, 0-11 = specific joint)
        
        # Get URDF path
        urdf_path = self.get_parameter('urdf_path').get_parameter_value().string_value
        
        # If not provided, try to find it automatically
        if not urdf_path or not os.path.exists(urdf_path):
            if PACKAGE_UTILS_AVAILABLE:
                try:
                    # Try to find the URDF from package
                    delto_desc_pkg = get_package_share_directory('delto_description')
                    urdf_path = os.path.join(delto_desc_pkg, 'urdf', 'delto_gripper_3f.urdf')
                    if not os.path.exists(urdf_path):
                        # Try the xacro version
                        delto_driver_pkg = get_package_share_directory('delto_3f_driver')
                        urdf_path = os.path.join(delto_driver_pkg, 'urdf', 'delto_3f_driver.xacro')
                except:
                    pass
            
            # Fallback to hardcoded path
            if not urdf_path or not os.path.exists(urdf_path):
                urdf_path = '/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf'
        
        self.get_logger().info(f"Loading URDF from: {urdf_path}")
        
        # Load model from URDF
        try:
            self.model = pinocchio.buildModelFromUrdf(urdf_path)
            self.data = self.model.createData()
            
            # Set gravity vector (default is [0, 0, -9.81], but let's make sure)
            # Pinocchio uses positive Z up, so gravity is negative Z
            self.model.gravity.linear = np.array([0., 0., -9.81])
            
            self.get_logger().info(f"✓ Pinocchio model loaded: {self.model.nq} DOF, {self.model.nv} joints")
            self.get_logger().info(f"  Gravity vector: {self.model.gravity.linear}")
            
            # Compute total mass for verification
            total_mass = sum([self.model.inertias[i].mass for i in range(1, len(self.model.inertias))])
            self.get_logger().info(f"  Total model mass: {total_mass:.4f} kg")
        except Exception as e:
            self.get_logger().error(f"Failed to load URDF: {e}")
            raise
        
        # Map joint names to indices in Pinocchio model
        # Pinocchio models typically have "universe" joint at index 0 (fixed base)
        self.joint_name_to_index = {}
        self.joint_index_to_gripper = {}  # Map Pinocchio index to gripper joint index
        
        # Expected joint names (from gripper, in order)
        self.expected_joint_names = [
            'F1M1', 'F1M2', 'F1M3', 'F1M4',
            'F2M1', 'F2M2', 'F2M3', 'F2M4',
            'F3M1', 'F3M2', 'F3M3', 'F3M4'
        ]
        
        # Build mapping from model joint names to our gripper joint indices
        # Pinocchio's model.names includes all joints including fixed ones
        # We need to find the actuated revolute joints
        for gripper_idx, joint_name in enumerate(self.expected_joint_names):
            # Find this joint in the Pinocchio model
            found = False
            for model_idx, model_name in enumerate(self.model.names):
                if model_name == joint_name:
                    self.joint_name_to_index[joint_name] = model_idx
                    self.joint_index_to_gripper[model_idx] = gripper_idx
                    self.get_logger().info(f"Mapped {joint_name} -> model index {model_idx} -> gripper index {gripper_idx}")
                    found = True
                    break
            if not found:
                self.get_logger().warn(f"Joint {joint_name} not found in Pinocchio model!")
        
        # Debug: print all model joint names
        self.get_logger().info(f"Pinocchio model has {len(self.model.names)} joints:")
        for idx, name in enumerate(self.model.names):
            self.get_logger().info(f"  [{idx}] {name}")
        
        self.get_logger().info(f"Joint mapping: {len(self.joint_name_to_index)} joints mapped")
        if len(self.joint_name_to_index) < 12:
            self.get_logger().warn(f"Only {len(self.joint_name_to_index)} joints mapped (expected 12)")
        
        # Store current joint state
        self.joint_positions = None
        self.joint_velocities = None
        self.joint_accelerations = None
        
        # Data storage for plotting
        self.enable_plotting = self.get_parameter('enable_plotting').get_parameter_value().bool_value
        self.plot_data = {
            'time': [],
            'torques': [],  # List of 12-element arrays
            'gravity_torques': [],  # Gravity component only
            'damping_torques': [],  # Damping component only
            'friction_torques': [],  # Friction component only
            'velocities': [],  # Joint velocities (rad/s)
            'max_points': 500  # Keep last 500 points (~5 seconds at 100Hz)
        }
        self.plot_start_time = None
        self.plot_fig = None
        self.plot_axes = None
        self.plot_lines = None
        self.plot_update_counter = 0
        
        # QoS profile for real-time performance
        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST
        )
        
        # Subscriber for joint states
        self.joint_state_sub = self.create_subscription(
            JointState,
            'gripper/joint_states',
            self.joint_state_callback,
            fast_qos
        )
        
        # Publisher for computed torques
        self.torque_pub = self.create_publisher(
            Float32MultiArray,
            'gripper/computed_torques',
            fast_qos
        )
        
        # Optional: subscribe to accelerations if computed elsewhere
        self.acceleration_sub = self.create_subscription(
            Float32MultiArray,
            'gripper/computed_accelerations',  # From your custom script
            self.acceleration_callback,
            fast_qos
        )
        
        # Timer for publishing at specified rate
        publish_rate = self.get_parameter('publish_rate').get_parameter_value().double_value
        self.timer = self.create_timer(1.0 / publish_rate, self.publish_torques)
        
        # Get damping and friction parameters for logging
        damping_coeff = self.get_parameter('damping_coefficient').get_parameter_value().double_value
        friction_coeff = self.get_parameter('friction_coefficient').get_parameter_value().double_value
        
        self.get_logger().info("Pinocchio torque estimator node initialized")
        self.get_logger().info(f"Subscribing to: gripper/joint_states")
        self.get_logger().info(f"Publishing to: gripper/computed_torques")
        self.get_logger().info(f"Publish rate: {publish_rate} Hz")
        velocity_deadband = self.get_parameter('velocity_deadband').get_parameter_value().double_value
        self.get_logger().info(f"Damping coefficient: {damping_coeff} Nm·s/rad")
        self.get_logger().info(f"Friction coefficient: {friction_coeff} Nm")
        self.get_logger().info(f"Velocity deadband: {velocity_deadband} rad/s (velocities below this treated as zero)")
        self.get_logger().info(f"Computing MOTOR torques (with damping and friction)")
        self.get_logger().info("")
        normalize_gravity = self.get_parameter('normalize_gravity_to_finger_frame').get_parameter_value().bool_value
        if normalize_gravity:
            self.get_logger().info("✓ Gravity torques normalized to finger-local frame")
            self.get_logger().info("  Fingers in same relative configuration will show same gravity torques")
        else:
            self.get_logger().info("NOTE: Gravity torques may differ between fingers even with same joint angles")
            self.get_logger().info("  because fingers are oriented differently in base frame:")
            self.get_logger().info("  - F1M1: rpy=(0,0,0) - points in +X direction")
            self.get_logger().info("  - F2M1: rpy=(0,0,-π) - rotated 180° around Z")
            self.get_logger().info("  - F3M1: rpy=(0,0,-π) - rotated 180° around Z")
            self.get_logger().info("  Enable normalize_gravity_to_finger_frame:=true to normalize")
        
        # Initialize plotting if enabled
        if self.enable_plotting and MATPLOTLIB_AVAILABLE:
            self._init_plotting()
        elif self.enable_plotting and not MATPLOTLIB_AVAILABLE:
            self.get_logger().warn("Plotting requested but matplotlib not available. Install with: pip install matplotlib")
    
    def joint_state_callback(self, msg: JointState):
        """Callback for joint state messages"""
        # Extract positions and velocities
        if len(msg.position) >= 12 and len(msg.velocity) >= 12:
            self.joint_positions = np.array(msg.position[:12])
            self.joint_velocities = np.array(msg.velocity[:12])
            # Log first message received (for debugging)
            if not hasattr(self, '_first_msg_logged'):
                self.get_logger().info("✓ Received first joint state message!")
                self.get_logger().info(f"  Positions: {self.joint_positions[:3]}... (showing first 3)")
                self.get_logger().info(f"  Velocities: {self.joint_velocities[:3]}... (showing first 3)")
                self._first_msg_logged = True
        else:
            self.get_logger().warn(f"Received joint state with insufficient data: {len(msg.position)} positions, {len(msg.velocity)} velocities")
    
    def acceleration_callback(self, msg: Float32MultiArray):
        """Callback for acceleration messages (optional, from custom script)"""
        if len(msg.data) >= 12:
            self.joint_accelerations = np.array(msg.data[:12])
    
    def compute_torques(self, q, qd, qdd=None, return_components=False):
        """
        Compute motor torques using Pinocchio inverse dynamics
        
        Args:
            q: Joint positions (rad) - 12 values [F1M1, F1M2, ..., F3M4]
            qd: Joint velocities (rad/s) - 12 values
            qdd: Joint accelerations (rad/s²) - 12 values. If None, assumes zero acceleration
            return_components: If True, also return gravity, damping, and friction components
        
        Returns:
            tau: Computed motor torques (Nm) - 12 values
            If return_components=True, also returns (tau_gravity, tau_damping, tau_friction)
        """
        if qdd is None:
            qdd = np.zeros(12)
        
        # Pinocchio model includes universe joint (fixed base) at index 0
        # Create full configuration vector
        q_full = pinocchio.neutral(self.model)  # Start with neutral configuration
        qd_full = np.zeros(self.model.nv)
        qdd_full = np.zeros(self.model.nv)
        
        # Map gripper joints to model joints
        # Store velocity index mapping for torque extraction
        gripper_to_vidx = {}
        
        for gripper_idx, joint_name in enumerate(self.expected_joint_names):
            if joint_name in self.joint_name_to_index:
                model_idx = self.joint_name_to_index[joint_name]
                if model_idx < len(self.model.joints):
                    joint = self.model.joints[model_idx]
                    
                    # Use joint's actual configuration and velocity indices, not model_idx
                    # For revolute joints, idx_q and idx_v should be the same
                    if hasattr(joint, 'idx_q') and hasattr(joint, 'idx_v'):
                        q_idx = joint.idx_q
                        v_idx = joint.idx_v
                        
                        # Set configuration using joint's idx_q
                        if q_idx < self.model.nq:
                            q_full[q_idx] = q[gripper_idx]
                        else:
                            self.get_logger().warn(f"Config index {q_idx} out of range for {joint_name} (nq={self.model.nq})")
                        
                        # Set velocities and accelerations using joint's idx_v
                        if v_idx < self.model.nv:
                            qd_full[v_idx] = qd[gripper_idx]
                            qdd_full[v_idx] = qdd[gripper_idx]
                            gripper_to_vidx[gripper_idx] = v_idx
                        else:
                            self.get_logger().warn(f"Velocity index {v_idx} out of range for {joint_name} (nv={self.model.nv})")
                    elif hasattr(joint, 'idx_v'):
                        # Fallback: only velocity index available
                        v_idx = joint.idx_v
                        # Try using model_idx for configuration (might work if no fixed joints before)
                        if model_idx < self.model.nq:
                            q_full[model_idx] = q[gripper_idx]
                        if v_idx < self.model.nv:
                            qd_full[v_idx] = qd[gripper_idx]
                            qdd_full[v_idx] = qdd[gripper_idx]
                            gripper_to_vidx[gripper_idx] = v_idx
                    else:
                        self.get_logger().warn(f"Joint {joint_name} has no idx_q or idx_v attribute")
        
        # Compute inverse dynamics: tau = M(q)q'' + C(q,q')q' + g(q)
        tau_full = pinocchio.rnea(self.model, self.data, q_full, qd_full, qdd_full)
        
        # Also compute gravity-only torques for visualization
        # Set velocities and accelerations to zero to get only gravity
        qd_zero = np.zeros(self.model.nv)
        qdd_zero = np.zeros(self.model.nv)
        tau_gravity_full = pinocchio.rnea(self.model, self.data, q_full, qd_zero, qdd_zero)
        
        # Extract torques for the 12 actuated joints
        # Pinocchio's rnea returns torques in velocity space (nv elements)
        # Use the velocity index mapping we created during configuration setup
        tau = np.zeros(12)
        tau_gravity = np.zeros(12)
        for gripper_idx, joint_name in enumerate(self.expected_joint_names):
            if gripper_idx in gripper_to_vidx:
                v_idx = gripper_to_vidx[gripper_idx]
                if v_idx < len(tau_full):
                    tau[gripper_idx] = tau_full[v_idx]
                    tau_gravity[gripper_idx] = tau_gravity_full[v_idx]
                else:
                    self.get_logger().warn(f"Velocity index {v_idx} out of range for {joint_name} (tau_full length: {len(tau_full)})")
            else:
                # Fallback: try to find it from joint mapping
                if joint_name in self.joint_name_to_index:
                    model_idx = self.joint_name_to_index[joint_name]
                    if model_idx < len(self.model.joints):
                        joint = self.model.joints[model_idx]
                        if hasattr(joint, 'idx_v'):
                            v_idx = joint.idx_v
                            if v_idx < len(tau_full):
                                tau[gripper_idx] = tau_full[v_idx]
                                tau_gravity[gripper_idx] = tau_gravity_full[v_idx]
                                gripper_to_vidx[gripper_idx] = v_idx  # Cache it
                            else:
                                self.get_logger().warn(f"Velocity index {v_idx} out of range for {joint_name}")
                        else:
                            self.get_logger().warn(f"Joint {joint_name} (model idx {model_idx}) has no idx_v attribute")
                    else:
                        self.get_logger().warn(f"Model index {model_idx} out of range for {joint_name}")
                else:
                    self.get_logger().warn(f"Joint {joint_name} not in mapping!")
        
        # Apply gear ratio and scaling (if configured)
        # Note: If motors have gearboxes, joint torques need to be multiplied by gear ratio
        # to get motor torques. Typical gear ratios are 10:1 to 100:1 for small motors.
        gear_ratio = self.get_parameter('gear_ratio').get_parameter_value().double_value
        torque_scale = self.get_parameter('torque_scale').get_parameter_value().double_value
        
        if gear_ratio != 1.0 or torque_scale != 1.0:
            tau = tau * gear_ratio * torque_scale
            tau_gravity = tau_gravity * gear_ratio * torque_scale
        
        # Normalize gravity torques to finger-local frame if requested
        # This makes gravity torques comparable across fingers when in same relative configuration
        # F2M1 and F3M1 are rotated 180° relative to F1M1 in base frame, so we account for this
        normalize_gravity = self.get_parameter('normalize_gravity_to_finger_frame').get_parameter_value().bool_value
        if normalize_gravity:
            # Create normalization factors: +1 for F1, -1 for F2 and F3 (due to 180° base rotation)
            # This accounts for the base joint orientation difference so same relative configs show same values
            gravity_normalization = np.array([
                1.0, 1.0, 1.0, 1.0,  # F1: no change
                -1.0, -1.0, -1.0, -1.0,  # F2: negate (180° rotation in base frame)
                -1.0, -1.0, -1.0, -1.0   # F3: negate (180° rotation in base frame)
            ])
            tau_gravity = tau_gravity * gravity_normalization
        
        # Add damping: τ_damping = -damping_coefficient * velocity
        # Damping opposes motion, so it's negative of velocity
        # Apply velocity deadband to prevent noise amplification when stationary
        damping_coeff = self.get_parameter('damping_coefficient').get_parameter_value().double_value
        velocity_deadband = self.get_parameter('velocity_deadband').get_parameter_value().double_value
        tau_damping = np.zeros(12)
        if damping_coeff != 0.0:
            # Apply deadband: if velocity is below threshold, treat as zero
            qd_filtered = np.where(np.abs(qd) < velocity_deadband, 0.0, qd)
            tau_damping = -damping_coeff * qd_filtered  # qd is joint velocities (rad/s)
            tau = tau + tau_damping
        
        # Add friction: τ_friction = -friction_coefficient * sign(velocity)
        # TEMPORARILY DISABLED: Ignoring friction for now to see gravity variations
        friction_coeff = self.get_parameter('friction_coefficient').get_parameter_value().double_value
        tau_friction = np.zeros(12)
        if friction_coeff != 0.0:
            # Use the same velocity deadband for friction computation
            for i in range(12):
                if abs(qd[i]) >= velocity_deadband:  # Moving: use Coulomb friction
                    # Coulomb friction opposes velocity direction
                    tau_friction[i] = -friction_coeff * np.sign(qd[i])
                else:  # Stationary: static friction is constant
                    # Use constant magnitude friction_coeff, always in same direction (negative)
                    # This represents a constant friction offset regardless of gravity direction
                    tau_friction[i] = -friction_coeff  # Constant static friction
            tau = tau + tau_friction
        
        if return_components:
            return tau, tau_gravity, tau_damping, tau_friction
        return tau
    
    def compute_accelerations(self, q, qd, tau):
        """
        Compute joint accelerations using Pinocchio forward dynamics
        
        Args:
            q: Joint positions (rad) - 12 values
            qd: Joint velocities (rad/s) - 12 values
            tau: Joint torques (Nm) - 12 values
        
        Returns:
            qdd: Computed joint accelerations (rad/s²) - 12 values
        """
        # Map to full state
        q_full = np.zeros(self.model.nq)
        qd_full = np.zeros(self.model.nv)
        tau_full = np.zeros(self.model.nv)
        
        for i, joint_name in enumerate(self.expected_joint_names):
            if joint_name in self.joint_name_to_index:
                idx = self.joint_name_to_index[joint_name]
                if idx < len(q_full):
                    q_full[idx] = q[i]
                if idx < len(qd_full):
                    qd_full[idx] = qd[i]
                if idx < len(tau_full):
                    tau_full[idx] = tau[i]
        
        # Forward dynamics: q'' = M(q)^-1 * (tau - C(q,q')q' - g(q))
        qdd_full = pinocchio.aba(self.model, self.data, q_full, qd_full, tau_full)
        
        # Extract accelerations
        qdd = np.zeros(12)
        for i, joint_name in enumerate(self.expected_joint_names):
            if joint_name in self.joint_name_to_index:
                idx = self.joint_name_to_index[joint_name]
                if idx < len(qdd_full):
                    qdd[i] = qdd_full[idx]
        
        return qdd
    
    def _init_plotting(self):
        """Initialize matplotlib plotting"""
        plt.ion()  # Interactive mode
        
        # Get joint index to plot (-1 = all joints, 0-11 = specific joint)
        plot_joint_idx = self.get_parameter('plot_joint_index').get_parameter_value().integer_value
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                      'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        # Get parameters for title
        gravity_vec = self.model.gravity.linear
        damping_coeff = self.get_parameter('damping_coefficient').get_parameter_value().double_value
        friction_coeff = self.get_parameter('friction_coefficient').get_parameter_value().double_value
        
        if plot_joint_idx >= 0 and plot_joint_idx < 12:
            # Plot single joint
            self.plot_fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            self.plot_axes = [ax]  # Make it a list for consistency
            joint_name = joint_names[plot_joint_idx]
            self.plot_fig.suptitle(
                f'Pinocchio Motor Torque Estimation - {joint_name}\n'
                f'Gravity: [{gravity_vec[0]:.2f}, {gravity_vec[1]:.2f}, {gravity_vec[2]:.2f}] m/s² | '
                f'Damping: {damping_coeff} Nm·s/rad | '
                f'Friction: {friction_coeff} Nm',
                fontsize=12, fontweight='bold'
            )
            self.plot_joint_indices = [plot_joint_idx]  # Only plot this joint
        else:
            # Plot all joints (3x4 grid)
            self.plot_fig, self.plot_axes = plt.subplots(3, 4, figsize=(16, 12))
            self.plot_fig.suptitle(
                f'Pinocchio Motor Torque Estimation\n'
                f'Gravity: [{gravity_vec[0]:.2f}, {gravity_vec[1]:.2f}, {gravity_vec[2]:.2f}] m/s² | '
                f'Damping: {damping_coeff} Nm·s/rad | '
                f'Friction: {friction_coeff} Nm',
                fontsize=12, fontweight='bold'
            )
            self.plot_joint_indices = list(range(12))  # Plot all joints
        
        axes_flat = np.array(self.plot_axes).flatten()
        self.plot_lines = []
        
        for plot_idx, joint_idx in enumerate(self.plot_joint_indices):
            ax = axes_flat[plot_idx]
            joint_name = joint_names[joint_idx]
            
            # Plot total torque (solid line)
            line_total, = ax.plot([], [], 'b-', linewidth=2.0, label='Total Motor Torque', alpha=0.8)
            # Plot gravity component (dashed line)
            line_gravity, = ax.plot([], [], 'r--', linewidth=1.5, label='Gravity', alpha=0.6)
            # Plot damping component (dotted line)
            line_damping, = ax.plot([], [], 'g:', linewidth=1.0, label='Damping', alpha=0.5)
            # Plot friction component (dash-dot line)
            line_friction, = ax.plot([], [], 'm-.', linewidth=1.0, label='Friction', alpha=0.5)
            
            # Create secondary y-axis for velocities
            ax2 = ax.twinx()
            line_velocity, = ax2.plot([], [], 'c-', linewidth=1.5, label='Velocity', alpha=0.7)
            
            self.plot_lines.append((line_total, line_gravity, line_damping, line_friction, line_velocity, ax2, joint_idx))
            
            ax.set_title(f'{joint_name}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Torque (Nm)', color='black')
            ax2.set_ylabel('Velocity (rad/s)', color='cyan')
            ax.tick_params(axis='y', labelcolor='black')
            ax2.tick_params(axis='y', labelcolor='cyan')
            
            # Combine legends from both axes
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper right')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show(block=False)
        # Force the window to appear immediately
        self.plot_fig.canvas.draw()
        self.plot_fig.canvas.flush_events()
        time.sleep(0.1)  # Give window time to appear
        self.get_logger().info("✓ Real-time plotting initialized")
        if plot_joint_idx >= 0 and plot_joint_idx < 12:
            self.get_logger().info(f"  Plotting joint: {joint_names[plot_joint_idx]} (index {plot_joint_idx})")
        else:
            self.get_logger().info(f"  Plotting all 12 joints")
        self.get_logger().info(f"  Gravity vector: {gravity_vec} m/s² (Z-up convention, gravity is negative Z)")
        self.get_logger().info(f"  Gravity explanation: [0, 0, -9.81] means gravity pulls DOWN (negative Z) at 9.81 m/s²")
    
    def _update_plot(self, current_time, tau, tau_gravity, tau_damping, tau_friction, velocities=None):
        """Update the plot with new torque data"""
        if not self.enable_plotting or not MATPLOTLIB_AVAILABLE or self.plot_fig is None:
            return
        
        # Apply velocity deadband to filter out noise when stationary
        velocity_deadband = self.get_parameter('velocity_deadband').get_parameter_value().double_value
        if velocities is not None:
            # Zero out velocities below the deadband threshold (treat as stationary)
            velocities_filtered = np.where(np.abs(velocities) < velocity_deadband, 0.0, velocities)
            self.plot_data['velocities'].append(velocities_filtered.copy())
        else:
            # If velocities not provided, store zeros
            self.plot_data['velocities'].append(np.zeros(12))
        
        # Store data
        self.plot_data['time'].append(current_time)
        self.plot_data['torques'].append(tau.copy())
        self.plot_data['gravity_torques'].append(tau_gravity.copy())
        self.plot_data['damping_torques'].append(tau_damping.copy())
        self.plot_data['friction_torques'].append(tau_friction.copy())
        
        # Limit data size
        if len(self.plot_data['time']) > self.plot_data['max_points']:
            self.plot_data['time'].pop(0)
            self.plot_data['torques'].pop(0)
            self.plot_data['gravity_torques'].pop(0)
            self.plot_data['damping_torques'].pop(0)
            self.plot_data['friction_torques'].pop(0)
            self.plot_data['velocities'].pop(0)
        
        # Update plot every 5 iterations (reduce update frequency for performance)
        # At 100 Hz publish rate, this means 20 Hz plot updates
        self.plot_update_counter += 1
        if self.plot_update_counter < 5:
            return
        self.plot_update_counter = 0
        
        # Convert to numpy arrays for plotting
        time_array = np.array(self.plot_data['time'])
        torques_array = np.array(self.plot_data['torques'])
        gravity_array = np.array(self.plot_data['gravity_torques'])
        damping_array = np.array(self.plot_data['damping_torques'])
        friction_array = np.array(self.plot_data['friction_torques'])
        velocities_array = np.array(self.plot_data['velocities'])
        
        # Update each joint's plot
        axes_flat = np.array(self.plot_axes).flatten()
        for plot_idx, (line_total, line_gravity, line_damping, line_friction, line_velocity, ax2, joint_idx) in enumerate(self.plot_lines):
            if joint_idx < 12:
                line_total.set_data(time_array, torques_array[:, joint_idx])
                line_gravity.set_data(time_array, gravity_array[:, joint_idx])
                line_damping.set_data(time_array, damping_array[:, joint_idx])
                line_friction.set_data(time_array, friction_array[:, joint_idx])
                line_velocity.set_data(time_array, velocities_array[:, joint_idx])
                
                # Auto-scale axes
                ax = axes_flat[plot_idx]
                ax.relim()
                ax.autoscale_view()
                ax2.relim()
                ax2.autoscale_view()
        
        # Update display (use draw_idle for better performance, non-blocking)
        try:
            # draw_idle() schedules a redraw but doesn't block
            # flush_events() processes pending GUI events without blocking
            self.plot_fig.canvas.draw_idle()
            # Only flush events occasionally to avoid blocking
            if len(self.plot_data['time']) % 20 == 0:  # Every 20 data points
                self.plot_fig.canvas.flush_events()
        except Exception as e:
            # If plotting fails, log but don't crash
            if not hasattr(self, '_plot_error_logged'):
                self.get_logger().warn(f"Plotting error (will continue without plotting): {e}")
                self._plot_error_logged = True
    
    def publish_torques(self):
        """Publish computed torques at the specified rate"""
        # Warn if no joint state data received yet
        if self.joint_positions is None or self.joint_velocities is None:
            if not hasattr(self, '_no_data_warning_logged'):
                self.get_logger().warn("⚠ Waiting for joint state data on topic 'gripper/joint_states'...")
                self.get_logger().warn("  Make sure one of these is running:")
                self.get_logger().warn("    1. Launch file: ros2 launch delto_3f_driver delto_3f_bringup.launch.py")
                self.get_logger().warn("    2. Custom script with direct modbus: ros2 run delto_3f_driver custom_gripper_script.py --custom --direct-modbus ...")
                self._no_data_warning_logged = True
            return
        
        if self.joint_positions is not None and self.joint_velocities is not None:
            try:
                # Use provided accelerations if available, otherwise assume zero
                qdd = self.joint_accelerations if self.joint_accelerations is not None else None
                
                # Compute torques using inverse dynamics (with components for plotting)
                result = self.compute_torques(
                    self.joint_positions,
                    self.joint_velocities,
                    qdd=qdd,
                    return_components=True
                )
                tau, tau_gravity, tau_damping, tau_friction = result
                
                # Update plot if enabled
                if self.enable_plotting:
                    if self.plot_start_time is None:
                        self.plot_start_time = time.time()
                    current_time = time.time() - self.plot_start_time
                    self._update_plot(current_time, tau, tau_gravity, tau_damping, tau_friction, 
                                     velocities=self.joint_velocities)
                
                # Publish torques
                msg = Float32MultiArray()
                msg.data = tau.tolist()
                self.torque_pub.publish(msg)
                
            except Exception as e:
                self.get_logger().error(f"Error computing torques: {e}")


def main(args=None):
    """Main function"""
    rclpy.init(args=args)
    
    node = PinocchioTorqueEstimator()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

