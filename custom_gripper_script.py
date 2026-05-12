#!/usr/bin/env python3
"""
Custom script template for DELTO 3F Gripper
This script connects to the same topics as the launch file (delto_3f_bringup.launch.py)
Add your custom code in the marked sections below.

Usage examples:
    # Run joint info reader
    ros2 run delto_3f_driver custom_gripper_script.py --get-joint-info
    
    # Run motor current reader
    ros2 run delto_3f_driver custom_gripper_script.py --get-currents
    
    # Run custom function
    ros2 run delto_3f_driver custom_gripper_script.py --custom
"""

import sys
import os
import argparse
import time
import math
import numpy as np
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

# Real-time optimizations
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("WARNING: psutil not available. CPU pinning disabled. Install with: pip install psutil")

# Real-time scheduling (Linux only)
try:
    import os
    RT_AVAILABLE = hasattr(os, 'sched_setscheduler')
except:
    RT_AVAILABLE = False

# Message types
from std_msgs.msg import Float32MultiArray, Int32, Bool, Int16MultiArray
from sensor_msgs.msg import JointState

# Direct Modbus access (bypass ROS2 for lower latency)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from delto_utility import delto_modbus_TCP as delto_TCP
    MODBUS_AVAILABLE = True
except ImportError:
    MODBUS_AVAILABLE = False
    print("WARNING: Direct Modbus access not available. Will use ROS2 pub/sub only.")

# Filtering
try:
    from scipy.signal import butter, lfilter, lfilter_zi
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("WARNING: scipy not available. Butterworth filtering disabled.")
    print("Install with: pip install scipy")

# Pinocchio for inline torque computation (for real-time performance)
try:
    import pinocchio
    PINOCCHIO_AVAILABLE = True
except ImportError:
    PINOCCHIO_AVAILABLE = False
    print("WARNING: pinocchio not available. Inline torque computation disabled.")
    print("Install with: pip install pin")

# ROS2 package utilities for finding URDF
try:
    from ament_index_python.packages import get_package_share_directory
    PACKAGE_UTILS_AVAILABLE = True
except ImportError:
    PACKAGE_UTILS_AVAILABLE = False

# Plotting
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend first to avoid display issues
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    # Try to set a better backend if display is available
    try:
        import tkinter
        matplotlib.use('TkAgg')  # Use TkAgg if available (better for interactive plots)
    except:
        pass
    MATPLOTLIB_AVAILABLE = True
except (ImportError, AttributeError, RuntimeError) as e:
    MATPLOTLIB_AVAILABLE = False
    print(f"WARNING: matplotlib not available. Plotting disabled.")
    print(f"Error: {e}")
    print("Install with: pip install matplotlib")
    print("If you have NumPy 2.x, you may need to downgrade: pip install 'numpy<2'")


class CustomGripperNode(Node):
    """Custom node for interacting with DELTO 3F Gripper"""
    
    def __init__(self):
        super().__init__('custom_gripper_node')
        
        # ============================================
        # QoS Profiles
        # ============================================
        qos_profile = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE
        )
        
        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST
        )
        
        # ============================================
        # Publishers (to control the gripper)
        # ============================================
        # Set target joint angles (12 values: F1M1, F1M2, F1M3, F1M4, F2M1, F2M2, F2M3, F2M4, F3M1, F3M2, F3M3, F3M4)
        self.target_joint_pub = self.create_publisher(
            Float32MultiArray, 'gripper/target_joint', qos_profile
        )
        
        # Simple open/close (True=close, False=open)
        self.grasp_pub = self.create_publisher(
            Bool, 'gripper/grasp', fast_qos
        )
        
        # Set grasp mode (0=free, 1=position, 2=force)
        self.grasp_mode_pub = self.create_publisher(
            Int32, 'gripper/grasp_mode', qos_profile
        )
        
        # Set grasp torque/force limit
        self.grasp_torque_pub = self.create_publisher(
            Int32, 'gripper/grasp_torque', qos_profile
        )
        
        # Fix/unfix joints (12 values: 0=free, 1=fixed)
        self.fixed_joint_pub = self.create_publisher(
            Int16MultiArray, 'gripper/fixed_joint', qos_profile
        )
        
        # ============================================
        # Subscribers (to read gripper state)
        # ============================================
        # Joint states (positions, velocities)
        self.joint_state_sub = self.create_subscription(
            JointState, 'gripper/joint_states', self.joint_state_callback, qos_profile
        )
        
        # Motor currents (12 values, proportional to torque)
        self.motor_current_sub = self.create_subscription(
            Float32MultiArray, 'gripper/status/motor_current', 
            self.motor_current_callback, qos_profile
        )
        
        # High force threshold
        self.high_force_sub = self.create_subscription(
            Int32, 'gripper/status/high_force', 
            self.high_force_callback, qos_profile
        )
        
        # Computed torques from Pinocchio (for comparison)
        self.pinocchio_torque_sub = self.create_subscription(
            Float32MultiArray, 'gripper/computed_torques',
            self.pinocchio_torque_callback, fast_qos
        )
        
        # Low force threshold
        self.low_force_sub = self.create_subscription(
            Int32, 'gripper/status/low_force', 
            self.low_force_callback, qos_profile
        )
        
        # ============================================
        # State variables (updated by callbacks)
        # ============================================
        self.joint_positions = None  # List of 12 joint positions (radians)
        self.joint_velocities = None  # List of 12 joint velocities (rad/s)
        self.motor_currents = None  # List of 12 motor currents (Amperes)
        self.pinocchio_torques = None  # Array of 12 Pinocchio-computed torques (Nm)
        self.pinocchio_torque_components = None  # Dict with all torque components for plotting
        self.pinocchio_torque_timestamp = None  # Timestamp when Pinocchio torques were received
        self.high_force = None  # High force threshold
        self.low_force = None  # Low force threshold
        
        # Timestamp tracking for latency measurement
        self.joint_state_timestamp = None  # Timestamp from JointState message header
        self.motor_current_timestamp = None  # Receive time for motor current (Float32MultiArray doesn't have header)
        self.joint_state_receive_time = None  # Time when JointState was received
        self.motor_current_receive_time = None  # Time when motor current was received
        
        # Wait for publishers to be ready
        time.sleep(0.5)
        
        self.get_logger().info("Custom gripper node initialized")
        self.get_logger().info("Ready to interact with DELTO 3F Gripper")
    

            # ===== Custom grip/release helpers =====
    def lerp(a, b, t):
        return a + (b - a) * t

    def now_positions_deg_from_state(joint_positions_rad):
        """Convert current joint_positions (rad) to degrees list[12]."""
        return [float(np.degrees(x)) for x in joint_positions_rad]

    def send_positions_deg(target_deg_12):
        """Send target positions expressed in degrees (length 12)."""
        if len(target_deg_12) != 12:
            print("ERROR: target must be 12 elements")
            return False

        if use_direct_modbus and modbus_client is not None:
            try:
                modbus_client.set_position([float(x) for x in target_deg_12])
                return True
            except Exception as e:
                print(f"✗ Failed to send Modbus set_position: {e}")
                return False
        else:
            # ROS2 topic expects radians
            target_rad_12 = [float(np.radians(x)) for x in target_deg_12]
            ok = self.set_joint_angles(target_rad_12)
            executor.spin_once(timeout_sec=0.001)
            return ok

    def interpolate_positions_deg(start_deg, end_deg, duration_s=2.0, hz=50):
        """
        Linear interpolation from start_deg -> end_deg over duration_s.
        start_deg/end_deg: list length 12 in degrees.
        """
        if len(start_deg) != 12 or len(end_deg) != 12:
            print("ERROR: start/end must be 12 elements")
            return

        steps = max(2, int(duration_s * hz))
        dt_local = duration_s / (steps - 1)

        for k in range(steps):
            if not running:
                return
            t = k / (steps - 1)
            cur = [lerp(start_deg[i], end_deg[i], t) for i in range(12)]
            send_positions_deg(cur)

            # Let callbacks + plotting keep running
            executor.spin_once(timeout_sec=0.0)
            time.sleep(dt_local)

    def build_custom_grip_targets():
        """
        Returns (zero_deg, grip_deg):
            - zero_deg: all zeros
            - grip_deg: M1,M2 fixed at 0 deg; M3,M4 go to +45 deg for each finger
        Joint ordering: [F1M1,F1M2,F1M3,F1M4, F2M1,...]
        """
        zero_deg = [0.0] * 12
        grip_deg = [0.0] * 12
        for finger in range(3):
            base = finger * 4
            # base+0 (M1) = 0
            # base+1 (M2) = 0
            grip_deg[base + 2] = 45.0  # M3
            grip_deg[base + 3] = 45.0  # M4
        return zero_deg, grip_deg


    # ============================================
    # Callback functions (called when data arrives)
    # ============================================
    
    def joint_state_callback(self, msg: JointState):
        """Called when joint state is published"""
        # Joint names: ['F1M1', 'F1M2', 'F1M3', 'F1M4', 'F2M1', 'F2M2', 'F2M3', 'F2M4', 
        #                'F3M1', 'F3M2', 'F3M3', 'F3M4']
        self.joint_positions = list(msg.position)
        self.joint_velocities = list(msg.velocity) if msg.velocity else None
        
        # Track timestamp for latency measurement
        if msg.header.stamp:
            # Convert ROS2 timestamp to seconds
            msg_time_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            # Get current ROS time when we received the message (for accurate latency)
            # Use the callback's receive time, not when we process it later
            callback_receive_time = self.get_clock().now()
            callback_receive_time_sec = callback_receive_time.nanoseconds / 1e9
            # Store both for latency calculation
            self.joint_state_timestamp = msg_time_sec  # When message was published
            self.joint_state_receive_time = callback_receive_time_sec  # ROS time when callback was called
            
            # Note: The actual latency might be lower than measured if there's clock drift
            # or if the driver's clock is slightly ahead. 100ms is suspiciously high for local ROS2.
        
        # ============================================
        # ADD YOUR CODE HERE
        # ============================================
        # Example: print joint positions
        # self.get_logger().info(f"Joint positions: {self.joint_positions}")
        pass
    
    def motor_current_callback(self, msg: Float32MultiArray):
        """Called when motor currents are published"""
        self.motor_currents = list(msg.data)
        
        # Track receive time for latency measurement
        # Note: Float32MultiArray doesn't have a header with timestamp,
        # so we can only measure when we received it (using ROS time for consistency)
        current_ros_time = self.get_clock().now()
        self.motor_current_receive_time = current_ros_time.nanoseconds / 1e9
        
        # ============================================
        # ADD YOUR CODE HERE
        # ============================================
        # Example: print motor currents
        # self.get_logger().info(f"Motor currents: {self.motor_currents}")
        pass
    
    def pinocchio_torque_callback(self, msg: Float32MultiArray):
        """Callback for Pinocchio-computed torque messages"""
        if len(msg.data) >= 12:
            self.pinocchio_torques = np.array(msg.data[:12])
            self.pinocchio_torque_timestamp = self.get_clock().now()
    
    def high_force_callback(self, msg: Int32):
        """Called when high force threshold is published"""
        self.high_force = msg.data
        # ============================================
        # ADD YOUR CODE HERE
        # ============================================
        pass
    
    def low_force_callback(self, msg: Int32):
        """Called when low force threshold is published"""
        self.low_force = msg.data
        # ============================================
        # ADD YOUR CODE HERE
        # ============================================
        pass
    
    # ============================================
    # Control functions (publish commands)
    # ============================================
    
    def set_joint_angles(self, angles):
        """Set target joint angles (12 values in radians)"""
        if len(angles) != 12:
            self.get_logger().error(f"Expected 12 joint angles, got {len(angles)}")
            return False
        
        msg = Float32MultiArray()
        msg.data = [float(a) for a in angles]
        self.target_joint_pub.publish(msg)
        self.get_logger().info(f"Set joint angles: {angles}")
        return True
    
    def set_grasp(self, close: bool):
        """Open (False) or close (True) the gripper"""
        msg = Bool()
        msg.data = close
        self.grasp_pub.publish(msg)
        self.get_logger().info(f"Grasp: {'close' if close else 'open'}")
        return True
    
    def set_grasp_mode(self, mode: int):
        """Set grasp mode: 0=free, 1=position, 2=force"""
        msg = Int32()
        msg.data = mode
        self.grasp_mode_pub.publish(msg)
        self.get_logger().info(f"Set grasp mode: {mode}")
        return True
    
    def set_grasp_torque(self, torque: int):
        """Set grasp torque/force limit"""
        msg = Int32()
        msg.data = torque
        self.grasp_torque_pub.publish(msg)
        self.get_logger().info(f"Set grasp torque: {torque}")
        return True
    
    def set_fixed_joints(self, fixed_state):
        """Fix/unfix joints (12 values: 0=free, 1=fixed)"""
        if len(fixed_state) != 12:
            self.get_logger().error(f"Expected 12 values, got {len(fixed_state)}")
            return False
        
        msg = Int16MultiArray()
        msg.data = [int(x) for x in fixed_state]
        self.fixed_joint_pub.publish(msg)
        self.get_logger().info(f"Set fixed joints: {fixed_state}")
        return True
    
    # ============================================
    # Custom functions (add your code here)
    # ============================================
    
    def get_joint_info(self):
        """Get and display joint information"""
        print("\n=== Getting Joint Information ===")
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        
        try:
            # Wait for data to arrive
            print("Waiting for joint state data...")
            for _ in range(50):  # Wait up to 5 seconds
                executor.spin_once(timeout_sec=0.1)
                if self.joint_positions is not None:
                    break
                time.sleep(0.1)
            
            if self.joint_positions is not None:
                joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                              'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                              'F3M1', 'F3M2', 'F3M3', 'F3M4']
                print(f"\nJoint Positions (radians):")
                for i, (name, pos) in enumerate(zip(joint_names, self.joint_positions)):
                    print(f"  {name}: {pos:.4f} rad ({pos * 180 / 3.14159:.2f} deg)")
                
                if self.joint_velocities is not None:
                    print(f"\nJoint Velocities (rad/s):")
                    for i, (name, vel) in enumerate(zip(joint_names, self.joint_velocities)):
                        print(f"  {name}: {vel:.4f} rad/s")
            else:
                print("ERROR: No joint state data received")
        finally:
            executor.shutdown()
    
    def get_motor_currents(self):
        """Get and display motor current information"""
        print("\n=== Getting Motor Current Information ===")
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        
        try:
            # Wait for data to arrive
            print("Waiting for motor current data...")
            for _ in range(50):  # Wait up to 5 seconds
                executor.spin_once(timeout_sec=0.1)
                if self.motor_currents is not None:
                    break
                time.sleep(0.1)
            
            if self.motor_currents is not None:
                motor_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                              'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                              'F3M1', 'F3M2', 'F3M3', 'F3M4']
                print(f"\nMotor Currents (Amperes):")
                for name, current in zip(motor_names, self.motor_currents):
                    print(f"  {name}: {current:.4f} A")
            else:
                print("ERROR: No motor current data received")
        finally:
            executor.shutdown()
    
    def compare_torques(self, duration=None, use_direct_modbus=False, modbus_ip="169.254.186.72", modbus_port=10000, modbus_slave_id=1, finger=None):
        """Compare torques computed from current vs Pinocchio
        
        Args:
            duration: How long to collect data (seconds). If None, runs indefinitely with rolling history.
            use_direct_modbus: If True, read directly from Modbus instead of ROS2 topics
            modbus_ip: IP address for direct Modbus connection
            modbus_port: Port for direct Modbus connection
            modbus_slave_id: Slave ID for Modbus connection
            finger: Which finger to plot (1, 2, or 3). If None, plots all 12 joints.
        """
        print("\n=== Torque Comparison: Current vs Pinocchio ===")
        if duration is None:
            print("Running continuously with 10-second rolling history (Ctrl+C to stop)...")
        else:
            print(f"Collecting data for {duration:.1f} seconds...")
        
        # Rolling history window (10 seconds)
        history_window = 10.0
        
        # Publisher for joint states (needed for Pinocchio estimator when using direct Modbus)
        joint_state_pub = None
        if use_direct_modbus:
            print("Using direct Modbus connection (no launch file needed)")
            joint_state_pub = self.create_publisher(
                JointState, 'gripper/joint_states', 
                QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=1, history=QoSHistoryPolicy.KEEP_LAST)
            )
        else:
            print("Using ROS2 topics (launch file must be running)")
            print("Make sure pinocchio_torque_estimator node is running!")
            print("(ros2 run delto_3f_driver pinocchio_torque_estimator.py)")
        
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        
        # Torque constant (Nm/A)
        Kt = 0.98
        
        # Data storage
        time_data = []
        torque_from_current_data = []  # List of arrays (12 joints)
        torque_from_pinocchio_data = []  # List of arrays (12 joints)
        all_joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                          'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                          'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        # Select which joints to plot
        if finger is not None and 1 <= finger <= 3:
            # Plot only one finger (4 joints)
            joint_indices = list(range((finger-1)*4, finger*4))
            joint_names = [all_joint_names[i] for i in joint_indices]
            print(f"Plotting only finger {finger}: {joint_names}")
        else:
            # Plot all 12 joints
            joint_indices = list(range(12))
            joint_names = all_joint_names
            print(f"Plotting all 12 joints")
        
        # Direct Modbus setup
        modbus_client = None
        if use_direct_modbus:
            if not MODBUS_AVAILABLE:
                print("ERROR: Direct Modbus not available. Install delto_utility package.")
                return
            
            modbus_client = delto_TCP.Communication()
            print(f"Connecting to Modbus at {modbus_ip}:{modbus_port} (slave ID: {modbus_slave_id})...")
            if not modbus_client.connect(modbus_ip, modbus_port, modbus_slave_id):
                print("ERROR: Failed to connect to Modbus")
                return
            print("✓ Connected to Modbus")
            
            # Also need to start Pinocchio estimator if using direct Modbus
            print("NOTE: You still need to run pinocchio_torque_estimator.py in another terminal")
            print("(ros2 run delto_3f_driver pinocchio_torque_estimator.py)")
            time.sleep(1.0)  # Give time for Pinocchio estimator to start
        
        start_time = time.time()
        last_print_time = start_time
        dt = 0.05  # 20 Hz for direct Modbus reads
        
        # For velocity computation when using direct Modbus
        prev_positions = None
        prev_time = None
        
        # Setup real-time plotting
        fig = None
        axes = None
        plot_lines = None
        plot_update_interval = 1  # Update plot every N samples
        plot_iteration = 0
        
        if MATPLOTLIB_AVAILABLE:
            plt.ion()  # Turn on interactive mode
            
            # Determine subplot layout based on number of joints
            n_joints = len(joint_names)
            if n_joints == 4:
                # One finger: 2x2 grid
                fig, axes = plt.subplots(2, 2, figsize=(12, 8))
                axes_flat = axes.flatten()
            elif n_joints == 12:
                # All joints: 3x4 grid
                fig, axes = plt.subplots(3, 4, figsize=(16, 12))
                axes_flat = axes.flatten()
            else:
                # Fallback: single column
                fig, axes = plt.subplots(n_joints, 1, figsize=(10, 2*n_joints))
                axes_flat = axes if n_joints > 1 else [axes]
            
            fig.suptitle('Real-time Torque Comparison: Current (Kt*I) vs Pinocchio', fontsize=14, fontweight='bold')
            
            # Initialize plot lines for each joint
            # TEMPORARY: Plot only Pinocchio to check scale
            plot_pinocchio_only = False
            plot_lines = []
            for i, joint_name in enumerate(joint_names):
                ax = axes_flat[i]
                if plot_pinocchio_only:
                    # Only plot Pinocchio torques
                    line_pinocchio, = ax.plot([], [], 'r-', label='From Pinocchio', linewidth=2.0, alpha=0.8)
                    plot_lines.append((None, line_pinocchio, None))
                else:
                    # Plot all three: current, pinocchio, and difference
                    line_current, = ax.plot([], [], 'b-', label=f'From Current (Kt={Kt} Nm/A)', linewidth=1.5, alpha=0.7)
                    line_pinocchio, = ax.plot([], [], 'r--', label='From Pinocchio', linewidth=1.5, alpha=0.7)
                    line_diff, = ax.plot([], [], 'g:', label='Difference', linewidth=1.0, alpha=0.5)
                    plot_lines.append((line_current, line_pinocchio, line_diff))
                
                ax.set_title(f'{joint_name}')
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Torque (Nm)')
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show(block=False)
            # Force the window to appear immediately
            fig.canvas.draw()
            fig.canvas.flush_events()
            time.sleep(0.1)  # Small delay to ensure window appears
            print("✓ Real-time plot window opened")
        
        try:
            # Run indefinitely if duration is None, otherwise run for specified duration
            while duration is None or (time.time() - start_time < duration):
                if use_direct_modbus and modbus_client is not None:
                    # Read directly from Modbus
                    try:
                        # Read joint positions (in degrees, convert to radians)
                        positions_deg = modbus_client.get_position()
                        positions_rad = [math.radians(p) for p in positions_deg]
                        
                        # Read motor currents
                        currents = modbus_client.get_electric_current()
                        
                        # Update internal state
                        self.joint_positions = positions_rad
                        self.motor_currents = currents
                        
                        # Compute velocities from position differences
                        current_time = time.time()
                        velocities = [0.0] * 12
                        if prev_positions is not None and prev_time is not None:
                            dt_vel = current_time - prev_time
                            if dt_vel > 0:
                                for i in range(12):
                                    velocities[i] = (positions_rad[i] - prev_positions[i]) / dt_vel
                        
                        # Store for next iteration
                        prev_positions = positions_rad.copy()
                        prev_time = current_time
                        
                        # Publish joint states for Pinocchio estimator
                        if joint_state_pub is not None:
                            joint_state_msg = JointState()
                            joint_state_msg.header.stamp = self.get_clock().now().to_msg()
                            joint_state_msg.name = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                                                   'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                                                   'F3M1', 'F3M2', 'F3M3', 'F3M4']
                            joint_state_msg.position = positions_rad
                            joint_state_msg.velocity = velocities  # Computed from position differences
                            joint_state_pub.publish(joint_state_msg)
                        
                        # Small delay to allow Pinocchio estimator to process
                        executor.spin_once(timeout_sec=0.001)
                        
                    except Exception as e:
                        print(f"ERROR reading from Modbus: {e}")
                        time.sleep(0.1)
                        continue
                else:
                    # Use ROS2 topics
                    executor.spin_once(timeout_sec=0.01)
                
                # Check if we have both current and Pinocchio torque data
                if self.motor_currents is not None and self.pinocchio_torques is not None:
                    current_time = time.time() - start_time
                    
                    # Compute torque from current
                    torque_from_current = np.array(self.motor_currents) * Kt
                    
                    # Store data
                    time_data.append(current_time)
                    torque_from_current_data.append(torque_from_current.copy())
                    torque_from_pinocchio_data.append(self.pinocchio_torques.copy())
                    
                    # Update plot in real-time
                    if MATPLOTLIB_AVAILABLE and fig is not None and len(time_data) > 1:
                        plot_iteration += 1
                        if plot_iteration >= plot_update_interval:
                            plot_iteration = 0
                            
                            # Filter data to last 10 seconds (rolling window)
                            time_array = np.array(time_data)
                            torque_from_current_array = np.array(torque_from_current_data)
                            torque_from_pinocchio_array = np.array(torque_from_pinocchio_data)
                            
                            # Get indices for last 10 seconds
                            if duration is None:
                                # Rolling window: keep only last 10 seconds
                                cutoff_time = current_time - history_window
                                mask = time_array >= cutoff_time
                                time_window = time_array[mask]
                                torque_from_current_window = torque_from_current_array[mask, :]
                                torque_from_pinocchio_window = torque_from_pinocchio_array[mask, :]
                                
                                # Also trim the stored data to prevent memory growth
                                if len(time_data) > 1000:  # Keep reasonable buffer
                                    # Keep last 500 samples
                                    keep_samples = 500
                                    time_data = time_data[-keep_samples:]
                                    torque_from_current_data = torque_from_current_data[-keep_samples:]
                                    torque_from_pinocchio_data = torque_from_pinocchio_data[-keep_samples:]
                            else:
                                # Use all data if duration is specified
                                time_window = time_array
                                torque_from_current_window = torque_from_current_array
                                torque_from_pinocchio_window = torque_from_pinocchio_array
                            
                            # Update each joint's plot (only for selected joints)
                            for plot_idx, joint_idx in enumerate(joint_indices):
                                if plot_idx < len(plot_lines):
                                    line_current, line_pinocchio, line_diff = plot_lines[plot_idx]
                                    
                                    # Update Pinocchio data (always)
                                    line_pinocchio.set_data(time_window, torque_from_pinocchio_window[:, joint_idx])
                                    
                                    # Update current and difference only if not pinocchio-only mode
                                    if line_current is not None:
                                        line_current.set_data(time_window, torque_from_current_window[:, joint_idx])
                                    if line_diff is not None:
                                        diff = torque_from_current_window[:, joint_idx] - torque_from_pinocchio_window[:, joint_idx]
                                        line_diff.set_data(time_window, diff)
                                    
                                    # Auto-scale axes
                                    ax = axes_flat[plot_idx]
                                    ax.relim()
                                    ax.autoscale_view()
                            
                            # Update display
                            fig.canvas.draw_idle()
                            fig.canvas.flush_events()
                    
                    # Print status every second
                    if current_time - last_print_time >= 1.0:
                        if duration is None:
                            print(f"  Running... {current_time:.1f}s elapsed (samples: {len(time_data)}, showing last {history_window}s)")
                        else:
                            print(f"  Collecting... {current_time:.1f}s / {duration:.1f}s (samples: {len(time_data)})")
                        last_print_time = current_time
                else:
                    # Wait a bit for data to arrive (only show message once per second)
                    current_time = time.time() - start_time
                    if current_time - last_print_time >= 1.0:
                        if self.motor_currents is None:
                            print("  Waiting for motor current data...")
                        if self.pinocchio_torques is None:
                            print("  Waiting for Pinocchio torque data...")
                        last_print_time = current_time
                    if not use_direct_modbus:
                        time.sleep(0.1)
                    else:
                        time.sleep(dt)
            
            print(f"\n✓ Data collection complete: {len(time_data)} samples")
            
            if len(time_data) == 0:
                print("ERROR: No data collected. Make sure:")
                print("  1. The gripper driver is running (launch file)")
                if use_direct_modbus:
                    print("  2. The pinocchio_torque_estimator node is running")
                else:
                    print("  1. The gripper driver is running (launch file)")
                    print("  2. The pinocchio_torque_estimator node is running")
                return
            
            # Convert to numpy arrays for easier analysis
            torque_from_current_array = np.array(torque_from_current_data)  # Shape: (n_samples, 12)
            torque_from_pinocchio_array = np.array(torque_from_pinocchio_data)  # Shape: (n_samples, 12)
            time_array = np.array(time_data)
            
            # Compute statistics
            print("\n=== Torque Comparison Statistics ===")
            print(f"{'Joint':<8} {'From Current (Nm)':<20} {'From Pinocchio (Nm)':<20} {'Difference (Nm)':<20} {'Error (%)':<15} {'Ratio':<10}")
            print("-" * 105)
            
            mean_diff = []
            max_diff = []
            rms_diff = []
            
            for plot_idx, joint_idx in enumerate(joint_indices):
                joint_name = joint_names[plot_idx]
                current_torques = torque_from_current_array[:, joint_idx]
                pinocchio_torques = torque_from_pinocchio_array[:, joint_idx]
                
                # Compute differences
                differences = current_torques - pinocchio_torques
                mean_diff_val = np.mean(differences)
                max_diff_val = np.max(np.abs(differences))
                rms_diff_val = np.sqrt(np.mean(differences**2))
                
                mean_diff.append(mean_diff_val)
                max_diff.append(max_diff_val)
                rms_diff.append(rms_diff_val)
                
                # Mean values
                mean_current = np.mean(current_torques)
                mean_pinocchio = np.mean(pinocchio_torques)
                
                # Error percentage (relative to mean Pinocchio torque, or absolute if Pinocchio is near zero)
                if abs(mean_pinocchio) > 0.01:
                    error_pct = (mean_diff_val / abs(mean_pinocchio)) * 100
                else:
                    error_pct = mean_diff_val * 100  # Use absolute error scaled
                
                # Compute ratio (current / pinocchio) to see scale difference
                if abs(mean_pinocchio) > 0.001:
                    ratio = mean_current / mean_pinocchio if mean_pinocchio != 0 else 0.0
                else:
                    ratio = 0.0
                
                print(f"{joint_name:<8} {mean_current:>8.4f} ± {np.std(current_torques):>6.4f}  "
                      f"{mean_pinocchio:>8.4f} ± {np.std(pinocchio_torques):>6.4f}  "
                      f"{mean_diff_val:>8.4f} (RMS: {rms_diff_val:>6.4f})  "
                      f"{error_pct:>6.2f}%  {ratio:>6.2f}x")
            
            print("-" * 105)
            
            # Compute overall ratio statistics
            ratios = []
            for i in range(12):
                mean_p = np.mean(torque_from_pinocchio_array[:, i])
                mean_c = np.mean(torque_from_current_array[:, i])
                if abs(mean_p) > 0.001:
                    ratios.append(mean_c / mean_p)
            
            if ratios:
                mean_ratio = np.mean(ratios)
                print(f"{'Overall':<8} {'-':<20} {'-':<20} "
                      f"{np.mean(mean_diff):>8.4f} (RMS: {np.sqrt(np.mean([d**2 for d in mean_diff])):>6.4f})  "
                      f"{'-':<15} {mean_ratio:>6.2f}x")
                print(f"\n⚠ Scale Analysis:")
                print(f"  Current torques are {mean_ratio:.2f}x larger than Pinocchio torques on average")
                print(f"  This suggests:")
                if mean_ratio > 5:
                    print(f"    - Likely a gear ratio issue (try: --ros-args -p gear_ratio:={mean_ratio:.1f})")
                elif mean_ratio > 2:
                    print(f"    - Possible gear ratio or significant friction/control effort")
                else:
                    print(f"    - May be friction, control effort, or model inaccuracies")
                print(f"  Note: Pinocchio computes joint torques. If motors have gearboxes,")
                print(f"        joint torques need to be multiplied by gear ratio to get motor torques.")
            
            # Update final plot with statistics in titles (plots already exist from real-time updates)
            if MATPLOTLIB_AVAILABLE and fig is not None:
                print("\n=== Updating plots with final statistics ===")
                
                # Update titles with RMS differences
                for i, joint_name in enumerate(joint_names):
                    ax = axes_flat[i]
                    ax.set_title(f'{joint_name} (RMS diff: {rms_diff[i]:.4f} Nm)')
                
                # Final update
                fig.canvas.draw()
                plt.ioff()  # Turn off interactive mode
                plt.show(block=True)
                
                print("✓ Final plots displayed. Close the plot window to continue.")
            else:
                if not MATPLOTLIB_AVAILABLE:
                    print("\n(WARNING: matplotlib not available. Install with: pip install matplotlib)")
            
        finally:
            executor.shutdown()
            if modbus_client is not None:
                try:
                    modbus_client.disconnect()
                except:
                    pass
            # If running continuously and plot exists, keep it open
            if MATPLOTLIB_AVAILABLE and fig is not None:
                if duration is None:
                    # Continuous mode - keep plot open
                    plt.ioff()  # Turn off interactive mode
                    print("\nPlot window will remain open. Close it to exit.")
                    plt.show(block=True)  # Keep plot open
                else:
                    # Duration specified - just turn off interactive mode
                    plt.ioff()
    
    def custom_function(self, joint_index=0, use_direct_modbus=False, modbus_ip="169.254.186.72", modbus_port=10000, modbus_slave_id=1, 
                       cpu_affinity=None, realtime_priority=None, torque_threshold=None, monitor_all_joints=False, 
                       torque_change_threshold=None, residual_change_threshold=None, finger1_open_angles=None):
        # Hardcoded finger 1 open position: [F1M1, F1M2, F1M3, F1M4] in degrees
        if finger1_open_angles is None:
            finger1_open_angles = [0.0, 0.0, 45.0, 0.0]
        """Your custom function - compute velocities and accelerations from positions
        
        Args:
            joint_index: Index of joint to plot (0-11). Default: 0 (F1M1)
                        0=F1M1, 1=F1M2, 2=F1M3, 3=F1M4,
                        4=F2M1, 5=F2M2, 6=F2M3, 7=F2M4,
                        8=F3M1, 9=F3M2, 10=F3M3, 11=F3M4
            use_direct_modbus: If True, read directly from Modbus (bypasses ROS2)
            modbus_ip: IP address for direct Modbus connection
            modbus_port: Port for direct Modbus connection
            modbus_slave_id: Slave ID for Modbus connection
            cpu_affinity: List of CPU cores to pin process to (e.g., [3, 4])
            realtime_priority: Real-time scheduling priority (1-99, requires root)
            torque_threshold: If set, auto-open gripper when torque exceeds this absolute value (Nm). None = disabled
            monitor_all_joints: If True, check all joints for threshold. If False, only check joint_index
            torque_change_threshold: If set, auto-open gripper when torque change exceeds this value (Nm). None = disabled
                                    Takes precedence over torque_threshold if both are set
            residual_change_threshold: If set, auto-open gripper when residual (measured - Pinocchio) change exceeds this value (Nm).
                                       Takes precedence over torque_change_threshold. Requires pinocchio_torque_estimator node.
            finger1_open_angles: List of 4 angles (in degrees) for finger 1 open position [F1M1, F1M2, F1M3, F1M4].
                                 If None, uses standard grasp(False) command. If provided, "open" command sets only finger 1 to these angles.
        """
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                      'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        if joint_index < 0 or joint_index >= 12:
            print(f"ERROR: Joint index must be 0-11, got {joint_index}")
            return
        
        print("\n=== Running Custom Function ===")
        print("Computing joint velocities and accelerations from position derivatives")
        if SCIPY_AVAILABLE:
            print("Butterworth filter enabled for velocities, accelerations, and currents")
        if not MATPLOTLIB_AVAILABLE:
            print("WARNING: matplotlib not available. Falling back to text output.")
        print(f"Plotting joint: {joint_names[joint_index]} (index {joint_index})")
        
        # Auto-open configuration
        # Prefer residual change > torque change > absolute threshold
        use_residual_change = residual_change_threshold is not None
        use_torque_change = torque_change_threshold is not None and not use_residual_change
        use_torque_absolute = torque_threshold is not None and not use_torque_change and not use_residual_change
        auto_open_enabled = use_residual_change or use_torque_change or use_torque_absolute
        auto_open_triggered = False
        
        # Store previous torque and residual values for change detection
        torque_prev = None
        residual_prev = None
        
        # Stabilization period for change detection (to avoid false triggers from initial transients)
        stabilization_time = 1.0  # seconds to wait before starting change detection
        stabilization_start_time = None
        stabilization_complete = False
        
        if auto_open_enabled:
            if use_residual_change:
                print(f"⚠ Auto-open enabled: Will open gripper if {joint_names[joint_index]} residual (measured - Pinocchio) CHANGE exceeds {residual_change_threshold:.4f} Nm")
                print(f"   Requires pinocchio_torque_estimator node to be running")
                print(f"   Stabilization period: {stabilization_time:.1f} seconds before change detection starts")
            elif use_torque_change:
                if monitor_all_joints:
                    print(f"⚠ Auto-open enabled: Will open gripper if ANY joint torque CHANGE exceeds {torque_change_threshold:.4f} Nm")
                else:
                    print(f"⚠ Auto-open enabled: Will open gripper if {joint_names[joint_index]} torque CHANGE exceeds {torque_change_threshold:.4f} Nm")
                print(f"   Stabilization period: {stabilization_time:.1f} seconds before change detection starts")
            else:
                if monitor_all_joints:
                    print(f"⚠ Auto-open enabled: Will open gripper if ANY joint torque exceeds {torque_threshold:.4f} Nm")
                else:
                    print(f"⚠ Auto-open enabled: Will open gripper if {joint_names[joint_index]} torque exceeds {torque_threshold:.4f} Nm")
        
        # Apply real-time optimizations
        if PSUTIL_AVAILABLE:
            process = psutil.Process()
            # Set CPU affinity (pin to specific cores)
            if cpu_affinity is not None:
                try:
                    process.cpu_affinity(cpu_affinity)
                    print(f"✓ CPU affinity set to cores: {cpu_affinity}")
                except Exception as e:
                    print(f"✗ Failed to set CPU affinity: {e}")
            else:
                # Use last core by default (often less loaded)
                try:
                    num_cores = psutil.cpu_count()
                    process.cpu_affinity([num_cores - 1])
                    print(f"✓ CPU affinity set to core {num_cores - 1} (auto-selected)")
                except Exception as e:
                    print(f"✗ Failed to set CPU affinity: {e}")
            
            # Set process priority (nice value)
            try:
                process.nice(-10)  # Higher priority (requires sudo for values < 0)
                print("✓ Process priority increased (nice=-10)")
            except PermissionError:
                print("⚠ Could not set high priority (requires sudo). Running with normal priority.")
            except Exception as e:
                print(f"✗ Failed to set priority: {e}")
        
        # Set real-time scheduling (requires root)
        if RT_AVAILABLE and realtime_priority is not None:
            try:
                # Set SCHED_FIFO with priority (1-99, higher = more priority)
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(realtime_priority))
                print(f"✓ Real-time scheduling enabled (SCHED_FIFO, priority={realtime_priority})")
            except PermissionError:
                print("⚠ Could not set real-time scheduling (requires root/sudo)")
                print("   Run with: sudo -E ros2 run delto_3f_driver custom_gripper_script.py ...")
            except Exception as e:
                print(f"✗ Failed to set real-time scheduling: {e}")
        
        # Setup direct Modbus connection if requested
        modbus_client = None
        if use_direct_modbus:
            if not MODBUS_AVAILABLE:
                print("ERROR: Direct Modbus not available. Falling back to ROS2 pub/sub.")
                use_direct_modbus = False
            else:
                print(f"\n=== Using Direct Modbus (bypassing ROS2 for lower latency) ===")
                print(f"Connecting to {modbus_ip}:{modbus_port} (slave ID: {modbus_slave_id})")
                modbus_client = delto_TCP.Communication()
                if modbus_client.connect(modbus_ip, modbus_port, modbus_slave_id):
                    print("✓ Modbus connection established")
                    # Close gripper at startup (since launch file isn't running)
                    print("\n=== Closing gripper via Modbus ===")
                    try:
                        # Set grasp mode to position mode (mode 1) and close
                        modbus_client.grasp_mode(1)  # Mode 1 = position mode, also closes gripper
                        print("✓ Gripper closed (grasp mode set to position)")
                        time.sleep(0.5)  # Give gripper time to start closing
                    except Exception as e:
                        print(f"✗ Failed to close gripper: {e}")
                else:
                    print("✗ Failed to connect to Modbus. Falling back to ROS2 pub/sub.")
                    use_direct_modbus = False
                    modbus_client = None
        
        # Initialize Pinocchio for inline computation (best real-time performance)
        pinocchio_model = None
        pinocchio_data = None
        pinocchio_joint_mapping = None
        use_inline_pinocchio = False
        
        if use_residual_change and PINOCCHIO_AVAILABLE and use_direct_modbus:
            # Load Pinocchio model for inline computation (eliminates ROS2 pub/sub latency)
            print("\n=== Initializing Pinocchio for inline torque computation ===")
            try:
                # Find URDF path
                urdf_path = None
                if PACKAGE_UTILS_AVAILABLE:
                    try:
                        delto_desc_pkg = get_package_share_directory('delto_description')
                        urdf_path = os.path.join(delto_desc_pkg, 'urdf', 'delto_gripper_3f.urdf')
                        if not os.path.exists(urdf_path):
                            delto_driver_pkg = get_package_share_directory('delto_3f_driver')
                            urdf_path = os.path.join(delto_driver_pkg, 'urdf', 'delto_3f_driver.xacro')
                    except:
                        pass
                
                if not urdf_path or not os.path.exists(urdf_path):
                    urdf_path = '/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf'
                
                if os.path.exists(urdf_path):
                    pinocchio_model = pinocchio.buildModelFromUrdf(urdf_path)
                    pinocchio_data = pinocchio_model.createData()
                    
                    pinocchio_model.gravity.linear = np.array([0., 0., -9.81])
                    
                    # Build joint mapping
                    expected_joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                                          'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                                          'F3M1', 'F3M2', 'F3M3', 'F3M4']
                    pinocchio_joint_mapping = {}
                    for gripper_idx, joint_name in enumerate(expected_joint_names):
                        for model_idx, model_name in enumerate(pinocchio_model.names):
                            if model_name == joint_name:
                                pinocchio_joint_mapping[gripper_idx] = model_idx
                                break
                    
                    use_inline_pinocchio = True
                    print(f"✓ Pinocchio model loaded: {pinocchio_model.nq} DOF, {pinocchio_model.nv} joints")
                    print(f"  Using inline computation for synchronized timestamps and best real-time performance")
                else:
                    print(f"⚠ URDF not found at {urdf_path}, falling back to ROS2 Pinocchio node")
            except Exception as e:
                print(f"⚠ Failed to initialize Pinocchio: {e}")
                print("  Falling back to ROS2 Pinocchio node (may have latency)")
        
        # Always create executor (needed for Pinocchio torques if not using inline computation)
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        
        # Publisher for joint states (only needed if NOT using inline Pinocchio)
        joint_state_pub = None
        if use_direct_modbus and not use_inline_pinocchio:
            print("\n=== Using Direct Modbus (bypassing ROS2 for lower latency) ===")
            print("Note: Still using ROS2 executor to receive Pinocchio torques")
            print("Publishing joint states to Pinocchio estimator...")
            joint_state_pub = self.create_publisher(
                JointState, 'gripper/joint_states', 
                QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=1, history=QoSHistoryPolicy.KEEP_LAST)
            )
        elif use_direct_modbus and use_inline_pinocchio:
            print("\n=== Using Direct Modbus with inline Pinocchio computation ===")
            print("  ✓ Synchronized timestamps, zero ROS2 pub/sub latency")
        else:
            print("\n=== Using ROS2 pub/sub (may have ~100ms latency) ===")
        
        print("Press Ctrl+C to stop\n")
        
        # Helper function to convert degrees to radians
        def deg2rad(deg):
            return deg * np.pi / 180.0
        
        # Helper function to compute Pinocchio torques inline (for synchronized timestamps)
        def compute_pinocchio_torque_inline(q, qd, qdd=None, damping_coeff=1.1, friction_coeff=1.1, velocity_deadband=0.001, torque_scale=1.0):
            """Compute Pinocchio torques inline for synchronized timestamps
            
            Args:
                torque_scale: Scaling factor to multiply computed torques (default: 1.0)
            """
            if not use_inline_pinocchio or pinocchio_model is None:
                return None
            
            if qdd is None:
                qdd = np.zeros(12)
            
            # Map gripper joints to Pinocchio model
            q_full = pinocchio.neutral(pinocchio_model)
            qd_full = np.zeros(pinocchio_model.nv)
            qdd_full = np.zeros(pinocchio_model.nv)
            gripper_to_vidx = {}
            
            # Debug: track if positions are being set
            positions_set = False
            for gripper_idx in range(12):
                if gripper_idx in pinocchio_joint_mapping:
                    model_idx = pinocchio_joint_mapping[gripper_idx]
                    if model_idx < len(pinocchio_model.joints):
                        joint = pinocchio_model.joints[model_idx]
                        if hasattr(joint, 'idx_q') and hasattr(joint, 'idx_v'):
                            q_idx = joint.idx_q
                            v_idx = joint.idx_v
                            if q_idx < pinocchio_model.nq:
                                q_full[q_idx] = q[gripper_idx]
                                positions_set = True
                            if v_idx < pinocchio_model.nv:
                                qd_full[v_idx] = qd[gripper_idx]
                                qdd_full[v_idx] = qdd[gripper_idx]
                                gripper_to_vidx[gripper_idx] = v_idx
            
            if not positions_set:
                # Warning: no positions were set - this would cause constant torques
                print(f"WARNING: No joint positions were set in Pinocchio model!")
                print(f"  Joint positions received: {q[:3]}... (showing first 3)")
                print(f"  Joint mapping: {pinocchio_joint_mapping}")
            
            # Compute inverse dynamics components separately for detailed analysis
            # RNEA computes: tau = M(q)qdd + C(q,qd)qd + g(q)
            # where: M = mass matrix, C = Coriolis/centrifugal, g = gravity
            
            # Step 1: Compute gravity-only torques (g(q))
            # IMPORTANT: Update Pinocchio's internal state before computing torques
            # This ensures forward kinematics are computed with the current configuration
            pinocchio.forwardKinematics(pinocchio_model, pinocchio_data, q_full, qd_full, qdd_full)
            
            qd_zero = np.zeros(pinocchio_model.nv)
            qdd_zero = np.zeros(pinocchio_model.nv)
            tau_gravity_full = pinocchio.rnea(pinocchio_model, pinocchio_data, q_full, qd_zero, qdd_zero)
            
            # Step 2: Compute Coriolis/centrifugal torques (C(q,qd)qd)
            # This is: tau_full - tau_gravity when qdd=0
            tau_coriolis_full = pinocchio.rnea(pinocchio_model, pinocchio_data, q_full, qd_full, qdd_zero)
            tau_coriolis_full = tau_coriolis_full - tau_gravity_full
            
            # Step 3: Compute inertial torques (M(q)qdd)
            # This is: tau_full - tau_gravity - tau_coriolis when qdd != 0
            tau_inertial_full = pinocchio.rnea(pinocchio_model, pinocchio_data, q_full, qd_zero, qdd_full)
            tau_inertial_full = tau_inertial_full - tau_gravity_full
            
            # Step 4: Compute full torques (gravity + inertial + Coriolis)
            tau_full = pinocchio.rnea(pinocchio_model, pinocchio_data, q_full, qd_full, qdd_full)
            
            # Extract torques for 12 joints
            tau = np.zeros(12)
            tau_gravity_only = np.zeros(12)
            tau_coriolis_only = np.zeros(12)
            tau_inertial_only = np.zeros(12)
            for gripper_idx in range(12):
                if gripper_idx in gripper_to_vidx:
                    v_idx = gripper_to_vidx[gripper_idx]
                    if v_idx < len(tau_full):
                        tau[gripper_idx] = tau_full[v_idx]
                        tau_gravity_only[gripper_idx] = tau_gravity_full[v_idx] if v_idx < len(tau_gravity_full) else 0.0
                        tau_coriolis_only[gripper_idx] = tau_coriolis_full[v_idx] if v_idx < len(tau_coriolis_full) else 0.0
                        tau_inertial_only[gripper_idx] = tau_inertial_full[v_idx] if v_idx < len(tau_inertial_full) else 0.0
            
            # Add damping (with velocity deadband)
            qd_filtered = np.where(np.abs(qd) < velocity_deadband, 0.0, qd)
            tau_damping = -damping_coeff * qd_filtered
            tau = tau + tau_damping
            
            # Store unscaled Pinocchio torque (before scaling, but after damping)
            tau_unscaled = tau.copy()
            
            # Add friction (Coulomb + static) - NOT scaled
            tau_friction = np.zeros(12)
            for i in range(12):
                if abs(qd[i]) >= velocity_deadband:
                    # Moving: Coulomb friction opposes velocity direction
                    tau_friction[i] = -friction_coeff * np.sign(qd[i])
                else:
                    # Stationary: static friction opposes gravity direction
                    # Use gravity torque direction (not total torque) so friction doesn't mask gravity variations
                    # Static friction magnitude is friction_coeff, direction opposes gravity
                    if abs(tau_gravity_only[i]) > 0.001:
                        tau_friction[i] = -friction_coeff * np.sign(tau_gravity_only[i])
                    else:
                        # If gravity is near zero, no friction needed
                        tau_friction[i] = 0.0
            
            # Add friction to scaled Pinocchio torques (friction itself is NOT scaled)
            tau = tau + tau_friction
            
            # Debug: verify positions are being set correctly
            if not hasattr(compute_pinocchio_torque_inline, '_debug_counter'):
                compute_pinocchio_torque_inline._debug_counter = 0
                compute_pinocchio_torque_inline._verbose_debug = True  # Enable verbose debug on first call
                compute_pinocchio_torque_inline._last_q_full = None  # Store last q_full for comparison
                # Print units diagnostic on first call
                total_mass = sum([pinocchio_model.inertias[i].mass for i in range(1, len(pinocchio_model.inertias))])
                print(f"\n=== Pinocchio Units Diagnostic ===")
                print(f"Gravity vector: {pinocchio_model.gravity.linear} m/s²")
                print(f"Total model mass: {total_mass:.4f} kg")
                print(f"Expected: masses in kg, lengths in m, inertia in kg·m²")
                print(f"Gravity magnitude: {np.linalg.norm(pinocchio_model.gravity.linear):.2f} m/s² (should be ~9.81)")
                # Check a sample link's properties
                if len(pinocchio_model.inertias) > 1:
                    sample_inertia = pinocchio_model.inertias[1]
                    print(f"Sample link mass: {sample_inertia.mass:.6f} kg")
                    print(f"Sample link inertia (diagonal): [{sample_inertia.inertia[0,0]:.8e}, {sample_inertia.inertia[1,1]:.8e}, {sample_inertia.inertia[2,2]:.8e}] kg·m²")
                print("=" * 40 + "\n")
                print("=== Detailed Torque Computation Breakdown ===")
                print("Computing torques step-by-step for each joint...\n")
            
            compute_pinocchio_torque_inline._debug_counter += 1
            
            # Debug: Check if q_full is actually changing when input q changes
            if not hasattr(compute_pinocchio_torque_inline, '_last_q'):
                compute_pinocchio_torque_inline._last_q = None
            if compute_pinocchio_torque_inline._last_q_full is not None and compute_pinocchio_torque_inline._last_q is not None:
                q_full_changed = not np.allclose(q_full, compute_pinocchio_torque_inline._last_q_full, atol=1e-6)
                q_input_changed = not np.allclose(q, compute_pinocchio_torque_inline._last_q, atol=1e-6)
                if q_input_changed and not q_full_changed:
                    print(f"⚠⚠⚠ CRITICAL: Input q changed but q_full did NOT change!")
                    print(f"  Input q[:3] changed from {compute_pinocchio_torque_inline._last_q[:3]} to {q[:3]}")
                    print(f"  But q_full (first 3) stayed at {[q_full[i] for i in range(min(3, len(q_full)))]}")
                    print(f"  Joint mapping: {pinocchio_joint_mapping}")
                    # Show which positions should have been updated
                    for gripper_idx in range(12):
                        if gripper_idx in pinocchio_joint_mapping:
                            model_idx = pinocchio_joint_mapping[gripper_idx]
                            if model_idx < len(pinocchio_model.joints):
                                joint = pinocchio_model.joints[model_idx]
                                if hasattr(joint, 'idx_q'):
                                    q_idx = joint.idx_q
                                    if q_idx < pinocchio_model.nq:
                                        print(f"    Gripper[{gripper_idx}] -> q_full[{q_idx}] = {q_full[q_idx]:.4f} (should be {q[gripper_idx]:.4f})")
            compute_pinocchio_torque_inline._last_q_full = q_full.copy()
            compute_pinocchio_torque_inline._last_q = q.copy()
            
            # Print detailed breakdown every 100 calls (or on first call if verbose)
            if compute_pinocchio_torque_inline._verbose_debug and (compute_pinocchio_torque_inline._debug_counter <= 1 or compute_pinocchio_torque_inline._debug_counter % 100 == 0):
                joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                              'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                              'F3M1', 'F3M2', 'F3M3', 'F3M4']
                
                print(f"\n--- Torque Computation Breakdown (call #{compute_pinocchio_torque_inline._debug_counter}) ---")
                print(f"Joint positions (q): {[f'{x:.4f}' for x in q[:3]]}... (first 3, in radians)")
                print(f"Joint velocities (qd): {[f'{x:.4f}' for x in qd[:3]]}... (first 3, in rad/s)")
                print(f"Joint accelerations (qdd): {[f'{x:.4f}' for x in qdd[:3]]}... (first 3, in rad/s²)")
                print()
                
                # Print breakdown for each joint
                print(f"{'Joint':<8} {'Gravity':<12} {'Inertial':<12} {'Coriolis':<12} {'Damping':<12} {'Friction':<12} {'Total (unscaled)':<18} {'Total (scaled)':<18}")
                print("-" * 120)
                
                for gripper_idx in range(12):
                    joint_name = joint_names[gripper_idx] if gripper_idx < len(joint_names) else f"J{gripper_idx}"
                    tau_grav = tau_gravity_only[gripper_idx]
                    tau_inert = tau_inertial_only[gripper_idx]
                    tau_cor = tau_coriolis_only[gripper_idx]
                    tau_damp = tau_damping[gripper_idx]
                    tau_fric = tau_friction[gripper_idx]
                    # Pinocchio components (before scaling, excluding friction)
                    tau_pinocchio_unscaled = tau_grav + tau_inert + tau_cor + tau_damp
                    # Scaled Pinocchio components (friction is NOT scaled)
                    tau_pinocchio_scaled = tau_pinocchio_unscaled * torque_scale
                    # Total = scaled Pinocchio + unscaled friction
                    tau_total = tau_pinocchio_scaled + tau_fric
                    
                    print(f"{joint_name:<8} "
                          f"{tau_grav:>11.6f} "
                          f"{tau_inert:>11.6f} "
                          f"{tau_cor:>11.6f} "
                          f"{tau_damp:>11.6f} "
                          f"{tau_fric:>11.6f} "
                          f"{tau_pinocchio:>17.6f} "
                          f"{tau_total:>17.6f}")
                
                print()
                print(f"Formula: tau = g(q) + M(q)qdd + C(q,qd)qd + damping + friction")
                print(f"         = Gravity + Inertial + Coriolis + Damping + Friction")
                print(f"Scaling factor: {torque_scale:.2f}x (applied to total)")
                print()
                
                # After first verbose output, disable it unless user wants it
                if compute_pinocchio_torque_inline._debug_counter > 1:
                    compute_pinocchio_torque_inline._verbose_debug = False
            
            # Store unscaled torque before scaling
            tau_unscaled = tau.copy()
            
            # Apply torque scaling (after all components are added)
            if torque_scale != 1.0:
                tau = tau * torque_scale
            
            # Return both the scaled torque and all components for plotting
            return {
                'tau': tau,  # Scaled total torque
                'tau_unscaled': tau_unscaled,  # Unscaled total torque
                'tau_gravity': tau_gravity_only,
                'tau_inertial': tau_inertial_only,
                'tau_coriolis': tau_coriolis_only,
                'tau_damping': tau_damping,
                'tau_friction': tau_friction
            }
        
        # Initialize previous values
        joint_pos_prev = None
        joint_vel_filtered_prev = None
        prev_time = None  # Previous timestamp for computing actual dt
        dt = 0.05  # Initial time step in seconds (will be updated based on actual timestamps)
        
        # Debug counters
        plot_debug_counter = 0
        yaxis_debug_counter = 0
        
        # Data storage for plotting
        time_data = []
        torque_measured_data = []
        torque_pinocchio_data = []
        residual_data = []
        plot_window_seconds = 10.0  # Show last 10 seconds in sliding window
        plot_start_time = None  # Will be set when first data point is recorded
        
        # Data storage for all torque components (for all joints)
        # COMMENTED OUT: Too computationally heavy
        # torque_components_data = {
        #     'time': [],
        #     'gravity': [[] for _ in range(12)],
        #     'inertial': [[] for _ in range(12)],
        #     'coriolis': [[] for _ in range(12)],
        #     'damping': [[] for _ in range(12)],
        #     'friction': [[] for _ in range(12)],
        #     'total_unscaled': [[] for _ in range(12)],
        #     'total_scaled': [[] for _ in range(12)]
        # }
        
        # Setup plotting for all torque components
        # COMMENTED OUT: Too computationally heavy
        # fig_components = None
        # axes_components = None
        # plot_lines_components = None
        # if MATPLOTLIB_AVAILABLE:
        #     # Create a large figure with subplots for all 12 joints
        #     fig_components, axes_components = plt.subplots(3, 4, figsize=(20, 12))
        #     fig_components.suptitle('All Torque Components for All Joints', fontsize=16, fontweight='bold')
        #     axes_components_flat = axes_components.flatten()
        #     
        #     # Initialize plot lines for each joint
        #     plot_lines_components = []
        #     joint_names_components = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
        #                              'F2M1', 'F2M2', 'F2M3', 'F2M4', 
        #                              'F3M1', 'F3M2', 'F3M3', 'F3M4']
        #     
        #     colors = {
        #         'gravity': 'blue',
        #         'inertial': 'orange',
        #         'coriolis': 'purple',
        #         'damping': 'cyan',
        #         'friction': 'red',
        #         'total_unscaled': 'green',
        #         'total_scaled': 'black'
        #     }
        #     
        #     for joint_idx in range(12):
        #         ax = axes_components_flat[joint_idx]
        #         ax.set_title(f'{joint_names_components[joint_idx]}', fontsize=10)
        #         ax.set_xlabel('Time (s) - Sliding 10s window')
        #         ax.set_ylabel('Torque (Nm)')
        #         ax.grid(True, alpha=0.3)
        #         ax.set_xlim(-10, 0)
        #         
        #         # Create empty plot lines for each component
        #         lines = {
        #             'gravity': None,
        #             'inertial': None,
        #             'coriolis': None,
        #             'damping': None,
        #             'friction': None,
        #             'total_unscaled': None,
        #             'total_scaled': None
        #         }
        #         plot_lines_components.append(lines)
        #     
        #     # Add legend to first subplot
        #     axes_components_flat[0].legend(['Gravity', 'Inertial', 'Coriolis', 'Damping', 'Friction', 'Total (unscaled)', 'Total (scaled)'],
        #                                   loc='upper right', fontsize=8)
        #     
        #     plt.tight_layout()
        #     plt.show(block=False)
        #     print("✓ Torque components plot initialized (12 joints, 7 components each)")
        
        # Plotting control - update plot every iteration for real-time display
        plot_update_interval = 1  # Update plot every iteration for real-time response
        plot_iteration = 0
        
        # Store plot line objects for efficient updates (using set_data instead of clear+plot)
        plot_lines = [None, None, None]  # Measured, Pinocchio, Residual
        
        # Setup matplotlib if available
        fig = None
        ax = None
        if MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            fig.suptitle(f'Joint {joint_names[joint_index]} Torque Monitoring - Overlaid', fontsize=14)
            
            # Configure single plot with all three lines overlaid
            ax.set_ylabel('Torque (Nm)')
            ax.set_xlabel('Time (s) - Sliding 10s window')
            ax.set_title('Measured, Pinocchio, and Residual Torques (overlaid)')
            ax.grid(True)
            
            # Set initial x-axis limits for 10-second window
            ax.set_xlim(-plot_window_seconds, 0)
            
            plt.tight_layout()
            plt.ion()  # Interactive mode
            plt.show(block=False)  # Non-blocking show for faster updates
            # Optimize matplotlib for real-time plotting
            plt.rcParams['figure.max_open_warning'] = 0  # Suppress warning
            plt.rcParams['backend'] = 'TkAgg'  # Use TkAgg backend (usually faster)
            # Enable blitting for faster updates (if supported)
            try:
                plt.rcParams['animation.blit'] = True
            except:
                pass
        
        # Setup Butterworth filter for velocities
        filter_initialized = False
        b_vel = None
        a_vel = None
        zi_vel = None
        
        # Setup Butterworth filter for accelerations (heavy filtering)
        filter_accel_initialized = False
        b_accel = None
        a_accel = None
        zi_accel = None
        
        # Setup Butterworth filter for motor currents
        filter_current_initialized = False
        b_current = None
        a_current = None
        zi_current = None
        
        if SCIPY_AVAILABLE:
            fs = 1.0 / dt  # Sampling frequency (20 Hz if dt=0.05)
            nyquist = fs / 2.0
            
            # Design Butterworth low-pass filter for velocities
            order_vel = 2  # 2nd order filter
            cutoff_vel = 5.0  # Cutoff frequency in Hz (adjust as needed: lower = more smoothing)
            normalized_cutoff_vel = cutoff_vel / nyquist
            b_vel, a_vel = butter(order_vel, normalized_cutoff_vel, btype='low')
            zi_vel = [lfilter_zi(b_vel, a_vel) * 0.0 for _ in range(12)]
            filter_initialized = True
            print(f"Velocity filter: {order_vel}nd order, {cutoff_vel} Hz cutoff")
            
            # Design Butterworth low-pass filter for accelerations (heavy filtering)
            order_accel = 3  # 3rd order for sharper cutoff
            cutoff_accel = 2.0  # Lower cutoff for heavy filtering (adjust: 1-3 Hz for heavy, 3-5 Hz for moderate)
            normalized_cutoff_accel = cutoff_accel / nyquist
            b_accel, a_accel = butter(order_accel, normalized_cutoff_accel, btype='low')
            zi_accel = [lfilter_zi(b_accel, a_accel) * 0.0 for _ in range(12)]
            filter_accel_initialized = True
            print(f"Acceleration filter: {order_accel}rd order, {cutoff_accel} Hz cutoff (heavy filtering)")
            
            # Design Butterworth low-pass filter for motor currents
            order_current = 2  # 2nd order filter
            cutoff_current = 5.0  # Cutoff frequency in Hz (adjust as needed: lower = more smoothing)
            normalized_cutoff_current = cutoff_current / nyquist
            b_current, a_current = butter(order_current, normalized_cutoff_current, btype='low')
            zi_current = [lfilter_zi(b_current, a_current) * 0.0 for _ in range(12)]
            filter_current_initialized = True
            print(f"Current filter: {order_current}nd order, {cutoff_current} Hz cutoff")
            print(f"Sampling rate: {fs:.1f} Hz")
        
        # Flag to allow clean exit
        running = True
        
        def signal_handler(sig, frame):
            nonlocal running
            running = False
            print("\n\nReceived interrupt signal, stopping...")
        
        import signal
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Command handler for interactive commands
        command_queue = []  # Thread-safe command queue
        command_lock = threading.Lock()
        
        def command_handler():
            """Background thread that listens for user commands"""
            print("\n=== Interactive Commands ===")
            print("Type 'open' to open the gripper")
            print("Type 'close' to close the gripper")
            print("Type 'zero' to move to zero configuration")
            print("Type 'quit' or 'exit' to stop the script")
            print("=" * 40 + "\n")
            
            while running:
                try:
                    # Use input() which blocks, but that's okay in a separate thread
                    cmd = input().strip().lower()
                    
                    with command_lock:
                        command_queue.append(cmd)
                except (EOFError, KeyboardInterrupt):
                    # Handle Ctrl+D or Ctrl+C in input
                    with command_lock:
                        command_queue.append('quit')
                    break
                except Exception as e:
                    print(f"Command input error: {e}")
        
        # Start command handler thread
        cmd_thread = threading.Thread(target=command_handler, daemon=True)
        cmd_thread.start()
        
        try:
            i = 0
            loop_start_time = time.time()  # Track when loop starts for elapsed time
            while (rclpy.ok() if not use_direct_modbus else True) and running:
                # Get current timestamp for computing actual dt
                current_time = time.time()
                elapsed_time = current_time - loop_start_time  # Elapsed time since loop started
                
                # Compute actual time step from timestamps
                if prev_time is not None:
                    dt = current_time - prev_time
                    # Clamp dt to reasonable bounds (avoid division by zero or huge values)
                    if dt < 0.0001:  # Less than 0.1ms, likely same iteration
                        dt = 0.05  # Use default
                    elif dt > 1.0:  # More than 1 second, likely a pause/error
                        dt = 0.05  # Use default
                else:
                    dt = 0.05  # Initial value
                
                # Get data either from ROS2 or direct Modbus
                if use_direct_modbus:
                    # Direct Modbus read - much faster, no ROS2 overhead
                    read_start_time = time.time()
                    try:
                        # Read position (returns degrees, convert to radians)
                        position_deg = modbus_client.get_position()
                        joint_positions = np.array([deg2rad(x) for x in position_deg])
                        
                        # Read motor currents
                        joint_currents_raw = modbus_client.get_electric_current()
                        joint_currents_raw = np.array(joint_currents_raw) if joint_currents_raw else None
                        
                        # Measure actual read time (this is the real latency)
                        read_time_ms = (time.time() - read_start_time) * 1000
                        latency = read_time_ms  # For direct Modbus, latency = read time
                    except Exception as e:
                        print(f"Modbus read error: {e}")
                        time.sleep(0.01)
                        if not running:
                            break
                        continue
                    
                    # Even with direct Modbus, we need to spin executor to receive Pinocchio torques from ROS2
                    # Always spin executor (it's always created now)
                    executor.spin_once(timeout_sec=0.001)
                else:
                    # ROS2 pub/sub mode
                    executor.spin_once(timeout_sec=0.001)  # Reduced timeout for faster response
                    
                    # Get current joint positions and motor currents (they're properties, not methods)
                    joint_positions = self.joint_positions
                    joint_currents_raw = self.motor_currents
                    
                    # Calculate latency from ROS2 message timestamps
                    latency = None
                    if self.joint_state_timestamp is not None and self.joint_state_receive_time is not None:
                        latency = (self.joint_state_receive_time - self.joint_state_timestamp) * 1000
                
                if joint_positions is not None:
                    # Convert to numpy array for easier math
                    joint_positions = np.array(joint_positions)
                    
                    # Compute velocities: v = (p_current - p_previous) / dt
                    # dt is now computed from actual timestamps
                    if joint_pos_prev is not None:
                        # Compute velocity for all joints
                        joint_velocities_raw = (joint_positions - joint_pos_prev) / dt
                        # Apply threshold: if change is very small, treat as zero (reduce noise)
                        # Check magnitude of change per joint
                        position_change = np.abs(joint_positions - joint_pos_prev)
                        threshold = 0.003  # rad - if position change is less than this, set velocity to zero
                        joint_velocities_raw = np.where(position_change < threshold, 0.0, joint_velocities_raw)
                    else:
                        joint_velocities_raw = None
                    
                    # Apply Butterworth filter to velocities
                    joint_velocities = None
                    if joint_velocities_raw is not None and filter_initialized:
                        joint_velocities = np.zeros(12)
                        for joint_idx in range(12):
                            raw_vel = joint_velocities_raw[joint_idx]
                            filtered_vel, zi_vel[joint_idx] = lfilter(
                                b_vel, a_vel, [raw_vel], zi=zi_vel[joint_idx]
                            )
                            joint_velocities[joint_idx] = filtered_vel[0]
                    elif joint_velocities_raw is not None:
                        # No filter available, use raw velocities
                        joint_velocities = joint_velocities_raw
                    
                    # Publish joint states to Pinocchio estimator if using direct Modbus (only if NOT using inline computation)
                    if use_direct_modbus and joint_state_pub is not None and not use_inline_pinocchio:
                        joint_state_msg = JointState()
                        joint_state_msg.header.stamp = self.get_clock().now().to_msg()
                        joint_state_msg.name = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                                               'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                                               'F3M1', 'F3M2', 'F3M3', 'F3M4']
                        joint_state_msg.position = joint_positions.tolist()
                        # Use filtered velocities if available, otherwise raw, otherwise zeros
                        # Apply velocity deadband to filter out noise when stationary
                        velocity_deadband = 0.001  # rad/s - filter out velocities below this threshold
                        if joint_velocities is not None:
                            # Use filtered velocities and apply deadband
                            velocities_to_publish = np.where(np.abs(joint_velocities) < velocity_deadband, 0.0, joint_velocities)
                            joint_state_msg.velocity = velocities_to_publish.tolist()
                        elif joint_velocities_raw is not None:
                            # Use raw velocities but apply deadband
                            velocities_to_publish = np.where(np.abs(joint_velocities_raw) < velocity_deadband, 0.0, joint_velocities_raw)
                            joint_state_msg.velocity = velocities_to_publish.tolist()
                        else:
                            joint_state_msg.velocity = [0.0] * 12
                        joint_state_pub.publish(joint_state_msg)
                        # Spin executor to ensure message is sent
                        executor.spin_once(timeout_sec=0.001)
                    
                    # Compute accelerations: a = (v_current - v_previous) / dt
                    # Use filtered velocities for acceleration calculation
                    joint_accelerations_raw = None
                    if joint_velocities is not None and joint_vel_filtered_prev is not None:
                        joint_accelerations_raw = (joint_velocities - joint_vel_filtered_prev) / dt
                    
                    # Apply heavy Butterworth filter to accelerations
                    joint_accelerations = None
                    if joint_accelerations_raw is not None and filter_accel_initialized:
                        joint_accelerations = np.zeros(12)
                        for joint_idx in range(12):
                            raw_accel = joint_accelerations_raw[joint_idx]
                            filtered_accel, zi_accel[joint_idx] = lfilter(
                                b_accel, a_accel, [raw_accel], zi=zi_accel[joint_idx]
                            )
                            joint_accelerations[joint_idx] = filtered_accel[0]
                    elif joint_accelerations_raw is not None:
                        # No filter available, use raw accelerations
                        joint_accelerations = joint_accelerations_raw

                    # Apply Butterworth filter to motor currents
                    joint_currents = None
                    torque_meas = None
                    if joint_currents_raw is not None:
                        joint_currents_raw = np.array(joint_currents_raw)
                        
                        if filter_current_initialized:
                            # Apply filter to each joint's current
                            joint_currents = np.zeros(12)
                            for joint_idx in range(12):
                                raw_current = joint_currents_raw[joint_idx]
                                filtered_current, zi_current[joint_idx] = lfilter(
                                    b_current, a_current, [raw_current], zi=zi_current[joint_idx]
                                )
                                joint_currents[joint_idx] = filtered_current[0]
                        else:
                            # No filter available, use raw currents
                            joint_currents = joint_currents_raw
                        
                        # Compute torque from filtered currents using torque constant (0.98 Nm/A)
                        torque_meas = joint_currents * 0.98
                        
                        # Compute Pinocchio torques inline (same timestamp as measured) for best real-time performance
                        torque_pinocchio = None
                        if use_inline_pinocchio and joint_positions is not None and joint_velocities is not None:
                            # Use same timestamp - compute inline
                            # Apply static 50x scaling factor to match measured torques
                            torque_result = compute_pinocchio_torque_inline(
                                joint_positions, 
                                joint_velocities,
                                qdd=joint_accelerations if joint_accelerations is not None else None,
                                damping_coeff=1.1,
                                friction_coeff=1.1,
                                velocity_deadband=0.001,
                                torque_scale=1.0  # No scaling
                            )
                            # Store in self.pinocchio_torques for compatibility with existing code
                            if torque_result is not None:
                                if isinstance(torque_result, dict):
                                    self.pinocchio_torques = torque_result['tau']
                                    self.pinocchio_torque_components = torque_result
                                else:
                                    # Backward compatibility: if function returns just array
                                    self.pinocchio_torques = torque_result
                                    self.pinocchio_torque_components = None
                                torque_pinocchio = self.pinocchio_torques
                            else:
                                torque_pinocchio = None
                        elif not use_inline_pinocchio:
                            # Fall back to ROS2 callback (may have latency)
                            torque_pinocchio = self.pinocchio_torques
                        
                        # Check torque/residual threshold/change and auto-open if exceeded
                        if auto_open_enabled and not auto_open_triggered and torque_meas is not None:
                            # Handle stabilization period for change detection
                            if (use_torque_change or use_residual_change) and not stabilization_complete:
                                if stabilization_start_time is None:
                                    stabilization_start_time = time.time()
                                    if use_residual_change:
                                        print(f"\n⏳ Stabilization period: Waiting {stabilization_time:.1f} seconds before starting residual change detection...")
                                    else:
                                        print(f"\n⏳ Stabilization period: Waiting {stabilization_time:.1f} seconds before starting torque change detection...")
                                
                                elapsed_time = time.time() - stabilization_start_time
                                if elapsed_time < stabilization_time:
                                    # Still in stabilization - just update previous values, don't check
                                    torque_prev = torque_meas.copy()
                                    if use_residual_change and torque_pinocchio is not None:
                                        residuals = torque_meas - np.array(torque_pinocchio)
                                        residual_prev = residuals.copy()
                                    continue  # Skip detection for this iteration
                                else:
                                    # Stabilization complete
                                    stabilization_complete = True
                                    if use_residual_change:
                                        print(f"✓ Stabilization complete. Starting residual change detection...")
                                    else:
                                        print(f"✓ Stabilization complete. Starting torque change detection...")
                            
                            should_open = False
                            trigger_info = ""
                            
                            if use_residual_change:
                                # Check residual change (measured - Pinocchio) - only after stabilization
                                if torque_pinocchio is None:
                                    # Pinocchio torques not available yet - skip threshold check but continue with plotting
                                    pass
                                else:
                                    # Compute residuals: measured_torque - pinocchio_torque (same timestamp!)
                                    residuals = torque_meas - np.array(torque_pinocchio)
                                    
                                    if residual_prev is not None and stabilization_complete:
                                        # Check only the selected joint
                                        joint_residual_change = abs(residuals[joint_index] - residual_prev[joint_index])
                                        if joint_residual_change >= residual_change_threshold:
                                            should_open = True
                                            trigger_info = f"Joint {joint_names[joint_index]} residual change: {joint_residual_change:.4f} Nm (threshold: {residual_change_threshold:.4f} Nm)"
                                            trigger_info += f"\n   Measured: {torque_meas[joint_index]:.4f} Nm, Pinocchio: {torque_pinocchio[joint_index]:.4f} Nm"
                                            trigger_info += f"\n   Residual: {residuals[joint_index]:.4f} Nm (prev: {residual_prev[joint_index]:.4f} Nm)"
                                    # Update previous residual for next iteration
                                    residual_prev = residuals.copy()
                            elif use_torque_change:
                                # Check residual change (measured - Pinocchio) - only after stabilization
                                if torque_pinocchio is None:
                                    # Skip if Pinocchio torques not available yet
                                    continue
                                
                                # Compute residuals: measured_torque - pinocchio_torque (same timestamp!)
                                residuals = torque_meas - np.array(torque_pinocchio)
                                
                                if residual_prev is not None and stabilization_complete:
                                    # Check only the selected joint
                                    joint_residual_change = abs(residuals[joint_index] - residual_prev[joint_index])
                                    if joint_residual_change >= residual_change_threshold:
                                        should_open = True
                                        trigger_info = f"Joint {joint_names[joint_index]} residual change: {joint_residual_change:.4f} Nm (threshold: {residual_change_threshold:.4f} Nm)"
                                        trigger_info += f"\n   Measured: {torque_meas[joint_index]:.4f} Nm, Pinocchio: {torque_pinocchio[joint_index]:.4f} Nm"
                                        trigger_info += f"\n   Residual: {residuals[joint_index]:.4f} Nm (prev: {residual_prev[joint_index]:.4f} Nm)"
                                # Update previous residual for next iteration
                                residual_prev = residuals.copy()
                            elif use_torque_change:
                                # Check torque change (delta) - only after stabilization
                                if torque_prev is not None and stabilization_complete:
                                    if monitor_all_joints:
                                        # Check all joints for maximum change
                                        torque_change = np.abs(torque_meas - torque_prev)
                                        max_change = np.max(torque_change)
                                        max_change_joint = np.argmax(torque_change)
                                        if max_change >= torque_change_threshold:
                                            should_open = True
                                            trigger_info = f"Maximum torque change: {max_change:.4f} Nm in joint {joint_names[max_change_joint]} (threshold: {torque_change_threshold:.4f} Nm)"
                                    else:
                                        # Check only the selected joint
                                        joint_torque_change = abs(torque_meas[joint_index] - torque_prev[joint_index])
                                        if joint_torque_change >= torque_change_threshold:
                                            should_open = True
                                            trigger_info = f"Joint {joint_names[joint_index]} torque change: {joint_torque_change:.4f} Nm (threshold: {torque_change_threshold:.4f} Nm)"
                                # Update previous torque for next iteration
                                torque_prev = torque_meas.copy()
                            else:
                                # Check absolute torque threshold (no stabilization needed)
                                if monitor_all_joints:
                                    # Check all joints
                                    max_torque = np.max(np.abs(torque_meas))
                                    if max_torque >= torque_threshold:
                                        should_open = True
                                        trigger_info = f"Maximum torque: {max_torque:.4f} Nm (threshold: {torque_threshold:.4f} Nm)"
                                else:
                                    # Check only the selected joint
                                    joint_torque = abs(torque_meas[joint_index])
                                    if joint_torque >= torque_threshold:
                                        should_open = True
                                        trigger_info = f"Joint {joint_names[joint_index]} torque: {joint_torque:.4f} Nm (threshold: {torque_threshold:.4f} Nm)"
                            
                            if should_open:
                                print(f"\n⚠⚠⚠ TORQUE THRESHOLD EXCEEDED ⚠⚠⚠")
                                print(trigger_info)
                                print("Opening gripper...")
                                if use_direct_modbus and modbus_client is not None:
                                    # Use direct Modbus command
                                    modbus_client.grasp(False)  # False = open
                                else:
                                    # Use ROS2 topic
                                    self.grasp_pub.publish(Bool(data=False))  # False = open
                                    executor.spin_once(timeout_sec=0.001)  # Ensure message is sent
                                
                                # Wait a moment for gripper to start opening
                                time.sleep(0.2)
                                
                                # Move to zero configuration
                                print("Moving to zero configuration...")
                                if use_direct_modbus and modbus_client is not None:
                                    # Use direct Modbus: set_position expects degrees (not radians)
                                    zero_angles_deg = [0.0] * 12  # All joints to zero (degrees)
                                    try:
                                        modbus_client.set_position(zero_angles_deg)
                                        print("✓ Zero configuration command sent via Modbus")
                                    except Exception as e:
                                        print(f"✗ Failed to set zero position via Modbus: {e}")
                                else:
                                    # Use ROS2 topic: set_joint_angles expects radians
                                    zero_angles_rad = [0.0] * 12  # All joints to zero (radians)
                                    self.set_joint_angles(zero_angles_rad)
                                    executor.spin_once(timeout_sec=0.001)  # Ensure message is sent
                                    print("✓ Zero configuration command sent via ROS2")
                                
                                auto_open_triggered = True
                            elif use_torque_change and torque_prev is None:
                                # Initialize previous torque on first iteration
                                torque_prev = torque_meas.copy()

                    # Store data for plotting (only for selected joint)
                    if torque_meas is not None:
                        # Use elapsed time (wall-clock time) for x-axis
                        if plot_start_time is None:
                            plot_start_time = elapsed_time
                        
                        # Store data with elapsed time
                        time_data.append(elapsed_time)
                        torque_measured_data.append(torque_meas[joint_index])
                        
                        # Store Pinocchio torque if available (use inline computed if available)
                        # Check self.pinocchio_torques first (it's updated by inline computation)
                        if self.pinocchio_torques is not None:
                            torque_pinocchio_data.append(self.pinocchio_torques[joint_index])
                            # Compute and store residual (same timestamp!)
                            residual = torque_meas[joint_index] - self.pinocchio_torques[joint_index]
                            residual_data.append(residual)
                        elif torque_pinocchio is not None:
                            # Fallback: use local variable if self.pinocchio_torques wasn't set
                            torque_pinocchio_data.append(torque_pinocchio[joint_index])
                            residual = torque_meas[joint_index] - torque_pinocchio[joint_index]
                            residual_data.append(residual)
                        else:
                            # Pinocchio not available yet
                            torque_pinocchio_data.append(0.0)
                            residual_data.append(0.0)
                        
                        # Debug: occasionally print what's being plotted
                        plot_debug_counter += 1
                        if plot_debug_counter % 100 == 0 and self.pinocchio_torques is not None:
                            stored_value = self.pinocchio_torques[joint_index] if self.pinocchio_torques is not None else 0.0
                            last_plotted = torque_pinocchio_data[-1] if len(torque_pinocchio_data) > 0 else 0.0
                            print(f"DEBUG Plot: Storing Pinocchio torque[{joint_index}] = {stored_value:.4f} Nm")
                            print(f"DEBUG Plot: Last plotted value = {last_plotted:.4f} Nm")
                            print(f"DEBUG Plot: Plot data length = {len(torque_pinocchio_data)}")
                            if len(torque_pinocchio_data) > 1:
                                print(f"DEBUG Plot: Min/Max in plot data = {min(torque_pinocchio_data):.4f} / {max(torque_pinocchio_data):.4f} Nm")
                        
                        # Keep only data within the last 10 seconds (sliding window)
                        window_start_time = elapsed_time - plot_window_seconds
                        while len(time_data) > 0 and time_data[0] < window_start_time:
                            time_data.pop(0)
                            torque_measured_data.pop(0)
                            torque_pinocchio_data.pop(0)
                            residual_data.pop(0)
                    
                    # Store all torque components for all joints (for component plotting)
                    # COMMENTED OUT: Too computationally heavy
                    # if self.pinocchio_torque_components is not None:
                    #     torque_components_data['time'].append(elapsed_time)
                    #     for joint_idx in range(12):
                    #         torque_components_data['gravity'][joint_idx].append(self.pinocchio_torque_components['tau_gravity'][joint_idx])
                    #         torque_components_data['inertial'][joint_idx].append(self.pinocchio_torque_components['tau_inertial'][joint_idx])
                    #         torque_components_data['coriolis'][joint_idx].append(self.pinocchio_torque_components['tau_coriolis'][joint_idx])
                    #         torque_components_data['damping'][joint_idx].append(self.pinocchio_torque_components['tau_damping'][joint_idx])
                    #         torque_components_data['friction'][joint_idx].append(self.pinocchio_torque_components['tau_friction'][joint_idx])
                    #         torque_components_data['total_unscaled'][joint_idx].append(self.pinocchio_torque_components['tau_unscaled'][joint_idx])
                    #         torque_components_data['total_scaled'][joint_idx].append(self.pinocchio_torque_components['tau'][joint_idx])
                    #     
                    #     # Keep only data within the last 10 seconds (sliding window)
                    #     window_start_time = elapsed_time - plot_window_seconds
                    #     while len(torque_components_data['time']) > 0 and torque_components_data['time'][0] < window_start_time:
                    #         torque_components_data['time'].pop(0)
                    #         for joint_idx in range(12):
                    #             torque_components_data['gravity'][joint_idx].pop(0)
                    #             torque_components_data['inertial'][joint_idx].pop(0)
                    #             torque_components_data['coriolis'][joint_idx].pop(0)
                    #             torque_components_data['damping'][joint_idx].pop(0)
                    #             torque_components_data['friction'][joint_idx].pop(0)
                    #             torque_components_data['total_unscaled'][joint_idx].pop(0)
                    #             torque_components_data['total_scaled'][joint_idx].pop(0)
                    
                    # Update plot every iteration for real-time display
                    plot_iteration += 1
                    if MATPLOTLIB_AVAILABLE and fig is not None and len(time_data) > 1:
                        if plot_iteration >= plot_update_interval:
                            plot_iteration = 0
                            
                            # Use set_data() for faster updates instead of clear() + plot()
                            # This is much faster as it only updates the line data, not redrawing everything
                            if plot_lines[0] is None:
                                # First time: create plot lines on single axis
                                relative_time = [t - elapsed_time for t in time_data] if len(time_data) > 0 else []
                                plot_lines[0], = ax.plot(relative_time, torque_measured_data, 'b-', linewidth=1.5, label='Measured', alpha=0.8)
                                plot_lines[1], = ax.plot(relative_time, torque_pinocchio_data, 'r-', linewidth=1.5, label='Pinocchio', alpha=0.8)
                                plot_lines[2], = ax.plot(relative_time, residual_data, 'g-', linewidth=1.5, label='Residual', alpha=0.8)
                                ax.legend(loc='upper right')
                                
                            else:
                                # Update existing lines (much faster than clear + plot)
                                # For sliding window, show relative time (most recent = 0, oldest = -10s)
                                if len(time_data) > 0:
                                    # Convert to relative time (most recent = 0, oldest = -10s)
                                    # Use current elapsed_time as reference (most recent data point)
                                    relative_time = [t - elapsed_time for t in time_data]
                                    plot_lines[0].set_data(relative_time, torque_measured_data)
                                    plot_lines[1].set_data(relative_time, torque_pinocchio_data)
                                    plot_lines[2].set_data(relative_time, residual_data)
                                    
                                    # Set x-axis limits to show last 10 seconds
                                    ax.set_xlim(-plot_window_seconds, 0)
                                    
                                    # Auto-scale y-axis to fit all data (same scale for all lines)
                                    # Find min/max across all three datasets for unified scaling
                                    all_torques = torque_measured_data + torque_pinocchio_data + residual_data
                                    if len(all_torques) > 0:
                                        y_min = min(all_torques)
                                        y_max = max(all_torques)
                                        
                                        # Check if Pinocchio data has very small range compared to measured data
                                        # If so, use a more reasonable scaling that shows Pinocchio variations
                                        if len(torque_measured_data) > 0 and len(torque_pinocchio_data) > 0:
                                            measured_range = max(torque_measured_data) - min(torque_measured_data)
                                            pinocchio_range = max(torque_pinocchio_data) - min(torque_pinocchio_data)
                                            
                                            # If Pinocchio range is very small compared to measured, scale to show Pinocchio better
                                            if measured_range > 0 and pinocchio_range > 0:
                                                ratio = pinocchio_range / measured_range
                                                # If Pinocchio range is less than 1% of measured range, use separate scaling
                                                if ratio < 0.01 and len(torque_pinocchio_data) > 10:
                                                    # Scale y-axis to show Pinocchio data with some context
                                                    pinocchio_center = (max(torque_pinocchio_data) + min(torque_pinocchio_data)) / 2
                                                    pinocchio_span = max(abs(max(torque_pinocchio_data) - pinocchio_center), 
                                                                        abs(min(torque_pinocchio_data) - pinocchio_center))
                                                    # Use 10x the Pinocchio span to show variations clearly
                                                    y_min = pinocchio_center - pinocchio_span * 10
                                                    y_max = pinocchio_center + pinocchio_span * 10
                                        
                                        # Add small margin
                                        y_range = y_max - y_min
                                        if y_range > 0:
                                            y_margin = y_range * 0.1
                                            ax.set_ylim(y_min - y_margin, y_max + y_margin)
                                            
                                            # Debug: occasionally print y-axis range and data ranges
                                            yaxis_debug_counter += 1
                                            if yaxis_debug_counter % 100 == 0:
                                                print(f"DEBUG Plot: Y-axis range = [{y_min - y_margin:.4f}, {y_max + y_margin:.4f}] Nm")
                                                if len(torque_pinocchio_data) > 0:
                                                    print(f"DEBUG Plot: Pinocchio data range = [{min(torque_pinocchio_data):.4f}, {max(torque_pinocchio_data):.4f}] Nm")
                                                if len(torque_measured_data) > 0:
                                                    print(f"DEBUG Plot: Measured data range = [{min(torque_measured_data):.4f}, {max(torque_measured_data):.4f}] Nm")
                                        else:
                                            ax.relim()
                                            ax.autoscale_view(scalex=False)
                                    else:
                                        ax.relim()
                                        ax.autoscale_view(scalex=False)
                            
                            # Use draw_idle() for faster updates (only redraws when idle)
                            # Or use draw() with minimal pause
                            fig.canvas.draw_idle()
                            fig.canvas.flush_events()  # Process GUI events without blocking
                    
                    # Update torque components plot (independent of main plot update)
                    # COMMENTED OUT: Too computationally heavy
                    # if MATPLOTLIB_AVAILABLE and fig_components is not None and len(torque_components_data['time']) > 1:
                    #     axes_components_flat = axes_components.flatten()
                    #     relative_time = [t - elapsed_time for t in torque_components_data['time']]
                    #     
                    #     for joint_idx in range(12):
                    #         ax = axes_components_flat[joint_idx]
                    #         lines = plot_lines_components[joint_idx]
                    #         
                    #         # Update or create plot lines for each component
                    #         components = ['gravity', 'inertial', 'coriolis', 'damping', 'friction', 'total_unscaled', 'total_scaled']
                    #         component_labels = ['Gravity', 'Inertial', 'Coriolis', 'Damping', 'Friction', 'Total (unscaled)', 'Total (scaled)']
                    #         component_colors = ['blue', 'orange', 'purple', 'cyan', 'red', 'green', 'black']
                    #         
                    #         for comp_idx, comp in enumerate(components):
                    #             data = torque_components_data[comp][joint_idx]
                    #             if len(data) > 0:  # Only plot if there's data
                    #                 if lines[comp] is None:
                    #                     # First time: create plot line
                    #                     lines[comp], = ax.plot(relative_time, data, color=component_colors[comp_idx], 
                    #                                           linewidth=1.0, label=component_labels[comp_idx], alpha=0.7)
                    #                 else:
                    #                     # Update existing line
                    #                     lines[comp].set_data(relative_time, data)
                    #         
                    #         # Update axes limits
                    #         ax.set_xlim(-plot_window_seconds, 0)
                    #         
                    #         # Auto-scale y-axis
                    #         all_data = []
                    #         for comp in components:
                    #             all_data.extend(torque_components_data[comp][joint_idx])
                    #         if len(all_data) > 0:
                    #             y_min = min(all_data)
                    #             y_max = max(all_data)
                    #             y_range = y_max - y_min
                    #             if y_range > 0:
                    #                 y_margin = y_range * 0.1
                    #                 ax.set_ylim(y_min - y_margin, y_max + y_margin)
                    #             else:
                    #                 # If all data is the same, set a small range around it
                    #                 ax.set_ylim(y_min - 0.1, y_max + 0.1)
                    #     
                    #     # Update plot every iteration for real-time display
                    #     fig_components.canvas.draw_idle()
                    #     fig_components.canvas.flush_events()
                    
                    # Process commands from command queue
                    with command_lock:
                        commands_to_process = command_queue.copy()
                        command_queue.clear()
                    
                    for cmd in commands_to_process:
                        if cmd == 'open':
                            print("\n📤 Opening gripper (command)...")
                            # Always use custom finger 1 open angles (hardcoded to [0, 0, 45, 0])
                            print(f"  Setting finger 1 to custom open position: {finger1_open_angles} degrees")
                            if use_direct_modbus and modbus_client is not None:
                                # Read current positions first
                                try:
                                    current_positions_deg = modbus_client.get_position()
                                    print(f"  Current positions: {current_positions_deg[:4]} (finger 1, degrees)")
                                    # Update only finger 1 joints (indices 0-3)
                                    target_positions_deg = list(current_positions_deg)  # Make a copy
                                    for i in range(4):
                                        target_positions_deg[i] = finger1_open_angles[i]
                                    print(f"  Target positions: {target_positions_deg[:4]} (finger 1, degrees)")
                                    modbus_client.set_position(target_positions_deg)
                                    print(f"✓ Finger 1 set to custom open position via Modbus")
                                except Exception as e:
                                    print(f"✗ Failed to set finger 1 open position via Modbus: {e}")
                                    import traceback
                                    traceback.print_exc()
                            else:
                                # Use ROS2: need to read current positions first
                                if joint_positions is not None:
                                    # Convert current positions to degrees and update finger 1
                                    current_positions_deg = [np.degrees(joint_positions[i]) for i in range(12)]
                                    print(f"  Current positions: {current_positions_deg[:4]} (finger 1, degrees)")
                                    target_positions_deg = current_positions_deg.copy()
                                    for i in range(4):
                                        target_positions_deg[i] = finger1_open_angles[i]
                                    print(f"  Target positions: {target_positions_deg[:4]} (finger 1, degrees)")
                                    # Convert back to radians for ROS2
                                    target_positions_rad = [np.radians(target_positions_deg[i]) for i in range(12)]
                                    self.set_joint_angles(target_positions_rad)
                                    executor.spin_once(timeout_sec=0.001)
                                    print(f"✓ Finger 1 set to custom open position via ROS2")
                                else:
                                    print("✗ Current joint positions not available, cannot set custom open position")
                        elif cmd == 'close':
                            print("\n📥 Closing gripper (command)...")
                            if use_direct_modbus and modbus_client is not None:
                                modbus_client.grasp(True)  # True = close
                                print("✓ Gripper close command sent via Modbus")
                            else:
                                self.grasp_pub.publish(Bool(data=True))
                                executor.spin_once(timeout_sec=0.001)
                                print("✓ Gripper close command sent via ROS2")
                        elif cmd == 'zero':
                            print("\n🔄 Moving to zero configuration (command)...")
                            if use_direct_modbus and modbus_client is not None:
                                zero_angles_deg = [0.0] * 12
                                try:
                                    modbus_client.set_position(zero_angles_deg)
                                    print("✓ Zero configuration command sent via Modbus")
                                except Exception as e:
                                    print(f"✗ Failed to set zero position via Modbus: {e}")
                        
                            else:
                                zero_angles_rad = [0.0] * 12
                                self.set_joint_angles(zero_angles_rad)
                                executor.spin_once(timeout_sec=0.001)
                                print("✓ Zero configuration command sent via ROS2")
                        elif cmd in ['quit', 'exit', 'q']:
                            print("\n🛑 Quitting (command)...")
                            running = False
                            break
                        elif cmd == 'custom-grip':
                            print("\n✊ Running custom-grip: zero -> (M3,M4 to 45deg) over 2s; M1,M2 held at 0deg")

                            zero_deg, grip_deg = build_custom_grip_targets()

                            # Step 1: force zero immediately (and start interpolation from exactly zero command)
                            ok = send_positions_deg(zero_deg)
                            if not ok:
                                print("✗ Failed to command zero pose; aborting custom-grip")
                                continue

                            # Small settle so hardware/controller starts from zero
                            time.sleep(0.1)

                            # Step 2: interpolate to grip target over 2 seconds
                            interpolate_positions_deg(
                                start_deg=zero_deg,
                                end_deg=grip_deg,
                                duration_s=2.0,
                                hz=50
                            )
                            print("✓ custom-grip complete")

                        elif cmd == 'custom-release':
                            print("\n🖐️ Running custom-release: ramp all joints back to 0deg over 2s")

                            # Current command start point:
                            # - If we have joint_positions, use measured state as start
                            # - Otherwise, assume current command is whatever was last sent; fallback to all zeros
                            if joint_positions is not None:
                                start_deg = now_positions_deg_from_state(joint_positions)
                            else:
                                start_deg = [0.0] * 12

                            end_deg = [0.0] * 12

                            interpolate_positions_deg(
                                start_deg=start_deg,
                                end_deg=end_deg,
                                duration_s=2.0,
                                hz=50
                            )
                            print("✓ custom-release complete")

                        else:
                            print(f"\n❓ Unknown command: '{cmd}'. Type 'open', 'close', 'zero', or 'quit'")
                    
                    # Print status every 50 iterations (2.5 seconds at 20Hz) if not plotting
                    if not MATPLOTLIB_AVAILABLE and i % 50 == 0:
                        print(f"\n--- Iteration {i} (t={i*dt:.2f}s) ---")
                        print(f"Joint {joint_names[joint_index]}:")
                        if joint_positions is not None:
                            print(f"  Position: {joint_positions[joint_index]:.4f} rad")
                        if joint_velocities is not None:
                            print(f"  Velocity: {joint_velocities[joint_index]:.4f} rad/s")
                        if joint_accelerations is not None:
                            print(f"  Acceleration: {joint_accelerations[joint_index]:.4f} rad/s²")
                        if torque_meas is not None:
                            print(f"  Torque: {torque_meas[joint_index]:.4f} Nm")
                    
                    # Update previous values for next iteration
                    # Update previous values for next iteration
                    joint_pos_prev = joint_positions.copy()
                    if joint_velocities is not None:
                        joint_vel_filtered_prev = joint_velocities.copy()
                    else:
                        joint_vel_filtered_prev = None
                    prev_time = current_time  # Update timestamp for next dt calculation
                else:
                    # No data yet, minimal wait
                    time.sleep(0.001)
                
                # Minimal sleep - let loop run as fast as possible for real-time updates
                # The dt is used for calculations, not for timing the loop
                time.sleep(0.001)  # Very small sleep to prevent 100% CPU usage
                i += 1
                
                # Check if we should stop (allows Ctrl+C to work even in tight loops)
                if not running:
                    break
                
        except KeyboardInterrupt:
            print("\n\nStopped by user (KeyboardInterrupt)")
            running = False
        finally:
            executor.shutdown()
            if MATPLOTLIB_AVAILABLE and fig is not None:
                plt.ioff()  # Turn off interactive mode
                print("\nPlot window will remain open. Close it to exit.")
                plt.show(block=True)  # Keep plot open


def main(args=None):
    """Main function"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Custom DELTO 3F Gripper script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --get-joint-info      # Get and display joint information
  %(prog)s --get-currents         # Get and display motor currents
  %(prog)s --custom               # Run custom function
        """
    )
    
    parser.add_argument('--get-joint-info', action='store_true',
                       help='Get and display joint positions and velocities')
    parser.add_argument('--get-currents', action='store_true',
                       help='Get and display motor currents')
    parser.add_argument('--custom', action='store_true',
                       help='Run custom function (edit custom_function() method)')
    parser.add_argument('--joint', type=int, default=0, metavar='INDEX',
                       help='Joint index to plot (0-11). Default: 0 (F1M1). '
                            '0=F1M1, 1=F1M2, 2=F1M3, 3=F1M4, '
                            '4=F2M1, 5=F2M2, 6=F2M3, 7=F2M4, '
                            '8=F3M1, 9=F3M2, 10=F3M3, 11=F3M4')
    parser.add_argument('--direct-modbus', action='store_true',
                       help='Use direct Modbus connection instead of ROS2 (eliminates ~100ms latency)')
    parser.add_argument('--modbus-ip', type=str, default='169.254.186.72',
                       help='IP address for direct Modbus connection (default: 169.254.186.72)')
    parser.add_argument('--modbus-port', type=int, default=10000,
                       help='Port for direct Modbus connection (default: 10000)')
    parser.add_argument('--modbus-slave-id', type=int, default=1,
                       help='Slave ID for Modbus connection (default: 1)')
    parser.add_argument('--cpu-affinity', type=int, nargs='+', default=None, metavar='CORE',
                       help='CPU cores to pin process to (e.g., --cpu-affinity 3 4). Default: auto-select last core')
    parser.add_argument('--realtime-priority', type=int, default=None, metavar='PRIORITY',
                       help='Real-time scheduling priority (1-99, requires root). Higher = more priority. Default: disabled')
    parser.add_argument('--torque-threshold', type=float, default=None, metavar='THRESHOLD',
                       help='Auto-open gripper when torque exceeds this absolute value (Nm). Default: disabled')
    parser.add_argument('--torque-change-threshold', type=float, default=None, metavar='DELTA',
                       help='Auto-open gripper when torque CHANGE exceeds this value (Nm). Takes precedence over --torque-threshold. Default: disabled')
    parser.add_argument('--residual-change-threshold', type=float, default=None, metavar='DELTA',
                       help='Auto-open gripper when residual (measured - Pinocchio) CHANGE exceeds this value (Nm) for the selected joint. Takes precedence over --torque-change-threshold. Requires pinocchio_torque_estimator node. Default: disabled')
    parser.add_argument('--monitor-all-joints', action='store_true',
                       help='When using torque thresholds, monitor all joints instead of just the plotted joint')
    parser.add_argument('--finger1-open-angles', type=float, nargs=4, default=None, metavar=('F1M1', 'F1M2', 'F1M3', 'F1M4'),
                       help='Custom open position for finger 1: 4 angles in degrees [F1M1, F1M2, F1M3, F1M4]. '
                            'If provided, "open" command sets only finger 1 to these angles. '
                            'Example: --finger1-open-angles 0 30 60 90')
    parser.add_argument('--compare-torques', action='store_true',
                       help='Compare torques computed from current vs Pinocchio (requires pinocchio_torque_estimator node running)')
    parser.add_argument('--compare-duration', type=float, default=None, metavar='SECONDS',
                       help='Duration to collect data for torque comparison. If not specified, runs continuously with 10s rolling history (default: continuous)')
    parser.add_argument('--compare-finger', type=int, default=None, choices=[1, 2, 3], metavar='FINGER',
                       help='Plot only one finger (1, 2, or 3). If not specified, plots all 12 joints.')
    
    # Parse args (but let rclpy also parse its args)
    known_args, remaining_args = parser.parse_known_args(args)
    
    rclpy.init(args=remaining_args)
    
    # Create node
    node = CustomGripperNode()
    
    try:
        # Execute requested function
        if known_args.get_joint_info:
            node.get_joint_info()
        elif known_args.get_currents:
            node.get_motor_currents()
        elif known_args.custom:
            node.custom_function(
                joint_index=known_args.joint,
                use_direct_modbus=known_args.direct_modbus,
                modbus_ip=known_args.modbus_ip,
                modbus_port=known_args.modbus_port,
                modbus_slave_id=known_args.modbus_slave_id,
                cpu_affinity=known_args.cpu_affinity,
                realtime_priority=known_args.realtime_priority,
                torque_threshold=known_args.torque_threshold,
                monitor_all_joints=known_args.monitor_all_joints,
                torque_change_threshold=known_args.torque_change_threshold,
                residual_change_threshold=known_args.residual_change_threshold,
                finger1_open_angles=known_args.finger1_open_angles
            )
        elif known_args.compare_torques:
            node.compare_torques(
                duration=known_args.compare_duration,
                use_direct_modbus=known_args.direct_modbus,
                modbus_ip=known_args.modbus_ip,
                modbus_port=known_args.modbus_port,
                modbus_slave_id=known_args.modbus_slave_id,
                finger=known_args.compare_finger
            )
        else:
            # No arguments - show help and run default (interactive mode)
            parser.print_help()
            print("\n=== Running in interactive mode ===")
            print("Press Ctrl+C to exit")
            print("Add your code in the main() function or use command-line arguments")
            
            # ============================================
            # ADD YOUR DEFAULT CODE HERE
            # ============================================
            # Example: Keep node alive and print data
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            try:
                while rclpy.ok():
                    executor.spin_once(timeout_sec=0.1)
                    if node.joint_positions is not None:
                        # Print joint positions every second
                        time.sleep(1.0)
                        print(f"Joints: {node.joint_positions}")
            except KeyboardInterrupt:
                print("\nExiting...")
            finally:
                executor.shutdown()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()

