#!/usr/bin/env python3
"""
Control script for DELTO 3F Gripper
Allows setting joint angles, using grasp modes, or simple open/close commands
"""

import sys
import argparse
import math
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int32, Bool, Int16MultiArray
from sensor_msgs.msg import JointState
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class GripperController(Node):
    def __init__(self):
        super().__init__('gripper_controller')
        
        # Use fast QoS for critical commands (low latency, small queue)
        from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=1,  # Small queue for immediate delivery
            history=QoSHistoryPolicy.KEEP_LAST
        )
        
        # Publishers
        self.target_joint_pub = self.create_publisher(
            Float32MultiArray, 'gripper/target_joint', 10
        )
        self.grasp_mode_pub = self.create_publisher(
            Int32, 'gripper/grasp_mode', 10
        )
        self.grasp_pub = self.create_publisher(
            Bool, 'gripper/grasp', fast_qos  # Use fast QoS for immediate delivery
        )
        self.grasp_torque_pub = self.create_publisher(
            Int32, 'gripper/grasp_torque', 10
        )
        self.fixed_joint_pub = self.create_publisher(
            Int16MultiArray, 'gripper/fixed_joint', 10
        )
        self.gain_pub = self.create_publisher(
            Int16MultiArray, 'gripper/request/gain', 10
        )
        self.current_gains = None
        self.gain_response_sub = self.create_subscription(
            Int16MultiArray, 'gripper/response/gain', self.gain_response_callback, 10
        )
        
        # Force subscribers
        self.high_force = None
        self.low_force = None
        self.motor_currents = None
        self.joint_positions = None
        self.high_force_sub = self.create_subscription(
            Int32, 'gripper/status/high_force', self.high_force_callback, 10
        )
        self.low_force_sub = self.create_subscription(
            Int32, 'gripper/status/low_force', self.low_force_callback, 10
        )
        self.motor_current_sub = self.create_subscription(
            Float32MultiArray, 'gripper/status/motor_current', self.motor_current_callback, 10
        )
        self.joint_state_sub = self.create_subscription(
            JointState, 'gripper/joint_states', self.joint_state_callback, 10
        )
        
        # Wait a moment for publishers to be ready
        import time
        time.sleep(0.5)
        
        # Optimization: Cache for Jacobian computation
        self._jacobian_cache = {}
        self._last_joint_positions = None
        self._jacobian_cache_threshold = 0.001  # Recompute if joint changes > 0.001 rad (~0.06°)
        
        # Force monitoring mode: if True, only monitor 3rd joint forces (F1M3, F2M3, F3M3)
        # This allows keeping other joints fixed while monitoring grasping forces
        self.monitor_3rd_joints_only = False
        
        # Auto-open thresholds (can be customized)
        self.auto_open_threshold = 0.005  # Default: 0.005 N
        self.z_threshold_ratio = None  # None = auto-calculate based on mode
        
        # Auto-open tracking
        self.auto_open_triggered = False
        self._force_history = []  # List of (timestamp, force_vector) tuples for rolling window
        self._baseline_established_time = None  # When baseline was established
        self._stabilization_complete = False  # Whether stabilization period has completed
        self._plot_data = []  # Store force data for plotting when auto-open triggers
        self._auto_open_time = None  # When auto-open was triggered
        self._post_release_duration = 2.0  # Collect data for 2 seconds after opening
    
    def high_force_callback(self, msg):
        """Callback for high force messages"""
        self.high_force = msg.data
    
    def low_force_callback(self, msg):
        """Callback for low force messages"""
        self.low_force = msg.data
    
    def motor_current_callback(self, msg):
        """Callback for motor current messages"""
        self.motor_currents = msg.data
    
    def gain_response_callback(self, msg):
        """Callback for gain response messages"""
        self.current_gains = msg.data
    
    def joint_state_callback(self, msg):
        """Callback for joint state messages"""
        # Extract joint positions in the correct order
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4',
                      'F2M1', 'F2M2', 'F2M3', 'F2M4',
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        if len(msg.position) == 12:
            self.joint_positions = list(msg.position)
    
    def read_force(self, stall_torque=0.92, stall_current=10.0, continuous=False, detect_changes=False, 
                   change_threshold=0.5, auto_open_threshold=None, z_threshold_ratio=None):
        """Read force values and motor currents from topics
        
        Args:
            stall_torque: Stall torque in Nm (default: 0.92)
            stall_current: Stall current in Amperes (default: 10.0)
            continuous: If True, continuously read and display forces (default: False)
            detect_changes: If True, detect and alert on significant force changes (default: False)
            change_threshold: Threshold in Newtons for detecting significant changes (default: 0.5 N)
            auto_open_threshold: Auto-open threshold in N (default: 0.005 N, or use self.auto_open_threshold)
            z_threshold_ratio: Z threshold as fraction of auto-open threshold (None = auto-calculate)
        """
        # Update thresholds if provided
        if auto_open_threshold is not None:
            self.auto_open_threshold = auto_open_threshold
        if z_threshold_ratio is not None:
            self.z_threshold_ratio = z_threshold_ratio
        import time
        from rclpy.executors import SingleThreadedExecutor
        
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        
        # Baseline forces for change detection
        baseline_forces = None
        
        if continuous or detect_changes:
            mode_str = "Force Change Detection" if detect_changes else "Continuous Force Reading"
            print(f"\n=== {mode_str} (Press Ctrl+C to stop) ===")
            
            if detect_changes:
                print(f"Taking baseline force reading...")
                print("Pull on the object to see force change alerts.")
                print("⚠️  Gripper will AUTO-OPEN if force change >= 0.005 N detected within 1 second window\n")
                # Reset auto-open tracking
                self.auto_open_triggered = False
                self._force_history = []
                self._plot_data = []
                self._stabilization_complete = False
                # Take baseline reading
                for _ in range(10):
                    executor.spin_once(timeout_sec=0.01)  # Reduced timeout
                    time.sleep(0.01)  # Reduced sleep
                
                if (self.motor_currents is not None and self.joint_positions is not None):
                    if self.monitor_3rd_joints_only:
                        # For 3rd-joint-only mode, baseline is just Z force
                        kt = stall_torque / stall_current
                        baseline_z = self._get_z_force_from_3rd_joints(stall_torque, stall_current, kt)
                        baseline_forces = np.array([0.0, 0.0, baseline_z]) if baseline_z is not None else None
                    else:
                        baseline_forces = self._get_combined_force(stall_torque, stall_current)
                    if baseline_forces is not None:
                        import time
                        self._baseline_established_time = time.time()
                        print(f"Baseline force established:")
                        print(f"  Fx: {baseline_forces[0]:.4f} N, Fy: {baseline_forces[1]:.4f} N, Fz: {baseline_forces[2]:.4f} N")
                        print(f"  Alert threshold: ±{change_threshold} N")
                        print(f"  Auto-open threshold: ±0.005 N change within 1 second window (accounts for bias drift)")
                        print(f"  Waiting 2 seconds for baseline to stabilize before enabling auto-open...\n")
                    else:
                        print("Warning: Could not establish baseline. Exiting.")
                        executor.remove_node(self)
                        return
                else:
                    print("Warning: Could not get initial readings. Exiting.")
                    executor.remove_node(self)
                    return
            else:
                print("Watch the motor currents and forces change as you pull on the object...\n")
            
            try:
                # Optimization: Pre-compute torque constant
                kt = stall_torque / stall_current
                
                # Optimization: Use shorter timeouts and fewer spins
                # Driver publishes at 100Hz, so we only need to spin briefly
                iteration_count = 0
                last_print_time = time.time()
                print_interval = 0.1  # Print every 100ms (10 Hz display rate)
                
                while True:
                    # Check if auto-open was triggered
                    if self.auto_open_triggered:
                        # Continue collecting data for post-release period
                        if self._auto_open_time is not None:
                            time_since_open = time.time() - self._auto_open_time
                            if time_since_open >= self._post_release_duration:
                                print(f"\n✓ Collected {self._post_release_duration}s of post-release data.")
                                # Plot forces: before, during, and after release
                                self._plot_release_forces()
                                break
                        else:
                            # Fallback if auto_open_time wasn't set
                            import time as time_module
                            time_module.sleep(self._post_release_duration)
                            self._plot_release_forces()
                            break
                    
                    # Spin to get latest values (optimized: shorter timeout, fewer spins)
                    # Driver publishes at 100Hz, so 1-2 spins should be enough
                    for _ in range(2):  # Reduced from 5 to 2
                        executor.spin_once(timeout_sec=0.01)  # Reduced from 0.1s to 0.01s
                    
                    if (self.motor_currents is not None and self.joint_positions is not None):
                        current_time = time.time()
                        # Always check for auto-open (every iteration for fastest response)
                        if detect_changes:
                            # Check auto-open first (critical path)
                            was_triggered = self.auto_open_triggered  # Check state before
                            self._check_auto_open(
                                stall_torque, stall_current, baseline_forces, kt
                            )
                            # If auto-open was just triggered, spin executor immediately to send the message
                            if not was_triggered and self.auto_open_triggered:
                                # Force immediate processing of the publish
                                for _ in range(3):  # Extra spins to ensure message is sent
                                    executor.spin_once(timeout_sec=0.001)  # Very short timeout
                            # Only print at specified interval to reduce I/O overhead
                            if current_time - last_print_time >= print_interval:
                                self._display_forces_with_change_detection(
                                    stall_torque, stall_current, baseline_forces, change_threshold, kt
                                )
                                last_print_time = current_time
                        else:
                            # Only print at specified interval
                            if current_time - last_print_time >= print_interval:
                                self._display_forces(stall_torque, stall_current, kt)
                                last_print_time = current_time
                        
                        # If auto-open triggered, continue collecting post-release data
                        if self.auto_open_triggered:
                            if self._auto_open_time is not None:
                                time_since_open = time.time() - self._auto_open_time
                                if time_since_open >= self._post_release_duration:
                                    print(f"\n✓ Collected {self._post_release_duration}s of post-release data.")
                                    # Plot forces: before, during, and after release
                                    self._plot_release_forces()
                                    break
                            else:
                                # Fallback: wait and plot
                                import time as time_module
                                time_module.sleep(self._post_release_duration)
                                self._plot_release_forces()
                                break
                    
                    # Small sleep to prevent CPU spinning (reduced from 0.1s)
                    time.sleep(0.01)  # 10ms = 100Hz max update rate
                    iteration_count += 1
            except KeyboardInterrupt:
                print("\nStopped monitoring.")
        else:
            # Spin a few times to get the latest values
            for _ in range(20):
                executor.spin_once(timeout_sec=0.1)
                time.sleep(0.05)
                if (self.high_force is not None and self.low_force is not None and 
                    self.motor_currents is not None and self.joint_positions is not None):
                    break
            
            kt = stall_torque / stall_current
            self._display_forces(stall_torque, stall_current, kt)
        
        executor.remove_node(self)
    
    def _check_auto_open(self, stall_torque, stall_current, baseline_forces, kt):
        """Check if auto-open should trigger by comparing to forces within 1 second window"""
        import time
        
        # If monitoring 3rd joints only, get only Z force
        if self.monitor_3rd_joints_only:
            current_z_force = self._get_z_force_from_3rd_joints(stall_torque, stall_current, kt)
            if current_z_force is None:
                return
            # Create simplified force vector with only Z component
            current_forces = np.array([0.0, 0.0, current_z_force])
        else:
            current_forces = self._get_combined_force_cached(stall_torque, stall_current, kt,
                                                              use_only_3rd_joints=False)
            if current_forces is None:
                return
        
        current_time = time.time()
        auto_open_threshold = self.auto_open_threshold  # Use instance variable
        min_stabilization_time = 1.0  # Stabilization period (1.0s)
        min_baseline_collection_time = 0.5  # Additional time to collect baseline after stabilization (0.5s)
        baseline_samples = 10  # Use last 10 samples for baseline (0.1s at 100Hz) - reduced for faster response
        
        # Don't allow auto-open until baseline has stabilized
        if self._baseline_established_time is None:
            return
        
        time_since_baseline = current_time - self._baseline_established_time
        
        # During stabilization, don't add to history or check
        if time_since_baseline < min_stabilization_time:
            return
        
        # When stabilization period just completed, reset history to start fresh
        if not self._stabilization_complete:
            self._force_history = []
            self._plot_data = []  # Reset plot data too
            self._stabilization_complete = True
            self._baseline_collection_start = current_time  # Record when baseline collection starts
        
        # After stabilization, collect baseline data before allowing auto-open checks
        if not hasattr(self, '_baseline_collection_start'):
            self._baseline_collection_start = current_time
        
        time_since_baseline_collection = current_time - self._baseline_collection_start
        if time_since_baseline_collection < min_baseline_collection_time:
            # Still collecting baseline - add to history but don't check
            self._force_history.append((current_time, current_forces.copy()))
            self._plot_data.append((current_time, current_forces.copy()))
            return
        
        # Add current force to history (keep last 2 seconds for plotting)
        self._force_history.append((current_time, current_forces.copy()))
        
        # Store data for plotting
        # Before auto-open: keep last 2 seconds
        # After auto-open: keep all data until post-release period ends
        self._plot_data.append((current_time, current_forces.copy()))
        if not self.auto_open_triggered:
            # Before opening: keep rolling 2-second window
            plot_cutoff_time = current_time - 2.0
            self._plot_data = [(t, f) for t, f in self._plot_data if t >= plot_cutoff_time]
        # After opening: keep all data (don't trim)
        
        # Keep only recent history for baseline (last 0.1 seconds = ~10 samples at 100Hz)
        history_cutoff_time = current_time - 0.1
        self._force_history = [(t, f) for t, f in self._force_history if t >= history_cutoff_time]
        
        # Need at least baseline_samples for comparison
        if len(self._force_history) < baseline_samples:
            return
        
        # Compare current force to recent baseline (average of last baseline_samples)
        if not self.auto_open_triggered:
            # Calculate Z threshold
            if self.z_threshold_ratio is not None:
                z_threshold = auto_open_threshold * self.z_threshold_ratio
            elif self.monitor_3rd_joints_only:
                z_threshold = auto_open_threshold / 10.0  # Very sensitive for Z-only monitoring (0.0005 N default)
            else:
                z_threshold = auto_open_threshold / 5.0  # Z threshold is 1/5th the regular threshold
            
            # Calculate baseline as average of recent samples (excluding current)
            recent_forces = [f for _, f in self._force_history[-baseline_samples:-1]]
            baseline_force = np.mean(recent_forces, axis=0)
            
            # Compare current to baseline
            force_diff = current_forces - baseline_force
            change_magnitude = np.linalg.norm(force_diff)
            z_change = abs(force_diff[2])  # Z component change
            
            # Trigger if magnitude exceeds threshold OR Z change exceeds half threshold
            if change_magnitude >= auto_open_threshold or z_change >= z_threshold:
                trigger_reason = "magnitude" if change_magnitude >= auto_open_threshold else "Z-axis"
                # Publish open command immediately (critical path - no delays)
                self.set_grasp(False)
                self.auto_open_triggered = True
                self._auto_open_time = current_time  # Record when auto-open triggered
                self.get_logger().info(
                    f"Gripper opened automatically: force change {change_magnitude:.4f} N "
                    f"(Z: {z_change:.4f} N) detected via {trigger_reason} "
                    f"(compared to recent baseline)"
                )
    
    def _get_combined_force(self, stall_torque, stall_current):
        """Get the combined external force vector [Fx, Fy, Fz]"""
        kt = stall_torque / stall_current
        return self._get_combined_force_cached(stall_torque, stall_current, kt, 
                                                use_only_3rd_joints=self.monitor_3rd_joints_only)
    
    def _get_combined_force_cached(self, stall_torque, stall_current, kt, use_only_3rd_joints=False):
        """Get the combined external force vector [Fx, Fy, Fz] (optimized with pre-computed kt)
        
        Args:
            stall_torque: Stall torque for torque calculation
            stall_current: Stall current for torque calculation
            kt: Pre-computed torque constant
            use_only_3rd_joints: If True, only use currents from 3rd joints (F1M3, F2M3, F3M3)
                                 and set all other joint torques to 0
        """
        try:
            # Convert currents to torques (optimized: vectorized)
            currents = np.array(self.motor_currents)
            torques_magnitude = kt * np.abs(currents)
            torques_signed = np.where(currents >= 0, torques_magnitude, -torques_magnitude)
            joint_torques = torques_signed.tolist()
            
            # If only monitoring 3rd joints, zero out other joint torques
            if use_only_3rd_joints:
                # Indices: F1M3=2, F2M3=6, F3M3=10
                # Keep only these, set others to 0
                modified_torques = [0.0] * 12
                modified_torques[2] = joint_torques[2]   # F1M3
                modified_torques[6] = joint_torques[6]   # F2M3
                modified_torques[10] = joint_torques[10]  # F3M3
                joint_torques = modified_torques
            
            # Compute forces (with caching)
            jacobians = self._get_jacobians_cached()
            if jacobians is None:
                return None
                
            end_effector_forces = joint_torques_to_end_effector_forces(
                joint_torques, jacobians, compute_external=True
            )
            
            # Combined force (vectorized)
            combined = np.array([0.0, 0.0, 0.0])
            for f in end_effector_forces.values():
                combined += np.array(f)
            
            return combined
        except Exception as e:
            return None
    
    def _get_z_force_from_3rd_joints(self, stall_torque, stall_current, kt):
        """Get only the Z-component force from 3rd joints (F1M3, F2M3, F3M3)
        
        This extracts just the Z force contribution from the 3rd joints, which is what
        controls vertical grasping forces.
        
        Returns:
            Z force in Newtons (float), or None if data unavailable
        """
        try:
            # Convert currents to torques
            currents = np.array(self.motor_currents)
            torques_magnitude = kt * np.abs(currents)
            torques_signed = np.where(currents >= 0, torques_magnitude, -torques_magnitude)
            
            # Get only 3rd joint torques: F1M3=2, F2M3=6, F3M3=10
            tau_f1m3 = torques_signed[2]
            tau_f2m3 = torques_signed[6]
            tau_f3m3 = torques_signed[10]
            
            # Get Jacobians
            jacobians = self._get_jacobians_cached()
            if jacobians is None:
                return None
            
            # Extract Z component from each finger's 3rd joint contribution
            # For each finger, the Z force from joint 3 is: J[2, 2] * tau[2]
            z_force_total = 0.0
            
            # Finger 1: J1[2, 2] * tau_f1m3
            if 'F1_TIP' in jacobians:
                J1 = jacobians['F1_TIP']
                z_force_f1 = J1[2, 2] * tau_f1m3  # Z component from F1M3
                z_force_total += z_force_f1
            
            # Finger 2: J2[2, 2] * tau_f2m3
            if 'F2_TIP' in jacobians:
                J2 = jacobians['F2_TIP']
                z_force_f2 = J2[2, 2] * tau_f2m3  # Z component from F2M3
                z_force_total += z_force_f2
            
            # Finger 3: J3[2, 2] * tau_f3m3
            if 'F3_TIP' in jacobians:
                J3 = jacobians['F3_TIP']
                z_force_f3 = J3[2, 2] * tau_f3m3  # Z component from F3M3
                z_force_total += z_force_f3
            
            # Return negative (external force convention)
            return -z_force_total
            
        except Exception as e:
            return None
    
    def _get_jacobians_cached(self):
        """Get Jacobians with caching to avoid recomputation"""
        if self.joint_positions is None:
            return None
        
        # Check if we need to recompute
        if self._last_joint_positions is None:
            recompute = True
        else:
            # Check if joint positions changed significantly
            joint_diff = np.array(self.joint_positions) - np.array(self._last_joint_positions)
            max_diff = np.max(np.abs(joint_diff))
            recompute = max_diff > self._jacobian_cache_threshold
        
        if recompute:
            self._jacobian_cache = compute_jacobian_simple(self.joint_positions)
            self._last_joint_positions = self.joint_positions.copy()
        
        return self._jacobian_cache
    
    def _display_forces_with_change_detection(self, stall_torque, stall_current, baseline_forces, threshold, kt):
        """Display forces with change detection alerts and auto-open on force change"""
        import time
        
        # If monitoring 3rd joints only, get only Z force
        if self.monitor_3rd_joints_only:
            current_z_force = self._get_z_force_from_3rd_joints(stall_torque, stall_current, kt)
            if current_z_force is None:
                return
            
            # For 3rd-joint-only mode, we only care about Z force
            # Create a simplified force vector with only Z component
            current_forces = np.array([0.0, 0.0, current_z_force])
            
            # Baseline should also be Z-only if it exists
            if baseline_forces is not None:
                baseline_z = baseline_forces[2] if len(baseline_forces) >= 3 else 0.0
                baseline_forces = np.array([0.0, 0.0, baseline_z])
            else:
                baseline_forces = np.array([0.0, 0.0, 0.0])
        else:
            current_forces = self._get_combined_force_cached(stall_torque, stall_current, kt,
                                                              use_only_3rd_joints=False)
            if current_forces is None:
                return
        
        # Calculate change from baseline
        force_change = current_forces - baseline_forces
        change_magnitude = np.linalg.norm(force_change)
        
        # Check each axis for significant changes
        axes = ['X', 'Y', 'Z']
        detected_changes = []
        
        for i, axis in enumerate(axes):
            if abs(force_change[i]) > threshold:
                detected_changes.append((axis, force_change[i]))
        
        # Auto-open threshold: use instance variable
        auto_open_threshold = self.auto_open_threshold
        min_stabilization_time = 1.0  # Stabilization period (1.0s)
        min_baseline_collection_time = 0.5  # Additional time to collect baseline after stabilization (0.5s)
        baseline_samples = 10  # Use last 10 samples for baseline (0.1s at 100Hz) - reduced for faster response
        current_time = time.time()
        
        # Don't add to history or check during stabilization
        time_since_baseline = 0.0
        if self._baseline_established_time is not None:
            time_since_baseline = current_time - self._baseline_established_time
        
        # During stabilization, just display forces without checking
        if time_since_baseline < min_stabilization_time:
            # Display current forces (compact format)
            timestamp = time.strftime('%H:%M:%S')
            remaining = min_stabilization_time - time_since_baseline
            if self.monitor_3rd_joints_only:
                # Show only Z force for 3rd-joint-only mode
                print(f"[{timestamp}] Fz (3rd joints): {current_forces[2]:7.4f} N  "
                      f"|Δ|: {change_magnitude:6.3f} N  (stabilizing: {remaining:.1f}s remaining)")
            else:
                print(f"[{timestamp}] Fx: {current_forces[0]:7.4f} N  "
                      f"Fy: {current_forces[1]:7.4f} N  "
                      f"Fz: {current_forces[2]:7.4f} N  "
                      f"|Δ|: {change_magnitude:6.3f} N  (stabilizing: {remaining:.1f}s remaining)")
            return
        
        # When stabilization period just completed, reset history to start fresh
        if not self._stabilization_complete:
            self._force_history = []
            self._plot_data = []  # Reset plot data too
            self._stabilization_complete = True
            self._baseline_collection_start = current_time  # Record when baseline collection starts
        
        # After stabilization, collect baseline data before allowing auto-open checks
        if not hasattr(self, '_baseline_collection_start'):
            self._baseline_collection_start = current_time
        
        time_since_baseline_collection = current_time - self._baseline_collection_start
        if time_since_baseline_collection < min_baseline_collection_time:
            # Still collecting baseline - add to history but don't check
            self._force_history.append((current_time, current_forces.copy()))
            self._plot_data.append((current_time, current_forces.copy()))
            # Display current forces (compact format)
            timestamp = time.strftime('%H:%M:%S')
            remaining = min_baseline_collection_time - time_since_baseline_collection
            print(f"[{timestamp}] Fx: {current_forces[0]:7.4f} N  "
                  f"Fy: {current_forces[1]:7.4f} N  "
                  f"Fz: {current_forces[2]:7.4f} N  "
                  f"|Δ|: {change_magnitude:6.3f} N  (collecting baseline: {remaining:.1f}s remaining)")
            return
        
        # Add current force to history (keep last 0.1s for baseline)
        self._force_history.append((current_time, current_forces.copy()))
        
        # Store data for plotting
        # Before auto-open: keep last 2 seconds
        # After auto-open: keep all data until post-release period ends
        self._plot_data.append((current_time, current_forces.copy()))
        if not self.auto_open_triggered:
            # Before opening: keep rolling 2-second window
            plot_cutoff_time = current_time - 2.0
            self._plot_data = [(t, f) for t, f in self._plot_data if t >= plot_cutoff_time]
        # After opening: keep all data (don't trim)
        
        # Keep only recent history for baseline (last 0.1 seconds = ~10 samples at 100Hz)
        history_cutoff_time = current_time - 0.1
        self._force_history = [(t, f) for t, f in self._force_history if t >= history_cutoff_time]
        
        # Display current forces (compact format)
        timestamp = time.strftime('%H:%M:%S')
        if self.monitor_3rd_joints_only:
            # Show only Z force for 3rd-joint-only mode
            print(f"[{timestamp}] Fz (3rd joints): {current_forces[2]:7.4f} N  "
                  f"|Δ|: {change_magnitude:6.3f} N", end='')
        else:
            print(f"[{timestamp}] Fx: {current_forces[0]:7.4f} N  "
                  f"Fy: {current_forces[1]:7.4f} N  "
                  f"Fz: {current_forces[2]:7.4f} N  "
                  f"|Δ|: {change_magnitude:6.3f} N", end='')
        
        # Check for auto-open trigger by comparing to recent baseline
        auto_open_triggered_this_iteration = False
        # Calculate Z threshold
        if self.z_threshold_ratio is not None:
            z_threshold = auto_open_threshold * self.z_threshold_ratio
        elif self.monitor_3rd_joints_only:
            z_threshold = auto_open_threshold / 10.0  # Very sensitive for Z-only monitoring (0.0005 N default)
        else:
            z_threshold = auto_open_threshold / 2.0  # Z threshold is half the regular threshold
        
        # Don't allow auto-open until we have enough samples for baseline
        can_check_auto_open = (
            len(self._force_history) >= baseline_samples and
            not self.auto_open_triggered
        )
        
        if can_check_auto_open:
            # Calculate baseline as average of recent samples (excluding current)
            recent_forces = [f for _, f in self._force_history[-baseline_samples:-1]]
            baseline_force = np.mean(recent_forces, axis=0)
            
            # Compare current to baseline
            force_diff = current_forces - baseline_force
            change_magnitude_window = np.linalg.norm(force_diff)
            z_change = abs(force_diff[2])  # Z component change
            
            # Trigger if magnitude exceeds threshold OR Z change exceeds half threshold
            if change_magnitude_window >= auto_open_threshold:
                trigger_reason = f"magnitude ({change_magnitude_window:.4f} N >= {auto_open_threshold} N)"
            elif z_change >= z_threshold:
                trigger_reason = f"Z-axis ({z_change:.4f} N >= {z_threshold:.4f} N)"
            else:
                trigger_reason = None
            
            if trigger_reason:
                print(f"  🚨 AUTO-OPEN TRIGGERED (force change: {change_magnitude_window:.4f} N, Z: {z_change:.4f} N) via {trigger_reason}")
                self.set_grasp(False)  # Open the gripper
                self.auto_open_triggered = True
                self._auto_open_time = current_time  # Record when auto-open triggered
                auto_open_triggered_this_iteration = True
                self.get_logger().info(
                    f"Gripper opened automatically: force change {change_magnitude_window:.4f} N "
                    f"(Z: {z_change:.4f} N) detected via {trigger_reason} "
                    f"(compared to recent baseline)"
                )
                print(f"  📊 Collecting post-release data for {self._post_release_duration}s...")
        
        # Alert on significant changes (above user threshold) if auto-open didn't trigger
        if not auto_open_triggered_this_iteration:
            if detected_changes:
                change_strs = [f"{axis}: {delta:+.3f} N" for axis, delta in detected_changes]
                print(f"  ⚠️  DETECTED FORCE CHANGE in {', '.join([c.split(':')[0] for c in change_strs])} axis: {', '.join(change_strs)}")
            else:
                print()  # New line
    
    def _display_forces(self, stall_torque, stall_current, kt=None):
        """Internal method to display force information"""
        
        import time
        if kt is None:
            kt = stall_torque / stall_current
            
        print(f"\n=== Force/Torque Information [{time.strftime('%H:%M:%S')}] ===")
        print(f"High Force Threshold: {self.high_force if self.high_force is not None else 'N/A'}")
        print(f"Low Force Threshold: {self.low_force if self.low_force is not None else 'N/A'}")
        
        if self.motor_currents is not None:
            # Check if currents are changing
            max_current = max([abs(c) for c in self.motor_currents])
            print(f"Max motor current magnitude: {max_current:.4f} A")
            print("\n=== Motor Currents and Torques ===")
            print(f"Motor specs: Stall Torque = {stall_torque} Nm, No Load Speed = 65 RPM")
            print(f"Using stall current = {stall_current} A for torque calculation")
            print()
            joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4',
                          'F2M1', 'F2M2', 'F2M3', 'F2M4',
                          'F3M1', 'F3M2', 'F3M3', 'F3M4']
            
            print(f"{'Joint':<8} {'Current (A)':<12} {'Torque (Nm)':<12}")
            print("-" * 32)
            for i, (name, current) in enumerate(zip(joint_names, self.motor_currents)):
                torque = kt * abs(current)
                torque_signed = torque if current >= 0 else -torque
                print(f"{name:<8} {current:>10.3f}   {torque_signed:>10.4f}")
            
            print(f"\nNote: Torque calculated using Kt = {stall_torque}/{stall_current} = {kt:.4f} Nm/A")
            print("      To use a different stall current, use: --stall-current <value>")
            
            # Convert currents to torques (optimized)
            currents = np.array(self.motor_currents)
            torques_magnitude = kt * np.abs(currents)
            torques_signed = np.where(currents >= 0, torques_magnitude, -torques_magnitude)
            joint_torques = torques_signed.tolist()
            
            # Compute end-effector forces using Jacobian
            if self.joint_positions is not None:
                print("\n=== End-Effector Forces (using Jacobian) ===")
                try:
                    jacobians = self._get_jacobians_cached()
                    
                    # Compute EXTERNAL forces (forces being applied TO the gripper)
                    end_effector_forces = joint_torques_to_end_effector_forces(
                        joint_torques, jacobians, compute_external=True
                    )
                    
                    # Also compute motor forces for comparison
                    motor_forces = joint_torques_to_end_effector_forces(
                        joint_torques, jacobians, compute_external=False
                    )
                    
                    # Debug: Show raw motor currents to verify they're changing
                    max_current = max([abs(c) for c in self.motor_currents])
                    print(f"\nMotor Current Info:")
                    print(f"  Max current magnitude: {max_current:.4f} A")
                    print(f"  F1 currents: {[f'{c:.4f}' for c in self.motor_currents[0:4]]} A")
                    print(f"  F2 currents: {[f'{c:.4f}' for c in self.motor_currents[4:8]]} A")
                    print(f"  F3 currents: {[f'{c:.4f}' for c in self.motor_currents[8:12]]} A")
                    
                    print("\n" + "="*60)
                    print("EXTERNAL FORCES (forces being applied TO the gripper)")
                    print("="*60)
                    print("\nCoordinate Frame (base_link):")
                    print("  +X: Forward (toward Finger 1)")
                    print("  +Y: Left (toward Finger 2)")
                    print("  +Z: Up (out of gripper base)")
                    print("\nNote: Positive forces mean force is being applied in that direction.")
                    print("      When you pull on an object, forces should increase.")
                    
                    for tip_name, forces in end_effector_forces.items():
                        force_magnitude = np.linalg.norm(forces)
                        print(f"\n{tip_name} - External Forces (base frame):")
                        print(f"  Fx: {forces[0]:.4f} N")
                        print(f"  Fy: {forces[1]:.4f} N")
                        print(f"  Fz: {forces[2]:.4f} N")
                        print(f"  Magnitude: {force_magnitude:.4f} N")
                        print(f"  Tx: 0.0000 Nm (torque not computed)")
                        print(f"  Ty: 0.0000 Nm (torque not computed)")
                        print(f"  Tz: 0.0000 Nm (torque not computed)")
                    
                    # Combined external force (sum of all three fingers in base frame)
                    combined_Fx = sum([f[0] for f in end_effector_forces.values()])
                    combined_Fy = sum([f[1] for f in end_effector_forces.values()])
                    combined_Fz = sum([f[2] for f in end_effector_forces.values()])
                    combined_magnitude = math.sqrt(combined_Fx**2 + combined_Fy**2 + combined_Fz**2)
                    print(f"\n{'='*60}")
                    print(f"COMBINED EXTERNAL FORCE (sum of all fingers):")
                    print(f"{'='*60}")
                    print(f"  Fx: {combined_Fx:.4f} N")
                    print(f"  Fy: {combined_Fy:.4f} N")
                    print(f"  Fz: {combined_Fz:.4f} N")
                    print(f"  Total Magnitude: {combined_magnitude:.4f} N")
                    print(f"\nNote: This is the net external force being applied to the gripper.")
                    print(f"      When you pull on an object, this should increase.")
                    
                except Exception as e:
                    print(f"\nError computing end-effector forces: {e}")
                    print("Note: This is a simplified 2D model. For full 3D forces/torques,")
                    print("      use PyKDL with the complete URDF model.")
            else:
                print("\nNote: Joint positions not available. Cannot compute end-effector forces.")
                print("      Make sure the driver is publishing joint states.")
            
            return True
        else:
            print("Motor current values not available. Make sure the driver is running.")
            return False
        
    def set_joint_angles(self, angles):
        """Set all 12 joint angles (in radians)"""
        if len(angles) != 12:
            self.get_logger().error(f"Expected 12 angles, got {len(angles)}")
            return False
            
        msg = Float32MultiArray()
        msg.data = angles
        self.target_joint_pub.publish(msg)
        self.get_logger().info(f"Published joint angles: {[f'{a:.3f}' for a in angles]}")
        return True
    
    def set_grasp_mode(self, mode):
        """Set grasp mode (0=open, 1=3f, 2=F1F2, 3=F1F3, 4=F2F3, 5=parallel, 6=envelop)"""
        msg = Int32()
        msg.data = mode
        self.grasp_mode_pub.publish(msg)
        mode_names = {0: "open", 1: "3-finger", 2: "F1F2", 3: "F1F3", 4: "F2F3", 5: "parallel", 6: "envelop"}
        self.get_logger().info(f"Published grasp mode: {mode} ({mode_names.get(mode, 'unknown')})")
        return True
    
    def set_grasp(self, close):
        """Simple open/close (True=close, False=open)"""
        msg = Bool()
        msg.data = close
        # Publish immediately with best-effort delivery
        self.grasp_pub.publish(msg)
        # Force immediate processing by spinning executor briefly
        # This ensures the message is sent immediately rather than queued
        try:
            # If we have access to executor, spin it once to send the message
            from rclpy.executors import SingleThreadedExecutor
            # Note: This only works if called from within an executor context
            # For cross-node communication, the driver's executor will pick it up
            pass  # Executor spinning happens in the main loop
        except:
            pass
        self.get_logger().info(f"Published grasp: {'close' if close else 'open'}")
        return True
    
    def set_grasp_torque(self, torque):
        """Set the grasp torque/force limit
        
        Args:
            torque: Torque value (typically 0-100, check gripper documentation for exact range)
        """
        msg = Int32()
        msg.data = int(torque)
        self.grasp_torque_pub.publish(msg)
        self.get_logger().info(f"Published grasp torque: {torque}")
        return True
    
    def set_fixed_joints(self, fixed_state):
        """Set which motors should have fixed positions during grasping
        
        Args:
            fixed_state: List of 12 integers [0 or 1] for each motor
                        0 = free (motor can move)
                        1 = fixed (motor position is locked)
                        Order: [F1M1, F1M2, F1M3, F1M4, F2M1, F2M2, F2M3, F2M4, F3M1, F3M2, F3M3, F3M4]
        
        Example:
            # Fix first 3 motors of finger 1, leave others free
            controller.set_fixed_joints([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        """
        if len(fixed_state) != 12:
            self.get_logger().error(f"Expected 12 values, got {len(fixed_state)}")
            return False
        
        # Validate values are 0 or 1
        if not all(x in [0, 1] for x in fixed_state):
            self.get_logger().error("All values must be 0 (free) or 1 (fixed)")
            return False
        
        msg = Int16MultiArray()
        msg.data = [int(x) for x in fixed_state]
        self.fixed_joint_pub.publish(msg)
        
        # Create a readable description
        motor_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                      'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        fixed_motors = [motor_names[i] for i, val in enumerate(fixed_state) if val == 1]
        if fixed_motors:
            self.get_logger().info(f"Published fixed joints: {', '.join(fixed_motors)}")
        else:
            self.get_logger().info("Published fixed joints: all motors free")
        return True
    
    def disable_motors(self, motor_mask, preserve_enabled_gains=True):
        """Disable specific motors by setting their P and D gains to zero
        
        This prevents motors from producing any current/torque, even if they want to maintain position.
        The motors will be completely passive and can be moved freely.
        
        Args:
            motor_mask: List of 12 integers [0 or 1] for each motor
                       0 = motor enabled (normal operation)
                       1 = motor disabled (P and D gains set to 0, no current)
                       Order: [F1M1, F1M2, F1M3, F1M4, F2M1, F2M2, F2M3, F2M4, F3M1, F3M2, F3M3, F3M4]
            preserve_enabled_gains: If True, tries to preserve current gains for enabled motors (default: True)
        
        Example:
            # Disable all motors
            controller.disable_motors([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
            
            # Disable only F1M3
            controller.disable_motors([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        """
        if len(motor_mask) != 12:
            self.get_logger().error(f"Expected 12 values, got {len(motor_mask)}")
            return False
        
        # Validate values are 0 or 1
        if not all(x in [0, 1] for x in motor_mask):
            self.get_logger().error("All values must be 0 (enabled) or 1 (disabled)")
            return False
        
        # If we have current gains and want to preserve them, use those
        # Otherwise use default values for enabled motors
        if preserve_enabled_gains and self.current_gains is not None and len(self.current_gains) == 24:
            # Current gains are [12 P gains, 12 D gains]
            p_gains = list(self.current_gains[0:12])
            d_gains = list(self.current_gains[12:24])
            
            # Set disabled motors to 0
            for i, mask in enumerate(motor_mask):
                if mask == 1:  # Disabled
                    p_gains[i] = 0
                    d_gains[i] = 0
        else:
            # Use default gains for enabled motors (typical values)
            # P gain ~1000, D gain ~100 are typical defaults
            p_gains = [0 if mask == 1 else 1000 for mask in motor_mask]
            d_gains = [0 if mask == 1 else 100 for mask in motor_mask]
            if preserve_enabled_gains:
                self.get_logger().warn("Current gains not available, using default values for enabled motors")
        
        # Combine P and D gains (24 values total: 12 P gains + 12 D gains)
        combined_gains = p_gains + d_gains
        
        msg = Int16MultiArray()
        msg.data = [int(x) for x in combined_gains]
        self.gain_pub.publish(msg)
        
        # Create a readable description
        motor_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4', 
                      'F2M1', 'F2M2', 'F2M3', 'F2M4', 
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        disabled_motors = [motor_names[i] for i, val in enumerate(motor_mask) if val == 1]
        if disabled_motors:
            self.get_logger().info(f"Disabled motors (P/D gains set to 0): {', '.join(disabled_motors)}")
            self.get_logger().warn("WARNING: Disabled motors will not produce any current and can be moved freely!")
        else:
            self.get_logger().info("All motors enabled (normal operation)")
        return True
    
    def enable_3rd_joint_monitoring(self, fix_other_joints=False):
        """Enable force monitoring using only 3rd joints (F1M3, F2M3, F3M3)
        
        This mode:
        - Only uses currents from the 3rd joints for force calculation
        - Sets all other joint torques to 0 in force computation
        - Optionally fixes positions of other joints to keep them constant
        
        Args:
            fix_other_joints: If True, also send command to fix joints 1, 2, 4 (default: False)
                             This keeps those joints from moving during grasping
                             WARNING: Setting this to True will prevent normal grasping operation!
        """
        self.monitor_3rd_joints_only = True
        
        if fix_other_joints:
            # Fix joints 1, 2, 4 of each finger, leave joint 3 free
            # [F1M1, F1M2, F1M3, F1M4, F2M1, F2M2, F2M3, F2M4, F3M1, F3M2, F3M3, F3M4]
            fixed_state = [1, 1, 0, 1,  # Finger 1: fix M1, M2, M4, free M3
                          1, 1, 0, 1,  # Finger 2: fix M1, M2, M4, free M3
                          1, 1, 0, 1]  # Finger 3: fix M1, M2, M4, free M3
            self.set_fixed_joints(fixed_state)
            self.get_logger().info("Enabled 3rd-joint-only monitoring: Fixed joints 1, 2, 4, monitoring forces from joints 3")
            self.get_logger().warn("WARNING: Joints 1, 2, 4 are now fixed! This will prevent normal grasping.")
        else:
            self.get_logger().info("Enabled 3rd-joint-only monitoring: Only using 3rd joint currents for force calculation (all joints can still move)")
        
        return True
    
    def disable_3rd_joint_monitoring(self):
        """Disable 3rd-joint-only monitoring and return to monitoring all joints"""
        self.monitor_3rd_joints_only = False
        self.get_logger().info("Disabled 3rd-joint-only monitoring: Now monitoring all joints")
        return True
    
    def _plot_release_forces(self):
        """Plot force history before, during, and after release"""
        print("\n📊 Attempting to plot force data...")
        print(f"   Plot data points: {len(self._plot_data)}")
        
        if not MATPLOTLIB_AVAILABLE:
            print("\n⚠️  Matplotlib not available. Cannot plot forces.")
            print("   Install with: pip install matplotlib")
            return
        
        if len(self._plot_data) < 2:
            print(f"\n⚠️  Not enough force data to plot (have {len(self._plot_data)} points, need at least 2).")
            return
        
        try:
            # Find auto-open time in the data
            auto_open_idx = None
            if self._auto_open_time is not None:
                for i, (t, _) in enumerate(self._plot_data):
                    if t >= self._auto_open_time:
                        auto_open_idx = i
                        break
            
            # Extract data
            times = [t - self._plot_data[0][0] for t, _ in self._plot_data]  # Relative time from start
            fx_data = [f[0] for _, f in self._plot_data]
            fy_data = [f[1] for _, f in self._plot_data]
            fz_data = [f[2] for _, f in self._plot_data]
            magnitude_data = [np.linalg.norm(f) for _, f in self._plot_data]
            
            # Also compute absolute values (magnitudes) of each component
            fx_magnitude = [abs(f[0]) for _, f in self._plot_data]
            fy_magnitude = [abs(f[1]) for _, f in self._plot_data]
            fz_magnitude = [abs(f[2]) for _, f in self._plot_data]
            
            print(f"   Time range: {times[0]:.2f}s to {times[-1]:.2f}s")
            print(f"   Data points: {len(times)}")
            if auto_open_idx is not None:
                print(f"   Auto-open triggered at: {times[auto_open_idx]:.2f}s (index {auto_open_idx})")
            
            # Create plot with 3 panels
            fig, axes = plt.subplots(3, 1, figsize=(10, 12))
            
            # Plot 1: Individual force components (signed, can be negative)
            axes[0].plot(times, fx_data, 'r-', label='Fx', linewidth=2)
            axes[0].plot(times, fy_data, 'g-', label='Fy', linewidth=2)
            axes[0].plot(times, fz_data, 'b-', label='Fz', linewidth=2)
            axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
            # Mark auto-open time with vertical line
            if auto_open_idx is not None:
                axes[0].axvline(x=times[auto_open_idx], color='red', linestyle='--', linewidth=2, alpha=0.7, label='Auto-open triggered')
            axes[0].set_xlabel('Time (seconds)')
            axes[0].set_ylabel('Force (N)')
            axes[0].set_title('Force Components (Signed): Fx, Fy, Fz')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Plot 2: Magnitude of each component (always positive)
            axes[1].plot(times, fx_magnitude, 'r-', label='|Fx|', linewidth=2)
            axes[1].plot(times, fy_magnitude, 'g-', label='|Fy|', linewidth=2)
            axes[1].plot(times, fz_magnitude, 'b-', label='|Fz|', linewidth=2)
            # Mark auto-open time with vertical line
            if auto_open_idx is not None:
                axes[1].axvline(x=times[auto_open_idx], color='red', linestyle='--', linewidth=2, alpha=0.7, label='Auto-open triggered')
            axes[1].set_xlabel('Time (seconds)')
            axes[1].set_ylabel('Force Magnitude (N)')
            axes[1].set_title('Force Component Magnitudes: |Fx|, |Fy|, |Fz|')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # Plot 3: Total force magnitude
            axes[2].plot(times, magnitude_data, 'm-', label='|F| (Total)', linewidth=2)
            axes[2].axhline(y=0.005, color='r', linestyle='--', alpha=0.5, label='Auto-open threshold (0.005 N)')
            axes[2].axhline(y=0.0025, color='orange', linestyle='--', alpha=0.5, label='Z-axis threshold (0.0025 N)')
            # Mark auto-open time with vertical line
            if auto_open_idx is not None:
                axes[2].axvline(x=times[auto_open_idx], color='red', linestyle='--', linewidth=2, alpha=0.7, label='Auto-open triggered')
            axes[2].set_xlabel('Time (seconds)')
            axes[2].set_ylabel('Force Magnitude (N)')
            axes[2].set_title('Total Force Magnitude: |F| = sqrt(Fx² + Fy² + Fz²)')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save plot to file as backup
            import os
            import time as time_module
            plot_filename = f"/tmp/gripper_force_plot_{int(time_module.time())}.png"
            try:
                plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
                print(f"   ✓ Plot saved to: {plot_filename}")
            except Exception as save_error:
                print(f"   ⚠️  Could not save plot: {save_error}")
            
            print("\n📊 Displaying force plot (close window to continue)...")
            try:
                # Use interactive backend if available
                import matplotlib
                if matplotlib.get_backend() == 'Agg':
                    # Non-interactive backend, just save
                    print("   ⚠️  Non-interactive backend detected. Plot saved to file only.")
                    print(f"   View with: xdg-open {plot_filename}")
                else:
                    plt.show(block=True)  # Blocking to keep plot open
                    print("   ✓ Plot window closed.")
            except Exception as show_error:
                print(f"   ⚠️  Could not display plot: {show_error}")
                print(f"   Plot saved to: {plot_filename}")
            
        except Exception as e:
            import traceback
            print(f"\n⚠️  Error plotting forces: {e}")
            print(f"   Traceback: {traceback.format_exc()}")


def deg_to_rad(degrees):
    """Convert degrees to radians"""
    return degrees * math.pi / 180.0


def current_to_torque(current, stall_torque=9.8, stall_current=10.0):
    """
    Convert motor current to torque using motor specifications.
    
    Args:
        current: Motor current in Amperes
        stall_torque: Stall torque in Nm (default: 9.8 Nm, gives Kt=0.98 Nm/A)
        stall_current: Stall current in Amperes (default: 10.0 A, typical for small DC motors)
    
    Returns:
        Torque in Nm
    """
    # Torque constant Kt = Stall Torque / Stall Current
    # Default: Kt = 9.8 / 10.0 = 0.98 Nm/A
    kt = stall_torque / stall_current
    # Torque = Kt * Current (linear relationship for DC motors)
    torque = kt * abs(current)  # Use absolute value, direction handled separately
    return torque


def compute_jacobian_simple(joint_positions):
    """
    Compute a simplified Jacobian for the 3-finger gripper.
    This is a simplified approach - for accurate results, use PyKDL with the full URDF.
    
    Coordinate Frame (base_link):
    - +X: Forward (toward Finger 1)
    - +Y: Left (toward Finger 2) 
    - +Z: Up (out of gripper base)
    
    Args:
        joint_positions: List of 12 joint positions in radians
    
    Returns:
        Dictionary with 3D Jacobians for each finger tip (3x4 matrices for [Fx, Fy, Fz])
    """
    # Optimization: Use numpy for vectorized operations
    q = np.array(joint_positions)
    
    # Link lengths (from URDF)
    L1, L2, L3, L4 = 0.0265, 0.02022, 0.03136, 0.0434
    L1_f3 = math.sqrt(0.01334**2 + 0.023**2)  # Combined first link for F3
    
    # Base orientations from URDF (fixed offsets from base_link)
    # F1M1: rpy="0 0 0" -> 0°
    # F2M1: rpy="0 0 -3.14" -> -π (approximately -180°)
    # F3M1: rpy="0 0 -3.14" -> -π (approximately -180°)
    # Note: The actual first joint angles (q[0], q[4], q[8]) are added to these base orientations
    base_rot_f1 = 0.0  # Finger 1 base rotation
    base_rot_f2 = -math.pi  # Finger 2 base rotation (from URDF)
    base_rot_f3 = -math.pi  # Finger 3 base rotation (from URDF)
    
    pitch = -1.5708  # ~-90 degrees pitch for M2 and M3
    
    jacobians = {}
    
    # Finger 1 (in XY plane, along +X axis from base)
    # q[0] is the actual first joint angle (rotation from base orientation)
    q1_base = base_rot_f1 + q[0]  # Total base angle = base orientation + joint angle
    q1, q2, q3, q4 = q[0:4]
    
    # Pre-compute joint angle sums (used multiple times)
    # For Finger 1, the base rotation is 0, so we use q1 directly
    q12 = q1 + q2
    q123 = q12 + q3
    q1234 = q123 + q4
    
    # Vectorized sin/cos computation
    sin_q1 = np.sin(q1)
    cos_q1 = np.cos(q1)
    sin_q12 = np.sin(q12)
    cos_q12 = np.cos(q12)
    sin_q123 = np.sin(q123)
    cos_q123 = np.cos(q123)
    sin_q1234 = np.sin(q1234)
    cos_q1234 = np.cos(q1234)
    
    J1 = np.zeros((3, 4))
    # X component
    J1[0, 0] = -L1*sin_q1 - L2*sin_q12 - L3*sin_q123 - L4*sin_q1234
    J1[0, 1] = -L2*sin_q12 - L3*sin_q123 - L4*sin_q1234
    J1[0, 2] = -L3*sin_q123 - L4*sin_q1234
    J1[0, 3] = -L4*sin_q1234
    # Y component
    J1[1, 0] = L1*cos_q1 + L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J1[1, 1] = L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J1[1, 2] = L3*cos_q123 + L4*cos_q1234
    J1[1, 3] = L4*cos_q1234
    # Z component
    J1[2, 0] = 0.0
    J1[2, 1] = L2*np.sin(pitch + q2)
    J1[2, 2] = L3*np.sin(pitch + q3)
    J1[2, 3] = 0.0
    
    jacobians['F1_TIP'] = J1
    
    # Finger 2 (base rotation from URDF: -π, plus actual joint angle q[4])
    q1, q2, q3, q4 = q[4:8]
    # Total base angle = base orientation + joint angle
    q1_total = base_rot_f2 + q1  # This accounts for both base orientation and joint movement
    q12 = q1_total + q2
    q123 = q12 + q3
    q1234 = q123 + q4
    
    sin_q1_rot = np.sin(q1_total)
    cos_q1_rot = np.cos(q1_total)
    sin_q12 = np.sin(q12)
    cos_q12 = np.cos(q12)
    sin_q123 = np.sin(q123)
    cos_q123 = np.cos(q123)
    sin_q1234 = np.sin(q1234)
    cos_q1234 = np.cos(q1234)
    
    J2 = np.zeros((3, 4))
    # X component
    J2[0, 0] = L1*sin_q1_rot + L2*sin_q12 + L3*sin_q123 + L4*sin_q1234
    J2[0, 1] = L2*sin_q12 + L3*sin_q123 + L4*sin_q1234
    J2[0, 2] = L3*sin_q123 + L4*sin_q1234
    J2[0, 3] = L4*sin_q1234
    # Y component
    J2[1, 0] = L1*cos_q1_rot + L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J2[1, 1] = L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J2[1, 2] = L3*cos_q123 + L4*cos_q1234
    J2[1, 3] = L4*cos_q1234
    # Z component
    J2[2, 0] = 0.0
    J2[2, 1] = L2*np.sin(pitch + q2)
    J2[2, 2] = L3*np.sin(pitch + q3)
    J2[2, 3] = 0.0
    
    jacobians['F2_TIP'] = J2
    
    # Finger 3 (base rotation from URDF: -π, plus actual joint angle q[8])
    q1, q2, q3, q4 = q[8:12]
    # Total base angle = base orientation + joint angle
    q1_total = base_rot_f3 + q1  # This accounts for both base orientation and joint movement
    q12 = q1_total + q2
    q123 = q12 + q3
    q1234 = q123 + q4
    
    sin_q1_rot = np.sin(q1_total)
    cos_q1_rot = np.cos(q1_total)
    sin_q12 = np.sin(q12)
    cos_q12 = np.cos(q12)
    sin_q123 = np.sin(q123)
    cos_q123 = np.cos(q123)
    sin_q1234 = np.sin(q1234)
    cos_q1234 = np.cos(q1234)
    
    J3 = np.zeros((3, 4))
    # X component
    J3[0, 0] = L1_f3*sin_q1_rot + L2*sin_q12 + L3*sin_q123 + L4*sin_q1234
    J3[0, 1] = L2*sin_q12 + L3*sin_q123 + L4*sin_q1234
    J3[0, 2] = L3*sin_q123 + L4*sin_q1234
    J3[0, 3] = L4*sin_q1234
    # Y component
    J3[1, 0] = L1_f3*cos_q1_rot + L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J3[1, 1] = L2*cos_q12 + L3*cos_q123 + L4*cos_q1234
    J3[1, 2] = L3*cos_q123 + L4*cos_q1234
    J3[1, 3] = L4*cos_q1234
    # Z component
    J3[2, 0] = 0.0
    J3[2, 1] = L2*np.sin(pitch + q2)
    J3[2, 2] = L3*np.sin(pitch + q3)
    J3[2, 3] = 0.0
    
    jacobians['F3_TIP'] = J3
    
    return jacobians


def joint_torques_to_end_effector_forces(joint_torques, jacobians, compute_external=True):
    """
    Convert joint torques to end-effector forces using the Jacobian.
    
    The relationship is:
    - F_motor = J @ tau (force motors are applying)
    - F_external = -F_motor (force being applied TO the gripper from outside)
    
    When you pull on an object, the motors resist by applying force in the opposite direction.
    So the external force (what you're applying) is the negative of the motor force.
    
    Args:
        joint_torques: List of 12 joint torques in Nm (from motor currents)
        jacobians: Dictionary of Jacobian matrices for each finger tip
        compute_external: If True, return external forces (negative of motor forces)
                         If False, return motor forces
    
    Returns:
        Dictionary of end-effector forces for each finger tip [Fx, Fy, Fz]
        If compute_external=True, these are the forces being applied TO the gripper
    """
    forces = {}
    
    # For each finger
    finger_torques = [
        joint_torques[0:4],   # F1
        joint_torques[4:8],   # F2
        joint_torques[8:12]   # F3
    ]
    
    finger_names = ['F1_TIP', 'F2_TIP', 'F3_TIP']
    
    for i, name in enumerate(finger_names):
        if name not in jacobians:
            continue
        jac = jacobians[name]
        # Convert to numpy array
        tau = np.array(finger_torques[i])  # Shape: (4,)
        
        # Compute force the motors are applying: F_motor = J @ tau
        # J is (3, 4), tau is (4,), so F_motor is (3,)
        F_motor = jac @ tau  # (3, 4) @ (4,) = (3,) gives [Fx, Fy, Fz]
        
        # External force is opposite of motor force (when motors resist, external force is applied)
        if compute_external:
            F = -F_motor  # External force = -Motor force
        else:
            F = F_motor   # Motor force
        
        forces[name] = F
    
    return forces


def parse_angles(args, logger=None):
    """Parse angle arguments - can be individual or all at once"""
    if args.all:
        # All joints to the same angle
        angle_rad = deg_to_rad(args.all)
        return [angle_rad] * 12
    
    if args.joints:
        # Individual joint angles
        angles = [0.0] * 12
        for joint_spec in args.joints:
            if ':' not in joint_spec:
                if logger:
                    logger.error(f"Invalid joint specification: {joint_spec}. Use format 'joint:angle'")
                else:
                    print(f"ERROR: Invalid joint specification: {joint_spec}. Use format 'joint:angle'")
                return None
            joint_name, angle_str = joint_spec.split(':', 1)
            try:
                angle_deg = float(angle_str)
                angle_rad = deg_to_rad(angle_deg)
            except ValueError:
                if logger:
                    logger.error(f"Invalid angle: {angle_str}")
                else:
                    print(f"ERROR: Invalid angle: {angle_str}")
                return None
            
            # Map joint names to indices
            joint_map = {
                'F1M1': 0, 'F1M2': 1, 'F1M3': 2, 'F1M4': 3,
                'F2M1': 4, 'F2M2': 5, 'F2M3': 6, 'F2M4': 7,
                'F3M1': 8, 'F3M2': 9, 'F3M3': 10, 'F3M4': 11
            }
            
            if joint_name not in joint_map:
                if logger:
                    logger.error(f"Unknown joint: {joint_name}. Valid joints: {list(joint_map.keys())}")
                else:
                    print(f"ERROR: Unknown joint: {joint_name}. Valid joints: {list(joint_map.keys())}")
                return None
            
            angles[joint_map[joint_name]] = angle_rad
        
        return angles
    
    if args.angles:
        # Direct list of 12 angles (in degrees)
        try:
            angles_deg = [float(a) for a in args.angles]
            if len(angles_deg) != 12:
                if logger:
                    logger.error(f"Expected 12 angles, got {len(angles_deg)}")
                else:
                    print(f"ERROR: Expected 12 angles, got {len(angles_deg)}")
                return None
            return [deg_to_rad(a) for a in angles_deg]
        except ValueError as e:
            if logger:
                logger.error(f"Invalid angle value: {e}")
            else:
                print(f"ERROR: Invalid angle value: {e}")
            return None
    
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Control DELTO 3F Gripper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Set all joints to 30 degrees
  python3 control_gripper.py --all 30

  # Set specific joints
  python3 control_gripper.py --joints F1M1:45 F1M2:30 F2M1:45

  # Set all 12 joints (in degrees)
  python3 control_gripper.py --angles 0 0 0 0 30 30 30 30 0 0 0 0

  # Use grasp mode (3-finger grasp)
  python3 control_gripper.py --grasp-mode 1

  # Simple open/close
  python3 control_gripper.py --close
  python3 control_gripper.py --open

  # Read force values
  python3 control_gripper.py --force

  # Lock all joints in current position
  python3 control_gripper.py --lock-all

  # Unlock all joints (allow movement)
  python3 control_gripper.py --unlock-all

  # Disable all motors (no current, completely passive)
  python3 control_gripper.py --disable-all-motors

  # Re-enable all motors (restore P/D gains)
  python3 control_gripper.py --enable-all-motors

  # Disable specific motors (F1M3 only - no current will be produced)
  python3 control_gripper.py --disable-motors 0 0 1 0 0 0 0 0 0 0 0 0

  # Set fixed joints (fix first 3 motors of finger 1, leave others free)
  python3 control_gripper.py --fixed-joints 1 1 1 0 0 0 0 0 0 0 0 0

  # Set grasp torque
  python3 control_gripper.py --grasp-torque 50

  # Monitor forces using only 3rd joints (monitors F1M3, F2M3, F3M3)
  python3 control_gripper.py --3rd-joint-only --force-detect

  # Use very small Z threshold for sensitive detection (e.g., 0.0001 N)
  python3 control_gripper.py --3rd-joint-only --force-detect --z-threshold-ratio 0.02

  # Customize auto-open threshold
  python3 control_gripper.py --3rd-joint-only --force-detect --auto-open-threshold 0.001
        """
    )
    
    # Joint control options
    joint_group = parser.add_mutually_exclusive_group()
    joint_group.add_argument('--all', type=float, metavar='ANGLE',
                            help='Set all joints to the same angle (degrees)')
    joint_group.add_argument('--joints', nargs='+', metavar='JOINT:ANGLE',
                            help='Set specific joints (e.g., F1M1:45 F1M2:30)')
    joint_group.add_argument('--angles', nargs=12, type=float, metavar='ANGLE',
                            help='Set all 12 joints (degrees): F1M1 F1M2 F1M3 F1M4 F2M1 F2M2 F2M3 F2M4 F3M1 F3M2 F3M3 F3M4')
    
    # Grasp mode options
    grasp_group = parser.add_mutually_exclusive_group()
    grasp_group.add_argument('--grasp-mode', type=int, metavar='MODE',
                            choices=[0, 1, 2, 3, 4, 5, 6],
                            help='Grasp mode: 0=open, 1=3f, 2=F1F2, 3=F1F3, 4=F2F3, 5=parallel, 6=envelop')
    grasp_group.add_argument('--close', action='store_true',
                            help='Close gripper (grasp)')
    grasp_group.add_argument('--open', action='store_true',
                            help='Open gripper')
    grasp_group.add_argument('--force', action='store_true',
                            help='Read and display force values')
    grasp_group.add_argument('--force-continuous', action='store_true',
                            help='Continuously read and display force values (updates every 100ms)')
    grasp_group.add_argument('--force-detect', action='store_true',
                            help='Monitor forces and detect significant changes (alerts when forces change)')
    
    parser.add_argument('--stall-current', type=float, default=10.0, metavar='A',
                       help='Stall current in Amperes for torque calculation (default: 10.0 A)')
    parser.add_argument('--stall-torque', type=float, default=0.92, metavar='Nm',
                       help='Stall torque in Nm (default: 0.92 Nm)')
    parser.add_argument('--force-threshold', type=float, default=0.5, metavar='N',
                       help='Force change threshold in Newtons for detection (default: 0.5 N)')
    parser.add_argument('--auto-open-threshold', type=float, default=0.005, metavar='N',
                       help='Auto-open threshold in Newtons (default: 0.005 N). When force change exceeds this, gripper opens automatically.')
    parser.add_argument('--z-threshold-ratio', type=float, default=None, metavar='RATIO',
                       help='Z threshold as fraction of auto-open threshold (default: 1/10 for 3rd-joint-only, 1/5 otherwise). Smaller = more sensitive.')
    parser.add_argument('--grasp-torque', type=int, metavar='TORQUE',
                       help='Set grasp torque/force limit (typically 0-100, check documentation)')
    parser.add_argument('--fixed-joints', nargs=12, type=int, metavar='STATE',
                       help='Set fixed joint states (12 values: 0=free, 1=fixed). Order: F1M1 F1M2 F1M3 F1M4 F2M1 F2M2 F2M3 F2M4 F3M1 F3M2 F3M3 F3M4')
    parser.add_argument('--lock-all', action='store_true',
                       help='Lock all joints in their current position (sets all joints to fixed)')
    parser.add_argument('--unlock-all', action='store_true',
                       help='Unlock all joints (sets all joints to free)')
    parser.add_argument('--disable-motors', nargs=12, type=int, metavar='STATE',
                       help='Disable motors by setting P/D gains to zero (12 values: 0=enabled, 1=disabled). Disabled motors produce no current. Order: F1M1 F1M2 F1M3 F1M4 F2M1 F2M2 F2M3 F2M4 F3M1 F3M2 F3M3 F3M4')
    parser.add_argument('--disable-all-motors', action='store_true',
                       help='Disable all motors (set all P/D gains to zero - motors will be completely passive)')
    parser.add_argument('--enable-all-motors', action='store_true',
                       help='Re-enable all motors (restore P/D gains to previous values or defaults: P=1000, D=100)')
    parser.add_argument('--3rd-joint-only', dest='third_joint_only', action='store_true',
                       help='Enable 3rd-joint-only force monitoring (only uses F1M3, F2M3, F3M3 currents for force calculation). All joints can still move normally. Can be combined with --force-detect or --force-continuous')
    
    args = parser.parse_args()
    
    # Initialize ROS2
    rclpy.init()
    
    try:
        controller = GripperController()
        
        # Enable 3rd-joint-only monitoring if requested (can be combined with force commands)
        # NOTE: This only affects force monitoring, NOT joint movement (joints can still move normally)
        if args.third_joint_only:
            controller.enable_3rd_joint_monitoring(fix_other_joints=False)
        
        # Handle different command types
        if args.all or args.joints or args.angles:
            angles = parse_angles(args, controller)
            if angles is None:
                return 1
            controller.set_joint_angles(angles)
        elif args.grasp_mode is not None:
            controller.set_grasp_mode(args.grasp_mode)
        elif args.close:
            controller.set_grasp(True)
        elif args.open:
            controller.set_grasp(False)
        elif args.force:
            controller.read_force(stall_torque=args.stall_torque, stall_current=args.stall_current, 
                                 continuous=False, detect_changes=False,
                                 auto_open_threshold=args.auto_open_threshold,
                                 z_threshold_ratio=args.z_threshold_ratio)
        elif args.force_continuous:
            controller.read_force(stall_torque=args.stall_torque, stall_current=args.stall_current, 
                                continuous=True, detect_changes=False,
                                auto_open_threshold=args.auto_open_threshold,
                                z_threshold_ratio=args.z_threshold_ratio)
        elif args.force_detect:
            controller.read_force(stall_torque=args.stall_torque, stall_current=args.stall_current, 
                                continuous=True, detect_changes=True, change_threshold=args.force_threshold,
                                auto_open_threshold=args.auto_open_threshold,
                                z_threshold_ratio=args.z_threshold_ratio)
        elif args.grasp_torque is not None:
            controller.set_grasp_torque(args.grasp_torque)
        elif args.lock_all:
            # Lock all joints
            controller.set_fixed_joints([1] * 12)
            print("All joints are now locked in position")
        elif args.unlock_all:
            # Unlock all joints
            controller.set_fixed_joints([0] * 12)
            print("All joints are now unlocked (free to move)")
        elif args.disable_all_motors:
            # Disable all motors (set gains to zero)
            controller.disable_motors([1] * 12)
            print("All motors are now disabled (no current will be produced)")
        elif args.enable_all_motors:
            # Re-enable all motors (restore gains)
            controller.disable_motors([0] * 12)
            print("All motors are now enabled (P/D gains restored)")
        elif args.disable_motors is not None:
            # Validate that all values are 0 or 1
            if not all(x in [0, 1] for x in args.disable_motors):
                print("Error: All disable_motors values must be 0 (enabled) or 1 (disabled)")
                return 1
            controller.disable_motors(args.disable_motors)
        elif args.fixed_joints is not None:
            # Validate that all values are 0 or 1
            if not all(x in [0, 1] for x in args.fixed_joints):
                print("Error: All fixed joint values must be 0 (free) or 1 (fixed)")
                return 1
            controller.set_fixed_joints(args.fixed_joints)
        else:
            parser.print_help()
            return 1
        
        # Give time for message to be published
        import time
        time.sleep(0.1)
        
    finally:
        rclpy.shutdown()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
