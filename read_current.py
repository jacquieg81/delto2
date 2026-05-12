#!/usr/bin/env python3
"""
Simple script to read and display motor currents from DELTO 3F gripper.
This is a lightweight alternative to control_gripper.py --force for just reading currents.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time
import sys
import matplotlib.pyplot as plt
import numpy as np


class CurrentReader(Node):
    def __init__(self):
        super().__init__('current_reader')
        self.motor_currents = None
        self.motor_current_sub = self.create_subscription(
            Float32MultiArray, 
            'gripper/status/motor_current', 
            self.motor_current_callback, 
            10
        )
        self.get_logger().info('Waiting for motor current data...')

    def motor_current_callback(self, msg):
        """Callback for motor current messages"""
        self.motor_currents = msg.data

    def read_once(self):
        """Read and display current values once"""
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self)
        
        # Wait for data
        timeout = 5.0
        start_time = time.time()
        while self.motor_currents is None and (time.time() - start_time) < timeout:
            executor.spin_once(timeout_sec=0.1)
        
        if self.motor_currents is None:
            print("ERROR: No motor current data received. Make sure the driver is running.")
            return False
        
        # Display currents
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4',
                      'F2M1', 'F2M2', 'F2M3', 'F2M4',
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        print("\n=== Motor Currents (Amperes) ===")
        print(f"{'Joint':<8} {'Current (A)':<15} {'Abs (A)':<12}")
        print("-" * 35)
        for name, current in zip(joint_names, self.motor_currents):
            print(f"{name:<8} {current:>13.4f}   {abs(current):>10.4f}")
        
        max_current = max([abs(c) for c in self.motor_currents])
        print(f"\nMax current magnitude: {max_current:.4f} A")
        
        return True

    def read_continuous(self, interval=0.1):
        """Continuously read and display current values"""
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self)
        
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4',
                      'F2M1', 'F2M2', 'F2M3', 'F2M4',
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        print("Reading motor currents continuously (Ctrl+C to stop)...")
        print(f"{'Time':<10} {'Joint':<8} {'Current (A)':<15} {'Abs (A)':<12}")
        print("-" * 45)
        
        try:
            while True:
                executor.spin_once(timeout_sec=interval)
                
                if self.motor_currents is not None:
                    timestamp = time.strftime('%H:%M:%S')
                    for name, current in zip(joint_names, self.motor_currents):
                        print(f"{timestamp:<10} {name:<8} {current:>13.4f}   {abs(current):>10.4f}")
                    max_current = max([abs(c) for c in self.motor_currents])
                    print(f"{'':<10} {'MAX':<8} {'':<13}   {max_current:>10.4f}")
                    print("-" * 45)
                
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopped by user")

    def record_and_plot(self, joint_name, duration=5.0, interval=0.01):
        """Record current for a specific joint for specified duration and plot"""
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self)
        
        joint_names = ['F1M1', 'F1M2', 'F1M3', 'F1M4',
                      'F2M1', 'F2M2', 'F2M3', 'F2M4',
                      'F3M1', 'F3M2', 'F3M3', 'F3M4']
        
        # Find joint index
        try:
            joint_index = joint_names.index(joint_name.upper())
        except ValueError:
            print(f"ERROR: Invalid joint name '{joint_name}'")
            print(f"Valid joints: {', '.join(joint_names)}")
            return False
        
        # Wait for initial data
        timeout = 5.0
        start_time = time.time()
        while self.motor_currents is None and (time.time() - start_time) < timeout:
            executor.spin_once(timeout_sec=0.1)
        
        if self.motor_currents is None:
            print("ERROR: No motor current data received. Make sure the driver is running.")
            return False
        
        print(f"Recording current for joint {joint_name} for {duration} seconds...")
        print("Starting recording...")
        
        # Record data
        times = []
        currents = []
        start_recording = time.time()
        
        while (time.time() - start_recording) < duration:
            executor.spin_once(timeout_sec=interval)
            
            if self.motor_currents is not None:
                elapsed = time.time() - start_recording
                times.append(elapsed)
                currents.append(self.motor_currents[joint_index])
            
            time.sleep(interval)
        
        if len(times) == 0:
            print("ERROR: No data recorded")
            return False
        
        print(f"Recorded {len(times)} samples")
        print(f"Current range: {min(currents):.4f} A to {max(currents):.4f} A")
        print(f"Mean current: {np.mean(currents):.4f} A")
        print(f"Std deviation: {np.std(currents):.4f} A")
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(times, currents, 'b-', linewidth=1.5, label=f'{joint_name} Current')
        plt.xlabel('Time (seconds)', fontsize=12)
        plt.ylabel('Current (Amperes)', fontsize=12)
        plt.title(f'Motor Current for {joint_name} (Recorded for {duration}s)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        
        # Add statistics text
        stats_text = f'Mean: {np.mean(currents):.4f} A\nStd: {np.std(currents):.4f} A\nMin: {min(currents):.4f} A\nMax: {max(currents):.4f} A'
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.show()
        
        return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Read motor currents from DELTO 3F gripper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Read once
  ros2 run delto_3f_driver read_current

  # Read continuously (updates every 0.1s)
  ros2 run delto_3f_driver read_current --continuous

  # Read continuously with custom interval (0.5s)
  ros2 run delto_3f_driver read_current --continuous --interval 0.5

  # Record and plot a specific joint for 5 seconds
  ros2 run delto_3f_driver read_current --record F1M3

  # Record and plot with custom duration (10 seconds)
  ros2 run delto_3f_driver read_current --record F2M1 --duration 10

Valid joint names: F1M1, F1M2, F1M3, F1M4, F2M1, F2M2, F2M3, F2M4, F3M1, F3M2, F3M3, F3M4
        """
    )
    parser.add_argument('--continuous', action='store_true',
                       help='Continuously read and display currents')
    parser.add_argument('--interval', type=float, default=0.1,
                       help='Update interval in seconds for continuous mode (default: 0.1)')
    parser.add_argument('--record', type=str, metavar='JOINT',
                       help='Record and plot current for specified joint (e.g., F1M3)')
    parser.add_argument('--duration', type=float, default=5.0,
                       help='Recording duration in seconds (default: 5.0)')
    
    args = parser.parse_args()
    
    rclpy.init()
    
    try:
        reader = CurrentReader()
        
        if args.record:
            success = reader.record_and_plot(args.record, duration=args.duration)
            sys.exit(0 if success else 1)
        elif args.continuous:
            reader.read_continuous(interval=args.interval)
        else:
            success = reader.read_once()
            sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()

