import sys
import os
import time
import threading
import csv
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP

class Finger1DataCollector:
    """
    Finger 1 Data Collection Script
    
    This script moves Finger 1 (Motor1-4) through various positions and logs data to CSV.
    
    CSV FILE FORMAT:
    ================
    Filename: finger1_data_YYYYMMDD_HHMMSS.csv (e.g., finger1_data_20260219_143052.csv)
    Sampling Rate: 100Hz (every 0.01 seconds)
    
    COLUMNS:
    --------
    1. timestamp (float): Time in seconds since data collection started
    
    2-5. Motor Positions (float): Actual measured positions from encoders
        - motor1_pos: Motor 1 position in degrees (base joint, -80° to 80°)
        - motor2_pos: Motor 2 position in degrees (-100° to 100°)
        - motor3_pos: Motor 3 position in degrees (-5° to 140°)
        - motor4_pos: Motor 4 position in degrees (fingertip, -75° to 115°)
    
    6-9. Motor Currents (float): Actual measured currents from motors
        - motor1_curr: Motor 1 current in Amps
        - motor2_curr: Motor 2 current in Amps
        - motor3_curr: Motor 3 current in Amps
        - motor4_curr: Motor 4 current in Amps
    
    10-13. Target Positions (float): Commanded target positions
        - target_motor1: Commanded position for Motor 1 in degrees
        - target_motor2: Commanded position for Motor 2 in degrees
        - target_motor3: Commanded position for Motor 3 in degrees
        - target_motor4: Commanded position for Motor 4 in degrees
    
    USAGE:
    ======
    The CSV can be analyzed to:
    - Compare actual vs. target positions (position tracking error)
    - Analyze current draw at different positions
    - Identify motor dynamics and response characteristics
    - Detect anomalies or unusual behavior
    - Train machine learning models for gripper control
    
    Example row:
    2.5430,45.2341,-23.5612,78.9234,12.4567,0.3421,0.5234,0.4123,0.2891,45.0000,-25.0000,80.0000,15.0000
    """
    
    def __init__(self):
        print("="*70)
        print("FINGER 1 DATA COLLECTION SCRIPT")
        print("="*70)
        print("\nConnecting to gripper...")
        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect('169.254.186.72', 10000, 1):
            print("Failed to connect!")
            exit()
        
        # Joint limits for Finger 1 (Motor1-4, indices 0-3)
        self.joint_limits = [
            (-80, 80),    # Motor1 (J1)
            (-100, 100),  # Motor2 (J2)
            (-5, 140),    # Motor3 (J3)
            (-75, 115)    # Motor4 (J4)
        ]
        
        self.current_duty = [0] * 12
        self.running = True
        self.log_data_flag = True
        
        # Create CSV file with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_filename = f'/home/mithril/Devel/Gripper/finger1_data_{timestamp}.csv'
        self.csv_file = open(self.csv_filename, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write header with clear column names
        self.csv_writer.writerow([
            'timestamp',           # Time in seconds since start
            'motor1_pos',          # Motor 1 actual position (degrees)
            'motor2_pos',          # Motor 2 actual position (degrees)
            'motor3_pos',          # Motor 3 actual position (degrees)
            'motor4_pos',          # Motor 4 actual position (degrees)
            'motor1_curr',         # Motor 1 actual current (Amps)
            'motor2_curr',         # Motor 2 actual current (Amps)
            'motor3_curr',         # Motor 3 actual current (Amps)
            'motor4_curr',         # Motor 4 actual current (Amps)
            'target_motor1',       # Motor 1 commanded position (degrees)
            'target_motor2',       # Motor 2 commanded position (degrees)
            'target_motor3',       # Motor 3 commanded position (degrees)
            'target_motor4'        # Motor 4 commanded position (degrees)
        ])
        
        # Start logging thread
        self.log_thread = threading.Thread(target=self.log_data, daemon=True)
        self.log_thread.start()
        
        print("✓ Gripper connected!")
        print(f"✓ Logging to: {self.csv_filename}")
        print(f"✓ Sampling rate: 100Hz (every 0.01 seconds)")
        print("\nCSV COLUMNS:")
        print("  1. timestamp        - Time in seconds since start")
        print("  2-5. motor1-4_pos   - Actual measured positions (degrees)")
        print("  6-9. motor1-4_curr  - Actual measured currents (Amps)")
        print("  10-13. target_motor1-4 - Commanded target positions (degrees)")
        print("="*70)
        print()
    
    def log_data(self):
        """
        Logging thread - runs continuously at 100Hz
        
        Retrieves position and current data from the gripper and writes to CSV.
        Each row contains:
        - Timestamp (relative to start)
        - 4 position values for Finger 1
        - 4 current values for Finger 1
        - 4 target position values for Finger 1
        """
        start_time = time.time()
        sample_count = 0
        
        while self.running:
            try:
                if self.log_data_flag:
                    pos = self.gripper.get_position()
                    curr = self.gripper.get_electric_current()
                    
                    if pos and curr:
                        # Extract only Finger 1 data (first 4 joints)
                        finger1_pos = pos[0:4]
                        finger1_curr = curr[0:4]
                        finger1_target = self.current_duty[0:4]
                        
                        # Calculate timestamp relative to start
                        timestamp = time.time() - start_time
                        
                        # Build row: [timestamp, pos1-4, curr1-4, target1-4]
                        row = [f'{timestamp:.4f}'] + \
                              [f'{x:.4f}' for x in finger1_pos] + \
                              [f'{x:.4f}' for x in finger1_curr] + \
                              [f'{x:.1f}' for x in finger1_target]
                        
                        self.csv_writer.writerow(row)
                        self.csv_file.flush()
                        sample_count += 1
                
                time.sleep(0.01)  # 100Hz sampling
            except Exception as e:
                print(f"Log error: {e}")
                time.sleep(0.1)
        
        print(f"\n✓ Total samples logged: {sample_count}")
    
    def set_finger1_position(self, motor1, motor2, motor3, motor4):
        """Set Finger 1 joint positions"""
        self.current_duty[0:4] = [motor1, motor2, motor3, motor4]
        self.gripper.set_position(self.current_duty)
    
    def smooth_move(self, target_pos, duration, steps=50):
        """Move to target position smoothly over duration"""
        start_pos = self.current_duty[0:4].copy()
        
        for i in range(steps + 1):
            alpha = i / steps
            interpolated = [
                start + alpha * (target - start)
                for start, target in zip(start_pos, target_pos)
            ]
            self.set_finger1_position(*interpolated)
            time.sleep(duration / steps)
    
    def run_motion_sequence(self):
        """Execute comprehensive motion sequence through joint limits"""
        print("Starting motion sequence...\n")
        
        # Define motion patterns: (motor1, motor2, motor3, motor4, duration, description)
        motion_sequence = [
            # Start from neutral
            (0, 0, 0, 0, 2.0, "Reset to neutral"),
            
            # Individual joint movements - slow
            (80, 0, 0, 0, 3.0, "Motor1 max positive"),
            (-80, 0, 0, 0, 3.0, "Motor1 max negative"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            (0, 100, 0, 0, 3.0, "Motor2 max positive"),
            (0, -100, 0, 0, 3.0, "Motor2 max negative"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            (0, 0, 140, 0, 3.0, "Motor3 max positive"),
            (0, 0, -5, 0, 3.0, "Motor3 max negative"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            (0, 0, 0, 115, 3.0, "Motor4 max positive"),
            (0, 0, 0, -75, 3.0, "Motor4 max negative"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            # Individual joint movements - fast
            (80, 0, 0, 0, 1.0, "Motor1 max positive (fast)"),
            (-80, 0, 0, 0, 1.0, "Motor1 max negative (fast)"),
            (0, 100, 0, 0, 1.0, "Motor2 max positive (fast)"),
            (0, -100, 0, 0, 1.0, "Motor2 max negative (fast)"),
            (0, 0, 140, 0, 1.0, "Motor3 max positive (fast)"),
            (0, 0, -5, 0, 1.0, "Motor3 max negative (fast)"),
            (0, 0, 0, 115, 1.0, "Motor4 max positive (fast)"),
            (0, 0, 0, -75, 1.0, "Motor4 max negative (fast)"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            # Combined movements - all positive limits
            (80, 100, 140, 115, 4.0, "All joints max positive"),
            (0, 0, 0, 0, 3.0, "Return to neutral"),
            
            # Combined movements - all negative limits
            (-80, -100, -5, -75, 4.0, "All joints max negative"),
            (0, 0, 0, 0, 3.0, "Return to neutral"),
            
            # Diagonal patterns
            (80, 100, 0, 0, 2.5, "Motor1+2 positive"),
            (-80, -100, 0, 0, 2.5, "Motor1+2 negative"),
            (0, 0, 140, 115, 2.5, "Motor3+4 positive"),
            (0, 0, -5, -75, 2.5, "Motor3+4 negative"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            # Wave patterns
            (40, 50, 70, 20, 2.0, "Mid-range configuration 1"),
            (-40, -50, 70, 20, 2.0, "Mid-range configuration 2"),
            (40, -50, 70, -20, 2.0, "Mid-range configuration 3"),
            (-40, 50, 70, -20, 2.0, "Mid-range configuration 4"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            # Sinusoidal sweep on Motor3 (most range)
            (0, 0, 20, 0, 1.5, "Motor3 sweep start"),
            (0, 0, 40, 0, 1.0, "Motor3 sweep"),
            (0, 0, 60, 0, 1.0, "Motor3 sweep"),
            (0, 0, 80, 0, 1.0, "Motor3 sweep"),
            (0, 0, 100, 0, 1.0, "Motor3 sweep"),
            (0, 0, 120, 0, 1.0, "Motor3 sweep"),
            (0, 0, 140, 0, 1.0, "Motor3 sweep end"),
            (0, 0, 100, 0, 1.0, "Motor3 sweep return"),
            (0, 0, 60, 0, 1.0, "Motor3 sweep return"),
            (0, 0, 20, 0, 1.0, "Motor3 sweep return"),
            (0, 0, -5, 0, 1.0, "Motor3 min"),
            (0, 0, 0, 0, 2.0, "Return to neutral"),
            
            # Sequential activation
            (20, 0, 0, 0, 1.0, "Sequential 1"),
            (20, 25, 0, 0, 1.0, "Sequential 2"),
            (20, 25, 35, 0, 1.0, "Sequential 3"),
            (20, 25, 35, 30, 1.0, "Sequential 4"),
            (0, 25, 35, 30, 1.0, "Sequential 5"),
            (0, 0, 35, 30, 1.0, "Sequential 6"),
            (0, 0, 0, 30, 1.0, "Sequential 7"),
            (0, 0, 0, 0, 1.0, "Sequential complete"),
            
            # Random exploration patterns
            (50, -60, 80, 40, 2.5, "Random config 1"),
            (-30, 40, 100, -50, 2.5, "Random config 2"),
            (70, 80, 20, 70, 2.5, "Random config 3"),
            (-60, -80, 120, 90, 2.5, "Random config 4"),
            (40, 20, 60, -40, 2.5, "Random config 5"),
            
            # Fast oscillations
            (30, 0, 0, 0, 0.5, "Fast oscillation"),
            (-30, 0, 0, 0, 0.5, "Fast oscillation"),
            (30, 0, 0, 0, 0.5, "Fast oscillation"),
            (-30, 0, 0, 0, 0.5, "Fast oscillation"),
            (30, 0, 0, 0, 0.5, "Fast oscillation"),
            (-30, 0, 0, 0, 0.5, "Fast oscillation"),
            
            # Final return
            (0, 0, 0, 0, 3.0, "Final return to neutral"),
        ]
        
        total_movements = len(motion_sequence)
        
        for idx, (m1, m2, m3, m4, duration, description) in enumerate(motion_sequence, 1):
            print(f"[{idx}/{total_movements}] {description}")
            print(f"  Target: M1={m1:6.1f}° M2={m2:6.1f}° M3={m3:6.1f}° M4={m4:6.1f}°")
            
            self.smooth_move([m1, m2, m3, m4], duration)
            
            # Hold position briefly
            time.sleep(0.5)
        
        print("\n" + "="*70)
        print("✓ Motion sequence complete!")
        print(f"✓ Data saved to: {self.csv_filename}")
        print("="*70)
    
    def cleanup(self):
        """Cleanup on exit"""
        print("\nCleaning up...")
        self.running = False
        time.sleep(0.1)  # Let logging thread finish
        
        # Return to neutral before disconnecting
        self.current_duty = [0] * 12
        self.gripper.set_position(self.current_duty)
        time.sleep(1)
        
        self.csv_file.close()
        self.gripper.disconnect()
        print("✓ Cleanup complete")

def main():
    collector = Finger1DataCollector()
    try:
        input("Press Enter to start motion sequence (Ctrl+C to abort)...")
        collector.run_motion_sequence()
    except KeyboardInterrupt:
        print("\n\nAborted by user")
    finally:
        collector.cleanup()

if __name__ == '__main__':
    main()