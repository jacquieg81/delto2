import csv
import time
import sys
import os
from threading import Thread

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP

# Define open and close positions (same as in your ROS node)
OPEN_DEG  = [0, 0, 0, 0, -60, 0, 0, 0, 60, 0, 0, 0]
INTERMEDIATE_DEG_UP = [0, 0, 70, 0, -60, 0, 70, 0, 60, 0, 70, 0]
CLOSE_DEG = [0, 0, 70, 100, -60, 0, 70, 100, 60, 0, 70, 100]
INTERMEDIATE_DEG_DOWN = [0, 0, 0, 100, -60, 0, 0, 100, 60, 0, 0, 100]


class RobotDataLogger:
    def __init__(self, filename='robot_data.csv'):
        """Initialize the logger with file setup"""
        self.filename = filename
        self.fieldnames = ['timestamp', 
                          'F1M1_pos', 'F1M2_pos', 'F1M3_pos', 'F1M4_pos',
                          'F2M1_pos', 'F2M2_pos', 'F2M3_pos', 'F2M4_pos',
                          'F3M1_pos', 'F3M2_pos', 'F3M3_pos', 'F3M4_pos',
                          'F1M1_current', 'F1M2_current', 'F1M3_current', 'F1M4_current',
                          'F2M1_current', 'F2M2_current', 'F2M3_current', 'F2M4_current',
                          'F3M1_current', 'F3M2_current', 'F3M3_current', 'F3M4_current']
        self.is_logging = False
        self.gripper = None
        
        # Create CSV file with header
        with open(self.filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
            writer.writeheader()
        print(f"CSV file '{self.filename}' created with headers")
    
    def connect(self, ip_address="169.254.186.72", port=10000, slave_id=1):
        """
        Connect to the gripper robot
        
        Args:
            ip_address: IP address of the robot (default from your script)
            port: Modbus TCP port (default from your script)
            slave_id: Slave ID (default from your script)
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.gripper = delto_TCP.Communication()
            ok = self.gripper.connect(ip_address, port, slave_id)
            
            if ok:
                print(f"Connected to gripper at {ip_address}:{port} (ID: {slave_id})")
                return True
            else:
                print(f"Failed to connect to gripper at {ip_address}:{port}")
                self.gripper = None
                return False
        except Exception as e:
            print(f"Error connecting to gripper: {e}")
            self.gripper = None
            return False
    
    def save_robot_data(self, joint_positions, joint_currents):
        """
        Save a single row of robot data to CSV
        
        Args:
            joint_positions: list/tuple of joint positions
            joint_currents: list/tuple of joint currents
        """
        if joint_positions is None or joint_currents is None:
            return
        
        data = {
            'timestamp': time.time(),
            'F1M1_pos': joint_positions[0],
            'F1M2_pos': joint_positions[1],
            'F1M3_pos': joint_positions[2],
            'F1M4_pos': joint_positions[3],
            'F2M1_pos': joint_positions[4],
            'F2M2_pos': joint_positions[5],
            'F2M3_pos': joint_positions[6],
            'F2M4_pos': joint_positions[7],
            'F3M1_pos': joint_positions[8],
            'F3M2_pos': joint_positions[9],
            'F3M3_pos': joint_positions[10],
            'F3M4_pos': joint_positions[11],
            'F1M1_current': joint_currents[0],
            'F1M2_current': joint_currents[1],
            'F1M3_current': joint_currents[2],
            'F1M4_current': joint_currents[3],
            'F2M1_current': joint_currents[4],
            'F2M2_current': joint_currents[5],
            'F2M3_current': joint_currents[6],
            'F2M4_current': joint_currents[7],
            'F3M1_current': joint_currents[8],
            'F3M2_current': joint_currents[9],
            'F3M3_current': joint_currents[10],
            'F3M4_current': joint_currents[11],
        }
        
        # Append row to CSV
        with open(self.filename, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
            writer.writerow(data)
    
    def get_robot_state(self):
        """Get current robot state from connected gripper"""
        if self.gripper is None:
            return None, None
        
        try:
            joint_positions = self.gripper.get_position()
            joint_currents = self.gripper.get_electric_current()
            return joint_positions, joint_currents
        except Exception as e:
            print(f"Error reading robot state: {e}")
            return None, None
    
    def set_position(self, position_deg):
        """Set the gripper to a specific position"""
        if self.gripper is None:
            print("Error: Gripper not connected")
            return False
        
        try:
            self.gripper.set_position(position_deg)
            return True
        except Exception as e:
            print(f"Error setting position: {e}")
            return False
    
    def start_logging(self, interval_ms=5):
        """
        Start logging robot data at specified interval
        
        Args:
            interval_ms: logging interval in milliseconds (default 5ms)
        """
        if self.gripper is None:
            print("Error: Gripper not connected. Call connect() first.")
            return
        
        self.is_logging = True
        interval_sec = interval_ms / 1000.0
        
        def log_loop():
            while self.is_logging:
                try:
                    # Get current robot state
                    joint_positions, joint_currents = self.get_robot_state()
                    
                    # Save to CSV
                    self.save_robot_data(joint_positions, joint_currents)
                    
                    # Wait for next interval
                    time.sleep(interval_sec)
                except Exception as e:
                    print(f"Error in logging loop: {e}")
        
        # Start logging in background thread
        self.thread = Thread(target=log_loop, daemon=True)
        self.thread.start()
        print(f"Logging started at {1000/interval_ms:.1f} Hz")
    
    def stop_logging(self):
        """Stop logging robot data"""
        self.is_logging = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1)
        print("Logging stopped")
    
    def interpolate_positions(self, start_pos, end_pos, num_steps):
        """
        Interpolate between two positions
        
        Args:
            start_pos: starting position list
            end_pos: ending position list
            num_steps: number of intermediate steps
            
        Returns:
            list of interpolated positions
        """
        positions = []
        for i in range(num_steps + 1):
            t = i / num_steps
            interp_pos = [start_pos[j] + t * (end_pos[j] - start_pos[j]) for j in range(len(start_pos))]
            positions.append(interp_pos)
        return positions
    
    def move_to_position_with_pauses(self, target_position, step_size=2.0, pause_time=0.5):
        """
        Move to target position in small steps with pauses
        
        Args:
            target_position: target position to reach
            step_size: degrees to move per step
            pause_time: seconds to pause after each step
        """
        # Get current position
        current_pos, _ = self.get_robot_state()
        if current_pos is None:
            return
        
        current_pos = list(current_pos)
        
        # Calculate number of steps needed
        max_delta = max([abs(target_position[i] - current_pos[i]) for i in range(12)])
        num_steps = max(1, int(max_delta / step_size))
        
        # Move through steps
        for step_num in range(1, num_steps + 1):
            # Linear interpolation
            t = step_num / num_steps
            intermediate_pos = [current_pos[i] + t * (target_position[i] - current_pos[i]) for i in range(12)]
            
            # Round to nearest 10
            rounded_pos = [self.round_to_nearest_ten(pos) for pos in intermediate_pos]
            
            self.set_position(rounded_pos)
            print(f"    Step {step_num}/{num_steps}: pausing {pause_time}s...")
            time.sleep(pause_time)
            
            current_pos = rounded_pos

    def round_to_nearest_ten(self, value):
        """Round a value to the nearest 10"""
        return round(value / 10) * 10
    
    def run_hysteresis_sequence(self, num_cycles=2, step_size=2.0, pause_time=0.5):
        """
        Run movement sequence with frequent pauses for hysteresis detection
        
        Args:
            num_cycles: Number of up/down cycles to perform
            step_size: degrees to move per step
            pause_time: seconds to pause after each step
        """
        print(f"\nStarting hysteresis detection sequence: {num_cycles} cycles")
        print(f"Step size: {step_size}°, Pause time: {pause_time}s\n")
        
        for cycle in range(num_cycles):
            print(f"\n{'='*60}")
            print(f"Cycle {cycle + 1}/{num_cycles}")
            print(f"{'='*60}")
            
            # GOING UP sequence
            print("\nGOING UP:")
            print("  Moving to OPEN...")
            self.move_to_position_with_pauses(OPEN_DEG, step_size, pause_time)
            
            print("  Moving to INTERMEDIATE UP...")
            self.move_to_position_with_pauses(INTERMEDIATE_DEG_UP, step_size, pause_time)
            
            # print("  Moving to CLOSE...")
            # self.move_to_position_with_pauses(CLOSE_DEG, step_size, pause_time)
            
            # # GOING DOWN sequence
            # print("\nGOING DOWN:")
            # print("  Moving to INTERMEDIATE DOWN...")
            # self.move_to_position_with_pauses(INTERMEDIATE_DEG_DOWN, step_size, pause_time)
            
            print("  Moving to OPEN...")
            self.move_to_position_with_pauses(OPEN_DEG, step_size, pause_time)
        
        print(f"\n{'='*60}")
        print(f"Hysteresis detection sequence completed!")
        print(f"{'='*60}")
    
    def disconnect(self):
        """Disconnect from the gripper"""
        if self.gripper is not None:
            self.gripper = None
            print("Disconnected from gripper")


if __name__ == "__main__":
    # Setup logger
    logger = RobotDataLogger('robot_data.csv')
    
    # Connect to gripper with same parameters as the ROS node
    if logger.connect(ip_address="169.254.186.72", port=10000, slave_id=1):
        # Start logging at 5ms intervals (200 Hz)
        logger.start_logging(interval_ms=5)
        
        try:
            # Run hysteresis detection sequence
            # step_size: degrees to move per step (smaller = more stops)
            # pause_time: seconds to pause at each step (longer = more static data)
            logger.run_hysteresis_sequence(
                num_cycles=1,      # 2 up/down cycles
                step_size=10,     # Move 2 degrees per step
                pause_time=3     # Pause 0.5 seconds after each step
            )
            
            # Keep logging for a bit after movement stops
            print("\nContinuing to log for 5 more seconds...")
            time.sleep(5)
            
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            # Stop logging and disconnect
            logger.stop_logging()
            logger.disconnect()
            print("Data saved to robot_data.csv")
    else:
        print("Failed to connect to robot")