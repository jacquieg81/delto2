import sys
import os
import time
import threading
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP

class GripperController:
    def __init__(self):
        print("Connecting to gripper...")
        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect('169.254.186.72', 10000, 1):
            print("Failed to connect!")
            exit()
        
        self.current_duty = [0] * 12
        self.running = True
        self.log_file = open('/home/mithril/Devel/Gripper/gripper_data.txt', 'w')
        
        # Start logging thread
        self.log_thread = threading.Thread(target=self.log_data, daemon=True)
        self.log_thread.start()
        
        print("Gripper connected! Ready for commands.\n")
        self.print_help()
    
    def print_help(self):
        print("\n===== Gripper Control =====")
        print("Commands:")
        print("  j1-j12 <value>    : Set joint 1-12 duty (e.g., 'j1 45' sets joint 1 to 45)")
        print("  all <value>       : Set all joints to same duty (e.g., 'all 30')")
        print("  status            : Show current duty values")
        print("  reset             : Reset all joints to 0")
        print("  quit              : Exit program")
        print("===========================\n")
    
    def log_data(self):
        """Logging thread - runs continuously"""
        while self.running:
            try:
                pos = self.gripper.get_position()
                curr = self.gripper.get_electric_current()
                
                if pos and curr:
                    # Write: pos1 pos2 ... pos12 curr1 curr2 ... curr12
                    line = ','.join([f'{x:.4f}' for x in pos + curr])
                    self.log_file.write(line + '\n')
                    self.log_file.flush()
                
                time.sleep(0.01)
            except Exception as e:
                print(f"Log error: {e}")
                time.sleep(0.1)
    
    def set_joint_duty(self, joint, duty):
        """Set duty for a single joint (1-12)"""
        if 1 <= joint <= 12:
            self.current_duty[joint - 1] = duty
            self.gripper.set_position(self.current_duty)
            print(f"Joint {joint} set to {duty}°")
        else:
            print(f"Invalid joint: {joint} (must be 1-12)")
    
    def set_all_duty(self, duty):
        """Set all joints to same duty"""
        self.current_duty = [duty] * 12
        self.gripper.set_position(self.current_duty)
        print(f"All joints set to {duty}°")
    
    def show_status(self):
        """Display current duty values"""
        print("\nCurrent duty values:")
        for i in range(12):
            print(f"  J{i+1:2d}: {self.current_duty[i]:7.1f}°", end="")
            if (i + 1) % 4 == 0:
                print()
            else:
                print("  |  ", end="")
        print()
    
    def reset(self):
        """Reset all joints to 0"""
        self.current_duty = [0] * 12
        self.gripper.set_position(self.current_duty)
        print("All joints reset to 0°")
    
    def run(self):
        """Main command loop"""
        while self.running:
            try:
                cmd = input("gripper> ").strip().lower()
                
                if not cmd:
                    continue
                
                parts = cmd.split()
                
                # Parse commands
                if cmd == 'quit' or cmd == 'exit':
                    print("Exiting...")
                    self.running = False
                    break
                
                elif cmd == 'status':
                    self.show_status()
                
                elif cmd == 'reset':
                    self.reset()
                
                elif cmd == 'help':
                    self.print_help()
                
                elif len(parts) == 2:
                    joint_cmd = parts[0]
                    try:
                        value = float(parts[1])
                    except ValueError:
                        print(f"Invalid value: {parts[1]}")
                        continue
                    
                    if joint_cmd == 'all':
                        self.set_all_duty(value)
                    
                    elif joint_cmd.startswith('j') and len(joint_cmd) > 1:
                        try:
                            joint = int(joint_cmd[1:])
                            self.set_joint_duty(joint, value)
                        except ValueError:
                            print(f"Invalid joint: {joint_cmd}")
                    else:
                        print("Unknown command")
                else:
                    print("Invalid command. Type 'help' for options.")
            
            except KeyboardInterrupt:
                print("\nExiting...")
                self.running = False
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def cleanup(self):
        """Cleanup on exit"""
        self.running = False
        self.log_file.close()
        self.gripper.disconnect()
        print("Cleaned up successfully")

def main():
    controller = GripperController()
    try:
        controller.run()
    finally:
        controller.cleanup()

if __name__ == '__main__':
    main()