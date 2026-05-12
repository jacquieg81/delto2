import csv
import time
import sys
import os
from threading import Thread
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP

class GripperDataPublisher(Node):
    def __init__(self):
        super().__init__('gripper_data_publisher')
        
        # Create publishers
        self.position_pub = self.create_publisher(Float32MultiArray, 'gripper/joint_positions', 10)
        self.current_pub = self.create_publisher(Float32MultiArray, 'gripper/joint_currents', 10)
        
        # Connect to gripper
        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect('169.254.186.72', 10000, 1):
            self.get_logger().error('Failed to connect to gripper')
            return
        else:
            self.get_logger().info('Connected!')
        
        # Start publishing loop
        self.timer = self.create_timer(0.01, self.publish_data)  # 100 Hz
    
    def publish_data(self):
        try:
            # Get data from gripper
            positions = self.gripper.get_position()
            currents = self.gripper.get_electric_current()
            
            if positions is not None and currents is not None:
                # Publish positions
                pos_msg = Float32MultiArray()
                pos_msg.data = [float(p) for p in positions]
                self.position_pub.publish(pos_msg)
                
                # Publish currents
                curr_msg = Float32MultiArray()
                curr_msg.data = [float(c) for c in currents]
                self.current_pub.publish(curr_msg)
        except Exception as e:
            self.get_logger().error(f'Error publishing data: {e}')

def main(args=None):
    rclpy.init(args=args)
    node = GripperDataPublisher()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()