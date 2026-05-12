#!/usr/bin/env python3
"""
Read force information from DELTO 3F Gripper
"""

import sys
import os
import rclpy
from rclpy.node import Node

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


class ForceReader(Node):
    def __init__(self):
        super().__init__('force_reader')
        
        self.declare_parameter('ip', "169.254.186.72")
        self.declare_parameter('port', 502)
        self.declare_parameter('slaveID', 1)
        
        self.delto_client = delto_TCP.Communication()
        
        # Connect to gripper
        ip = self.get_parameter('ip').value
        port = self.get_parameter('port').value
        slaveID = self.get_parameter('slaveID').value
        
        self.get_logger().info(f"Connecting to gripper at {ip}:{port}...")
        is_connected = self.delto_client.connect(ip, port, slaveID)
        
        if not is_connected:
            self.get_logger().error("Failed to connect to gripper")
            return
        
        self.get_logger().info("Connected successfully")
        
        # Read force values
        self.read_forces()
    
    def read_forces(self):
        """Read and display force values"""
        try:
            high_force = self.delto_client.get_high_force()
            low_force = self.delto_client.get_low_force()
            
            self.get_logger().info(f"High Force: {high_force}")
            self.get_logger().info(f"Low Force: {low_force}")
            
            print(f"\n=== Force Information ===")
            print(f"High Force: {high_force}")
            print(f"Low Force: {low_force}")
            
        except Exception as e:
            self.get_logger().error(f"Error reading force: {e}")
            print(f"Error: {e}")


def main():
    rclpy.init()
    
    try:
        reader = ForceReader()
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())

