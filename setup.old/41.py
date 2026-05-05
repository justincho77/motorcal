import odrive
from odrive.enums import *
import time

# Connect to ODrive (waits until one is found)
print("Searching for ODrive...")
odrv0 = odrive.find_any()
print("Connected to ODrive:", odrv0.serial_number)

# Grab references for convenience
c = odrv0.axis0.controller
t = odrv0.axis0.trap_traj.config

# Set controller to position control mode with trap trajectory input mode
c.config.control_mode = CONTROL_MODE_POSITION_CONTROL
c.config.input_mode = INPUT_MODE_TRAP_TRAJ

# Set trap trajectory (profile) limits (rad/s and rad/s^2)
t.vel_limit = 150      # max velocity (rad/s)
t.accel_limit = 100    # max acceleration (rad/s^2)
t.decel_limit = 100    # max deceleration (rad/s^2)

# Set controller gains
c.config.pos_gain = 30                 # [Nm/rad]
c.config.vel_gain = 0.02               # [Nm/(rad/s)]
c.config.vel_integrator_gain = 0.1     # [Nm/(rad/s^2)]

# Save config and reboot to apply changes
print("Saving configuration and rebooting ODrive...")
odrv0.save_configuration()
odrv0.reboot()
time.sleep(2)  # Give time to reconnect