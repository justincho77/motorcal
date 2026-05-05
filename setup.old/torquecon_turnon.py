import odrive
from odrive.enums import *
import time

# Find a connected ODrive
print("Finding an ODrive...")
try:
    odrv0 = odrive.find_any()
    print(f"ODrive found: {odrv0.serial_number}")
except Exception as e:
    print(f"Error finding ODrive: {e}")
    exit()

print("Configuring for Torque Control...")

# 1. Set the control mode to TORQUE_CONTROL
odrv0.axis0.controller.config.control_mode = CONTROL_MODE_TORQUE_CONTROL

# 2. Set the input mode. PASSTHROUGH is used for direct torque commands.
odrv0.axis0.controller.config.input_mode = INPUT_MODE_PASSTHROUGH

# 3. Set the torque constant from your motor's datasheet or estimate it.
# The formula 8.27 / motor_kv is a common estimation.
# IMPORTANT: Replace 150.0 with your motor's actual KV rating.
motor_kv = 90.0
odrv0.axis0.motor.config.torque_constant = 8.27 / motor_kv
print(f"Torque constant set to: {odrv0.axis0.motor.config.torque_constant}")




# 5. Save the configuration to the ODrive's permanent memory.
print("Saving configuration...")
try:
    odrv0.save_configuration()
    print("Configuration saved.")
except Exception as e:
    print(f"Error saving configuration: {e}")

# 6. Reboot the ODrive for the new settings to take effect.
print("Rebooting ODrive...")
try:
    odrv0.reboot()
    print("ODrive is rebooting. Please wait a moment and then run the control script.")
except Exception as e:
    print(f"Error rebooting: {e}. Please reboot the ODrive manually.")