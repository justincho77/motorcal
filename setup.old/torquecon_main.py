import odrive
from odrive.enums import *
import time

# Find a connected ODrive
print("Finding an ODrive...")
odrv0 = odrive.find_any()
print("ODrive found.")

# The ODrive should already be configured for torque control from the previous script.
# We can verify it just in case.
if odrv0.axis0.controller.config.control_mode != CONTROL_MODE_TORQUE_CONTROL:
    print("Error: ODrive is not configured for torque control!")
    print("Please run the configuration script first.")
    exit()

# Put the axis into closed-loop control
print("Engaging closed-loop control...")
odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
time.sleep(1) # Wait for the state to engage

# Check if the axis is ready
if odrv0.axis0.current_state != AXIS_STATE_CLOSED_LOOP_CONTROL:
    print("Error: Axis did not enter closed-loop control. Dumping errors:")
    # odrive.dump_errors(odrv0) # This function requires the latest library
    print(odrv0.axis0.error) # Fallback for older libraries
    exit()

print("Motor is in closed-loop. Ready to apply torque.")
print("The motor should now feel 'mushy' or have very low resistance.")
print("If you push it, it should not fight back to hold position.")
time.sleep(2)



# Set a desired torque in Newton-meters (Nm)
torque_setpoint = -1  # Example: 0.1 Nm
print(f"\nApplying {torque_setpoint} Nm of torque for 5 seconds...")
odrv0.axis0.controller.input_torque = torque_setpoint

# The motor should now be actively trying to spin with a constant force.
# If it is blocked, it will push with the specified torque.
try:
    while True:
        measured_current = odrv0.axis0.motor.current_control.Iq_measured
        print(measured_current)
except:
    pass
finally:
    # Ramp down the torque to zero
    print("\nSetting torque to 0 for 3 seconds...")
    odrv0.axis0.controller.input_torque = 0
    time.sleep(3)