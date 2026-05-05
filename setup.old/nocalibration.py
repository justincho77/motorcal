import odrive
from odrive.enums import *
import time

print("Finding ODrive...")
odrv0 = odrive.find_any()
print("ODrive found!")

axis = odrv0.axis0

# --- 1. RUN FULL CALIBRATION ---
print("Starting full calibration...")
axis.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
while axis.current_state != AXIS_STATE_IDLE:
    time.sleep(0.1)
print("Calibration finished.")

# --- 2. CHECK FOR ERRORS ---
# A critical check. If this fails, something is genuinely wrong.
if axis.error != 0 or axis.encoder.error != 0:
    print("ERROR: Calibration failed with an active error code.")
    odrive.dump_errors(odrv0)
    exit() # Stop the script if there's an error.

# --- 3. THE CRUCIAL CHANGE ---
# The calibration has succeeded in RAM. Now we must make it permanent.
# The save_configuration() command will write the RAM values to memory
# and also set the .pre_calibrated flags to True.

print("Calibration seems successful (no errors). Forcing save...")

# Manually set the flags to True. This tells the ODrive firmware that
# the RAM values we are about to save are indeed valid calibration results.
axis.motor.config.pre_calibrated = True
axis.encoder.config.pre_calibrated = True # This is the key change!

# Now, save everything.
odrv0.save_configuration()
print("Configuration saved. Rebooting to apply changes...")
odrv0.reboot()

# --- 4. VERIFICATION AFTER REBOOT ---
print("Waiting for ODrive to reconnect...")
time.sleep(10) # Give it plenty of time
odrv0 = odrive.find_any()
axis = odrv0.axis0
print("ODrive reconnected.")

print("\n--- Verifying settings after reboot ---")
print(f"Motor pre_calibrated: {axis.motor.config.pre_calibrated}")
print(f"Encoder pre_calibrated: {axis.encoder.config.pre_calibrated}")

if axis.motor.config.pre_calibrated and axis.encoder.config.pre_calibrated:
    print("\nSUCCESS! Both motor and encoder are now permanently calibrated.")
else:
    print("\nFAILURE: Something went wrong, flags are not set after reboot.")