from odrive.enums import *
import time
import odrive

odrv0 = odrive.find_any()

# ---------- 0  Hard-reset state ----------
# odrv0.clear_errors()
# odrv0.axis0.requested_state = AXIS_STATE_IDLE

# # ---------- 1  Full cal to be sure ----------
# odrv0.axis0.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
# while odrv0.axis0.current_state != AXIS_STATE_IDLE:
#     time.sleep(0.1)

# exit(0)

# dump_errors(odrv0)                      # should print "no error"
print("Cal done — motor.pos:", odrv0.axis0.encoder.pos_estimate)

# ---------- 2  Torque mode sanity check ----------
odrv0.axis0.controller.config.control_mode = CONTROL_MODE_TORQUE_CONTROL
odrv0.axis0.controller.config.input_mode   = INPUT_MODE_PASSTHROUGH
odrv0.save_configuration(); odrv0.reboot()
time.sleep(2)

odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
time.sleep(0.5)

print("Tiny fwd torque …")
odrv0.axis0.controller.input_torque = 0.03     # ~3 % of current_lim
time.sleep(2)

print("Stop")
odrv0.axis0.controller.input_torque = 0
time.sleep(1)

print("Tiny rev torque …")
odrv0.axis0.controller.input_torque = -0.03
time.sleep(2)

odrv0.axis0.controller.input_torque = 0
odrv0.axis0.requested_state = AXIS_STATE_IDLE
