import odrive
from odrive.enums import *
import time


odrv0 = odrive.find_sync()
print(odrv0)

# odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL

# After finding the ODrive on startup
time.sleep(0.5) # Wait half a second for everything to settle
# Then manually engage closed loop
odrv0.axis0.requested_state = AxisState.CLOSED_LOOP_CONTROL
time.sleep(0.5)

pos = odrv0.axis0.encoder.pos_estimate
print("Current position estimate:", pos)
odrv0.axis0.controller.input_pos = pos + 0.2
# time.sleep(1/10)
# odrv0.axis0.controller.input_pos = pos + 0.4
# time.sleep(1/10)
# odrv0.axis0.controller.input_pos = pos + 0.6
# time.sleep(1/10)

time.sleep(2)
odrv0.axis0.requested_state = AxisState.IDLE