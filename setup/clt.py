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