import odrive
from odrive.enums import *
import time


odrv0 = odrive.find_any()

odrv0.axis0.requested_state = AxisState.CLOSED_LOOP_CONTROL
time.sleep(1)

odrv0.axis0.controller.input_pos = 0.5

input()
