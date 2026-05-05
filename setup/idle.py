import odrive
from odrive.enums import *
import time


odrv0 = odrive.find_any()

odrv0.axis0.requested_state = AxisState.IDLE