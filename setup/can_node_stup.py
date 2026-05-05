import odrive
from odrive.enums import *
import time


odrv0 = odrive.find_any()
print('ln7')

odrv0.axis0.config.can_node_id = 0x11
odrv0.can.set_baud_rate(250000)
odrv0.save_configuration()
odrv0.reboot()