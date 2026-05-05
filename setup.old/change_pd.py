import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()

odrv0.axis0.controller.config.pos_gain = 70.0
odrv0.axis0.controller.config.vel_gain = 0.08
odrv0.config.dc_bus_overvoltage_trip_level = 90.0

odrv0.save_configuration()
odrv0.reboot()