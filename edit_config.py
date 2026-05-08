import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()

odrv0.axis0.encoder.config.bandwidth = 800
odrv0.axis0.controller.config.pos_gain = 50.0                               # 70
# odrv0.axis0.controller.config.vel_gain = 0.1
odrv0.axis0.controller.config.vel_gain = 0.45                                # 0.08
odrv0.axis0.controller.config.vel_integrator_gain = 0.0055
odrv0.axis0.motor.config.torque_constant = 0.092 


odrv0.save_configuration()
odrv0.reboot()