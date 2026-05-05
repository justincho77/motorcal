import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()


print('you should hear a beep.')
odrv0.axis0.requested_state = AxisState.MOTOR_CALIBRATION

input('press enter to continue')
odrv0.axis0.motor.config.pre_calibrated = True

print('the motor should rotate.')
odrv0.axis0.requested_state = AxisState.ENCODER_OFFSET_CALIBRATION
input('press enter to continue')
odrv0.axis0.encoder.config.pre_calibrated = True
odrv0.axis0.config.startup_encoder_offset_calibration = False
odrv0.axis0.encoder.config.use_index = False
odrv0.axis0.config.startup_closed_loop_control = False
odrv0.save_configuration()
odrv0.reboot()
