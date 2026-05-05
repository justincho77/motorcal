import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()
odrv0.axis0.requested_state = AxisState.CLOSED_LOOP_CONTROL


def setpos(pos):
    odrv0.axis0.controller.input_pos = pos


pos=  odrv0.axis0.encoder.pos_estimate
k = odrv0.axis0.motor.current_control.Iq_measured
average_window_size = 10
average_window = [k] * average_window_size
while abs(sum(average_window) / len(average_window)) < 2.5:
    print(k)
    setpos(pos)
    pos+=5e-3
    time.sleep(0.0001)
    k = odrv0.axis0.motor.current_control.Iq_measured
    average_window.append(k)
    if len(average_window) > average_window_size:
        average_window.pop(0)
    pass


print('stall detected')