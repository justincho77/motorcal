import odrive
odrv0 = odrive.find_any()
c = odrv0.axis0.controller
t = odrv0.axis0.trap_traj.config

t.vel_limit   = 160
t.accel_limit = 100
odrv0.save_configuration()
odrv0.reboot()
