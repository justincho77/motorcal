import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()








# Global ODrive settings (power, current limits)
print("Setting main ODrive config...")

odrv0.config.brake_resistance = 2.0
odrv0.config.dc_bus_undervoltage_trip_level = 30.0
odrv0.config.dc_bus_overvoltage_trip_level = 60.0
odrv0.config.dc_max_positive_current = 12.0
odrv0.config.dc_max_negative_current = -0.01 # Note: This overrides the earlier 4.0
odrv0.config.max_regen_current = 0.0 # Changed to 0.0 for consistency

print("Saving global configuration...")
odrv0.save_configuration()
time.sleep(2) # Give ODrive time to save
print("Global configuration saved.")


# --- Axis0 Motor Configuration ---
print("\n[STEP 2/5] Configuring Axis0 Motor parameters...")
odrv0.axis0.motor.config.pole_pairs = 20
odrv0.axis0.motor.config.calibration_current = 3
odrv0.axis0.motor.config.resistance_calib_max_voltage = 4
odrv0.axis0.motor.config.motor_type = 0 # motor type high current
odrv0.axis0.motor.config.current_lim = 22.0
odrv0.axis0.motor.config.requested_current_range = 32.0


print("Saving Axis0 Motor configuration...")
odrv0.save_configuration()
time.sleep(2) # Give ODrive time to save
print("Axis0 Motor configuration saved.")


# --- Axis0 Encoder Configuration ---
print("\n[STEP 3/5] Configuring Axis0 Encoder parameters...")
odrv0.axis0.encoder.config.abs_spi_cs_gpio_pin = 7 # << YOUR CS GPIO PIN


# odrv0.axis0.encoder.config.pre_calibrated = False # For initial setup


odrv0.axis0.encoder.config.mode = EncoderMode.SPI_ABS_AMS
odrv0.axis0.encoder.config.cpr = 16384
# odrv0.axis0.encoder.config.bandwidth = 3000.0

# Lockin calibration settings
odrv0.axis0.config.calibration_lockin.current = 5.0
odrv0.axis0.config.calibration_lockin.ramp_time = 0.4
odrv0.axis0.config.calibration_lockin.ramp_distance = 3.1415927410125732
odrv0.axis0.config.calibration_lockin.accel = 20.0
odrv0.axis0.config.calibration_lockin.vel = 40.0



print("Saving Axis0 Encoder and Lockin configuration...")
odrv0.save_configuration()
time.sleep(2) # Give ODrive time to save
print("Axis0 Encoder and Lockin configuration saved.")


# --- Axis0 Controller Configuration ---
print("\n[STEP 4/5] Configuring Axis0 Controller parameters...")
odrv0.axis0.controller.config.control_mode = ControlMode.POSITION_CONTROL

odrv0.axis0.controller.config.vel_limit = 40.0
# odrv0.axis0.controller.config.pos_gain = 50.0
odrv0.axis0.encoder.config.bandwidth = 200
odrv0.axis0.controller.config.pos_gain = 40.0                               # 70
# odrv0.axis0.controller.config.vel_gain = 0.1
odrv0.axis0.controller.config.vel_gain = 0.135                                # 0.08
odrv0.axis0.controller.config.vel_integrator_gain = 0.004
odrv0.axis0.motor.config.torque_constant = 0.092 


# Trap_traj (trapezoidal trajectory) settings
# odrv0.axis0.controller.config.input_mode = InputMode.TRAP_TRAJ
# odrv0.axis0.trap_traj.config.vel_limit = 30.0
# odrv0.axis0.trap_traj.config.accel_limit = 5.0
# odrv0.axis0.trap_traj.config.decel_limit = 5.0
odrv0.axis0.controller.config.input_mode = InputMode.PASSTHROUGH
# odrv0.can.set_baud_rate(250000)
odrv0.config.uart_baudrate = 921600

print("Saving Axis0 Controller and Trap_traj configuration...")
odrv0.save_configuration()
time.sleep(2) # Give ODrive time to save
print("Axis0 Controller and Trap_traj configuration saved.")


print('rebooting...')
odrv0.reboot()
quit()