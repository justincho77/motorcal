import odrive
from odrive.enums import *

odrv0 = odrive.find_any() # Make sure you're connected

print("Checking motor config:")
print(f"Pole Pairs: {odrv0.axis0.motor.config.pole_pairs}")

print("\nChecking encoder config:")
print(f"Encoder Mode: {odrv0.axis0.encoder.config.mode}")
print(f"CPR: {odrv0.axis0.encoder.config.cpr}")
print(f"CS GPIO Pin: {odrv0.axis0.encoder.config.abs_spi_cs_gpio_pin}")

print("\nChecking calibration status:")
print(f"Motor Calibrated: {odrv0.axis0.motor.is_calibrated}")
print(f"Encoder Ready: {odrv0.axis0.encoder.is_ready}")
