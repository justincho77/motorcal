import odrive
from odrive.enums import *
import time

odrv0 = odrive.find_any()
print(odrv0)

input('Are you sure?')

odrv0.erase_configuration()