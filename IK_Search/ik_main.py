import search
import odrive
import asyncio
from odrive.enums import *
async def main():
    a,b = await odrive.find_async()
    return a,b

motors = asyncio.run(main())
# indentify motors
motors[0].beep()
s = input('Which motor is this? press 1 for the femur, 2 for the tibula.')
if s ==1:
    femur = motors[0]
else:
    tibula = motors[0]


try:
    a = femur
    tibula = motors[1]
except:
    femur = motors[1]


ik_dataset = search.create_E_dataset_numpy()

def convert(tls):
    theta1 = tls[0]
    theta2 = tls[1]
    """
    Converts angles in degrees from an IK solver to motor positions.
    - Theta1: Maps the angle range [20, 150] degrees to the motor position range [0, 1.25].
    - Theta2: Maps the angle range [-60, 65] degrees to the motor position range [0, 1.25].

    Args:
        theta1 (float): The angle for the first motor, in degrees.
        theta2 (float): The angle for the second motor, in degrees.

    Returns:
        tuple: A tuple containing the calculated motor positions (motor_pos1, motor_pos2).
    """
    # Define the mapping ranges for Theta1
    theta1_min_angle = 20.0
    theta1_max_angle = 150.0
    theta1_min_pos = 0.0
    theta1_max_pos = 1.25

    # Define the mapping ranges for Theta2
    theta2_min_angle = -60.0 # from "ng60"
    theta2_max_angle = 65.0
    theta2_min_pos = 0.0
    theta2_max_pos = 1.25

    # --- Calculation for Theta1 ---
    # 1. Find the span of the input and output ranges
    angle_range1 = theta1_max_angle - theta1_min_angle  # 150 - 20 = 130
    pos_range1 = theta1_max_pos - theta1_min_pos      # 1.25 - 0 = 1.25

    # 2. Calculate the position's ratio/percentage within the angle range
    #    (how far is theta1 from the minimum angle?)
    angle_ratio1 = (theta1 - theta1_min_angle) / angle_range1

    # 3. Apply that ratio to the motor position range
    motor_pos1 = theta1_min_pos + (angle_ratio1 * pos_range1)

    # --- Calculation for Theta2 ---
    # 1. Find the span of the input and output ranges
    angle_range2 = theta2_max_angle - theta2_min_angle  # 65 - (-60) = 125
    pos_range2 = theta2_max_pos - theta2_min_pos      # 1.25 - 0 = 1.25

    # 2. Calculate the ratio
    angle_ratio2 = (theta2 - theta2_min_angle) / angle_range2

    # 3. Apply the ratio
    motor_pos2 = theta2_min_pos + (angle_ratio2 * pos_range2)

    return (motor_pos1, motor_pos2)

def moveto(pos):
    femur.axis0.controller.input_pos = pos[0]
    tibula.axis0.controller.input_pos = pos[1]


print('All units in mm.')
while True:
    E1 = input('Foot x axis:')
    E2 = input('Foot y axis')

    closest_thetas_arb, min_dist_arb, E_found_arb = search.find_closest_E_numpy(ik_dataset, E_target=(E1, E2))
    pos = convert(closest_thetas_arb)
    moveto(pos)