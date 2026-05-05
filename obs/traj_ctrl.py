import odrive
from odrive.enums import *
import time

# Parameters to tune for your setup
HOMING_VELOCITY = 0.5         # rad/s, max velocity during homing
HOMING_ACCEL = 0.5            # rad/s^2, acceleration during homing
HOMING_DECEL = 0.5            # rad/s^2, deceleration during homing
STALL_CURRENT = 1           # Amps; set to your expected stall current
STALL_TIME = 0.2              # seconds current must be over threshold to count as "stalled"
HOMING_TIMEOUT = 10           # seconds, max allowed time for homing
HOMING_FAR_TARGET = 1000000.0 # rad, a very large target to ensure we hit a stop

print("Searching for ODrive...")
odrv0 = odrive.find_any()
print("Connected to ODrive:", odrv0.serial_number)

c = odrv0.axis0.controller
t = odrv0.axis0.trap_traj.config # Get the trap_traj config object

# Set initial control mode for homing
c.config.control_mode = CONTROL_MODE_POSITION_CONTROL # Trap traj uses position control
c.config.input_mode = INPUT_MODE_TRAP_TRAJ

# Configure trap trajectory for homing
t.vel_limit = HOMING_VELOCITY
t.accel_limit = HOMING_ACCEL
t.decel_limit = HOMING_DECEL

# Ensure axis is in closed loop control
odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
time.sleep(0.5)

# ---- HOMING WITH TRAJECTORY CONTROL AND CURRENT MONITORING ----
print(f"Starting homing: moving at {HOMING_VELOCITY} rad/s (max) until current > {STALL_CURRENT}A")

# Command a very far target position. The motor will move towards this.
# You might need to change the sign based on your motor's direction to the hard stop.
c.input_pos = -HOMING_FAR_TARGET # Example: moving in negative direction

stall_detected = False
overcurrent_time = 0
start_time = time.time()

try:
    while True:
        Iq = odrv0.axis0.motor.current_control.Iq_measured
        # print(f"Iq_measured: {Iq:.2f} A | pos_setpoint: {c.pos_setpoint:.2f} rad", end='\r')
        
        if abs(Iq) > STALL_CURRENT:
            overcurrent_time += 0.01
            if overcurrent_time >= STALL_TIME:
                print(f"\nStall detected! Current: {Iq:.2f} A")
                odrv0.axis0.requested_state = AXIS_STATE_IDLE
                stall_detected = True
                break
        else:
            overcurrent_time = 0

        if time.time() - start_time > HOMING_TIMEOUT:
            print("\nTimeout: Homing took too long, check your setup!")
            break
        
        # Check if we somehow reached the far target without stalling (highly unlikely but good for robustness)
        # Or if the motor has physically stopped (e.g., hit a mechanical stop) even if not "stalled" by current
        # Note: This is less about current stall and more about trajectory reaching its end point.
        # For current-based homing, current is the primary trigger.
        # We can also check if the velocity setpoint has become zero (due to reaching the target).
        # This will only happen if HOMING_FAR_TARGET is reached, which we expect not to happen.
        if abs(odrv0.axis0.encoder.vel_estimate) < 0.01 and time.time() - start_time > 1: # If motor has stopped for a bit
            print("\nMotor appears to have stopped or reached a limit without explicit stall detection.")
            # We can treat this as a soft stop if needed, or let the timeout handle it.
            # For robust current homing, we mainly rely on current.
            pass

        time.sleep(0.01)
finally:
    # Stop the motor gracefully by commanding current position as target
    print("Stopping homing trajectory...")
    c.input_pos = c.pos_setpoint # Tells the trajectory generator to stop at current setpoint
    time.sleep(0.5) # Give time for deceleration

if stall_detected:
    # Zero encoder at hard stop
    time.sleep(2)
    odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
    print("Zeroing encoder at stall position.")
    odrv0.axis0.encoder.set_linear_count(0)
    c.input_pos = -0.1
    print("Homing complete. You can now enter new target positions (degrees):")
else:
    print("Homing failed or timed out.")

# Configure for normal position control with trap trajectory for subsequent movements
# These can be different from homing parameters
t.vel_limit = 50
t.accel_limit = 10
t.decel_limit = 10

while stall_detected:
    try:
        deg = float(input("Target [deg]: "))
        pos = deg * 3.141592653589793 / 180
        c.input_pos = pos
        print(f"Moved to {deg} degrees ({pos:.3f} rad).")
    except KeyboardInterrupt:
        print("\nExiting...")
        break
    except Exception as e:
        print("Invalid input:", e)