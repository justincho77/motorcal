import odrive
from odrive.enums import *
import time

# Parameters to tune for your setup
VELOCITY_FOR_HOMING = 0.5   # rad/s, slow and safe!
STALL_CURRENT = 1.5           # Amps; set to your expected stall current
STALL_TIME = 0.2             # seconds current must be over threshold to count as "stalled"
HOMING_TIMEOUT = 10          # seconds, max allowed time for homing

print("Searching for ODrive...")
odrv0 = odrive.find_any()
print("Connected to ODrive:", odrv0.serial_number)

c = odrv0.axis0.controller

# Set velocity control mode, live
c.config.control_mode = CONTROL_MODE_VELOCITY_CONTROL
c.config.input_mode = INPUT_MODE_PASSTHROUGH

odrv0.axis0.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
time.sleep(0.5)

# ---- HOMING WITH CURRENT MONITORING ----
print(f"Starting homing: moving at {VELOCITY_FOR_HOMING} rad/s until current > {STALL_CURRENT}A")

c.input_vel = VELOCITY_FOR_HOMING

stall_detected = False
overcurrent_time = 0
start_time = time.time()

try:
    while True:
        Iq = odrv0.axis0.motor.current_control.Iq_measured
        print(f"Iq_measured: {Iq:.2f} A", end='\r')
        if abs(Iq) > STALL_CURRENT:
            overcurrent_time += 0.01
            if overcurrent_time >= STALL_TIME:
                print(f"\nStall detected! Current: {Iq:.2f} A")
                stall_detected = True
                break
        else:
            overcurrent_time = 0

        if time.time() - start_time > HOMING_TIMEOUT:
            print("\nTimeout: Homing took too long, check your setup!")
            break
        time.sleep(0.01)
finally:
    # Stop the motor
    c.input_vel = 0
    time.sleep(0.2)

if stall_detected:
    # Zero encoder at hard stop
    print("Zeroing encoder at stall position.")
    odrv0.axis0.encoder.set_linear_count(0)
    print("Homing complete. You can now enter new target positions (degrees):")
else:
    print("Homing failed or timed out.")

# Switch back to position mode for normal use
c.config.control_mode = CONTROL_MODE_POSITION_CONTROL
c.config.input_mode = INPUT_MODE_TRAP_TRAJ

# You can tune these limits as needed
t = odrv0.axis0.trap_traj.config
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
