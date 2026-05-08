import math
from c3 import *
from time import sleep, monotonic

r = Orthrus(MOTORS, 'can0')
sleep(1)
r.es()
sleep(1)


def foot_xy(phase, stride=100, height=150, swing_ratio=0.5):
    phase = phase % 1.0

    if phase < swing_ratio:
        # Swing phase: Cubic polynomial to match ground speed
        local_phase = phase / swing_ratio
        t = local_phase
        
        # Calculate required matching velocity based on the ratio of swing to stance time.
        # This ensures the derivative (velocity) matches exactly at the transition points.
        v0 = -stride * (swing_ratio / (1.0 - swing_ratio))
        
        # Cubic coefficients to satisfy: x(0)=0, x(1)=stride, x'(0)=v0, x'(1)=v0
        a = 2 * (v0 - stride)
        b = -3 * (v0 - stride)
        c = v0
        
        x = a * (t**3) + b * (t**2) + c * t
        
        # Y-axis uses a raised cosine to lift off and land smoothly (vertical velocity = 0)
        y = (height / 2) * (1 - math.cos(2 * math.pi * t))

    else:
        # Stance phase: straight return from (stride, 0) to (0, 0)
        # Velocity is constant
        local_phase = (phase - swing_ratio) / (1.0 - swing_ratio)

        x = stride * (1.0 - local_phase)
        y = 0.0

    return x - stride / 2, y - 350


def stall_motor(
    motor,
    coarse_increment=0.005,
    fine_increment=0.001,
    dt=0.004,
    threshold=0.25,
    moving_average_size=5,
    backoff=0.1,
    max_iters=50000,
    print_period=0.05,
):
    pos = 0.0
    torque_filter = deque(maxlen=moving_average_size)
    increment = coarse_increment
    phase = "coarse"

    next_tick = monotonic()
    last_print = monotonic()

    for k in range(max_iters):
        now = monotonic()
        if now < next_tick:
            sleep(next_tick - now)
        else:
            next_tick = now

        next_tick += dt

        r.set_position(motor, pos)
        r.request_torque(motor)
        torque = r.get_torque(motor)[0]
        torque_filter.append(torque)

        avg_torque = sum(torque_filter) / len(torque_filter)

        if monotonic() - last_print >= print_period:
            # print(f"{motor} pos={pos:.3f} torque={torque:.3f} avg={avg_torque:.3f} {phase[0].upper()}")
            last_print = monotonic()

        if len(torque_filter) >= moving_average_size and abs(avg_torque) > threshold:
            if phase == "coarse":
                # print(f"{motor} coarse stall at pos={pos:.3f}, backing off {backoff}")
                sleep(0.1)
                target = pos - backoff
                r.interpolate(motor, target, duration=0.5).join()
                pos = target
                sleep(0.1)
                torque_filter.clear()
                increment = fine_increment
                phase = "fine"
                next_tick = monotonic()
                continue
            else:
                # print(f"{motor} stalled at pos={pos:.3f}, avg={avg_torque:.3f}")
                break

        pos += increment

    r.set_offset(motor, 0)


def home_one_haa(motor, increment=0.001, threshold=0.5):
    print(f"Starting homing for {motor}")

    r.closed_loop(motor)
    sleep(0.05)

    r.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished homing for {motor}")


def home_haa():
    motors = ['fl_haa', 'fr_haa', 'rl_haa', 'rr_haa']

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_haa, args=(motor,))
        thread.start()
        threads.append(thread)
        thread.join()

    for thread in threads:
        thread.join()

    r.set_offset('fl_haa', 0.2)
    r.set_offset('fr_haa', 0.2)
    r.set_offset('rl_haa', 0.2)
    r.set_offset('rr_haa', 0.2)
    sleep(0.2)

    threads = []
    for motor in motors:
        thread = r.interpolate(motor, 0, 0.5)
        threads.append(thread)

    for thread in threads:
        thread.join()
    
    offset_from_90 = 1.9
    r.set_offset('fl_haa', offset_from_90)
    r.set_offset('fr_haa', offset_from_90)
    r.set_offset('rl_haa', offset_from_90)
    r.set_offset('rr_haa', offset_from_90)

def home_one_hfe(motor, increment=0.001, threshold=0.4):
    print(f"Starting homing for {motor}")

    r.closed_loop(motor)
    sleep(0.05)

    r.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished homing for {motor}")

def home_hfe():
    motors = ['fl_hfe', 'fr_hfe', 'rl_hfe', 'rr_hfe']

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_hfe, args=(motor,))
        thread.start()
        threads.append(thread)
        thread.join()

    for thread in threads:
        thread.join()

    r.set_offset('fl_hfe', 2)
    r.set_offset('fr_hfe', 2)
    r.set_offset('rl_hfe', 2)
    r.set_offset('rr_hfe', 2)
    sleep(0.2)

    threads = []
    for motor in motors:
        thread = r.interpolate(motor, 0, 0.5)
        threads.append(thread)
    for thread in threads:
        thread.join()

    offset_from_90 = -0.8
    r.set_offset('fl_hfe', offset_from_90)
    r.set_offset('fr_hfe', offset_from_90)
    r.set_offset('rl_hfe', offset_from_90)
    r.set_offset('rr_hfe', offset_from_90)

def home_one_kfe(motor, increment=0.001, threshold=0.25):
    print(f"Starting homing for {motor}")

    r.closed_loop(motor)
    sleep(0.05)

    r.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished homing for {motor}")

def home_kfe():
    motors = ['fl_kfe', 'fr_kfe', 'rl_kfe', 'rr_kfe']

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_kfe, args=(motor,))
        thread.start()
        threads.append(thread)
        thread.join()
    for thread in threads:
        thread.join()
    
    r.set_offset('fl_kfe', 1)
    r.set_offset('fr_kfe', 1)
    r.set_offset('rl_kfe', 1)
    r.set_offset('rr_kfe', 1)
    sleep(0.2)

    threads = []
    for motor in motors:
        thread = r.interpolate(motor, 0, 0.5)
        threads.append(thread)
    for thread in threads:
        thread.join()
    offset_from_90 = -0.45
    r.set_offset('fl_kfe', offset_from_90)
    r.set_offset('fr_kfe', offset_from_90)
    r.set_offset('rl_kfe', offset_from_90)
    r.set_offset('rr_kfe', offset_from_90)

if __name__ == "__main__":
    input()
    home_haa()
    sleep(1)
    home_hfe()
    sleep(1)
    home_kfe()
    sleep(1)
    for leg in ['fl', 'fr', 'rl', 'rr']:
        r.interpolate(f"{leg}_haa", 0 + 1 / 36 * 8, 2)
        r.interpolate(f"{leg}_hfe", 0, 2)
        r.interpolate(f"{leg}_kfe", 0, 2)
    sleep(5)
    r.inverse_leg('fl', foot_xy(0)[0], foot_xy(0)[1])
    r.inverse_leg('fr', foot_xy(0.5)[0], foot_xy(0.5)[1])
    r.inverse_leg('rl', foot_xy(0.5)[0], foot_xy(0.5)[1])
    r.inverse_leg('rr', foot_xy(0)[0], foot_xy(0)[1])
    input("Press Enter to continue...")
    for i in range(100000):
        i /= 200
        r.inverse_leg('fl', foot_xy(-i)[0], foot_xy(-i)[1], profile='instant')
        r.inverse_leg('fr', foot_xy(-i + 0.5)[0], foot_xy(-i + 0.5)[1], profile='instant')
        r.inverse_leg('rl', foot_xy(-i + 0.5)[0], foot_xy(-i + 0.5)[1], profile='instant')
        r.inverse_leg('rr', foot_xy(-i)[0], foot_xy(-i)[1], profile='instant')
        sleep(0.005)
    breakpoint()