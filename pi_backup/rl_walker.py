#!/usr/bin/env python3
"""
Orthrus real-robot RL deployment script, with C3 motor-side 8:1 gearbox handling.

Important conventions implemented here:

  - The RL model speaks joint-side model coordinates:
      HAA: radians
      HFE/KFE: radians

  - C3 speaks motor-side rotations:
      HAA: motor rotations
      HFE/KFE: h90/k90 motor rotations

  - Because the encoders are motor-side and the motors are 8:1 reduced:
      C3/motor position -> model/joint input: divide by GEAR_RATIO
      model/joint output -> C3/motor command: multiply by GEAR_RATIO

  - Joint velocity for RL input is computed from position differences, not
    r.get_velocity(), because C3 velocity produced impossible spikes while
    position stayed plausible.

  - Raw C3 encoder position samples are sanity-checked. If a sample is non-finite
    or outside that motor's original C3 clamp range, the last good value for that
    motor is reused.

  - Clamps are applied AFTER multiplying by GEAR_RATIO, because the clamp limits are
    in final C3 motor-side rotations.

  - reverse_list is applied:
      1. after converting C3 reads into model radians/rad/s, before RL input
      2. to last_action before putting it into the observation
      3. after model output target is computed, before C3 conversion

Keep ebimu_rl_sensor.py next to this script or on PYTHONPATH.
"""

from __future__ import annotations

import math
import select
import sys
import termios
import threading
import tty
from collections import OrderedDict, deque
from dataclasses import dataclass
from time import monotonic, sleep

import numpy as np
import torch
import torch.nn as nn

from c3 import *
from ebimu_rl_sensor import EbimuRlSensor, ImuNotReadyError


# ============================================================
# Deployment constants
# ============================================================

CAN_IFACE = "can0"
IMU_PORT = "/dev/ttyAMA2"
IMU_RATE_DIVISOR = 10          # EBIMU: 10 = 100 Hz

POLICY_PATH = "./transfer/model.pt"
ESTIMATOR_PATH = "./transfer/velocity.pt"
DEVICE = "cpu"

NUM_JOINTS = 12
CTRL_HZ = 50.0
CTRL_DT = 1.0 / CTRL_HZ
PRINT_HZ = 10.0
PRINT_DT = 1.0 / PRINT_HZ

# Motor-side C3 rotations are 8x joint-side rotations.
GEAR_RATIO = 8.0

# User-confirmed for now: ignore checkpoint action_scale/default_pose.
ACTION_SCALE_RAD = 0.3
DEFAULT_POSE = np.zeros(NUM_JOINTS, dtype=np.float32)

# Mutable command used by the policy: [forward, strafe, yaw].
# Updated live by terminal keyboard controls during the RL loop.
COMMAND = np.array([0.0, 0.0, 0.0], dtype=np.float32)

COMMAND_LIMITS = np.array([1.0, 0.5, 0.8], dtype=np.float32)
COMMAND_STEPS = np.array([0.05, 0.05, 0.05], dtype=np.float32)

# Fall detector in transformed sim/MuJoCo gravity convention.
FALL_GZ_THRESHOLD = -0.5
IMU_MAX_AGE_S = 0.2

# Velocity source for RL input.
# Do NOT use r.get_velocity() for policy/estimator input right now; one channel
# was observed producing impossible spikes while position stayed plausible.
# Instead, compute velocity from the already gear-corrected model-side position.
JOINT_VEL_CLIP_RAD_S = 20.0
JOINT_VEL_FILTER_ALPHA = 0.25

# Encoder sanity guard.
# Uses the same original C3 motor-side clamp ranges below.
# If an encoder sample is NaN/inf or outside its motor's clamp range, ignore it
# and reuse the last good value for that motor.
ENCODER_WARN_PERIOD_S = 1.0

# Clamp limits in final C3 motor-side rotations, AFTER multiplying by GEAR_RATIO.
C3_LIMITS = {
    "haa": (-3.0, 3.0),
    "hfe": (-2.0, 1.5),
    "kfe": (-3.0, 1.0),
}

MODEL_JOINTS = [
    "fl_haa", "fl_hfe", "fl_kfe",
    "fr_haa", "fr_hfe", "fr_kfe",
    "rl_haa", "rl_hfe", "rl_kfe",
    "rr_haa", "rr_hfe", "rr_kfe",
]

LEGS = ["fl", "fr", "rl", "rr"]

# User-confirmed reverse nodes.
REVERSE_LIST = {
    "fl_haa", "rl_haa",
    "fl_hfe", "rl_hfe",
    "fl_kfe", "rl_kfe",
}


# ============================================================
# Policy network
# ============================================================

class OrthrusPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(48, 512), nn.SiLU(),
            nn.Linear(512, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, 12),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# ============================================================
# Velocity estimator architecture
# ============================================================

class SharedEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, latent_dim), nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VelocityHead(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ELU(),
            nn.Linear(64, 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class BetaVAEHead(nn.Module):
    def __init__(self, latent_dim: int = 64, vel_dim: int = 3, obs_dim: int = 42):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(latent_dim + vel_dim, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
        )
        self.fc_mu = nn.Linear(64, 32)
        self.fc_logvar = nn.Linear(64, 32)
        self.decoder = nn.Sequential(
            nn.Linear(32, 64), nn.ELU(),
            nn.Linear(64, 128), nn.ELU(),
            nn.Linear(128, obs_dim),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, z: torch.Tensor, vel_est: torch.Tensor):
        h = torch.cat([z, vel_est], dim=-1)
        h = self.encoder(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z_vae = self.reparameterize(mu, logvar)
        return self.decoder(z_vae), mu, logvar


class DreamWaQEstimator(nn.Module):
    def __init__(self, window_size: int = 8, obs_dim: int = 42, latent_dim: int = 64):
        super().__init__()
        self.window_size = window_size
        self.obs_dim = obs_dim
        self.encoder = SharedEncoder(window_size * obs_dim, latent_dim)
        self.velocity_head = VelocityHead(latent_dim)
        self.vae_head = BetaVAEHead(latent_dim, vel_dim=3, obs_dim=obs_dim)

    def estimate_velocity(self, obs_window: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs_window)
        return self.velocity_head(z)


def clean_compile_state_dict(state_dict: dict[str, torch.Tensor]) -> OrderedDict:
    clean_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        clean_state_dict[k] = v
    return clean_state_dict


@dataclass
class LoadedModels:
    policy: OrthrusPolicy
    estimator: DreamWaQEstimator
    obs_mean: np.ndarray
    obs_std: np.ndarray
    window_size: int
    obs_dim: int
    device: torch.device


def load_models() -> LoadedModels:
    device = torch.device(DEVICE)

    print(f"Loading policy: {POLICY_PATH}")
    policy_data = torch.load(POLICY_PATH, map_location=device, weights_only=False)

    policy = OrthrusPolicy().to(device)
    policy.load_state_dict(policy_data["policy_state_dict"])
    policy.eval()

    obs_mean = policy_data["obs_mean"]
    obs_std = policy_data["obs_std"]

    if torch.is_tensor(obs_mean):
        obs_mean = obs_mean.cpu().numpy()
    else:
        obs_mean = np.asarray(obs_mean)

    if torch.is_tensor(obs_std):
        obs_std = obs_std.cpu().numpy()
    else:
        obs_std = np.asarray(obs_std)

    obs_mean = np.asarray(obs_mean, dtype=np.float32)
    obs_std = np.asarray(obs_std, dtype=np.float32)
    obs_std = np.clip(obs_std, 1e-6, None)

    if obs_mean.shape != (48,) or obs_std.shape != (48,):
        raise RuntimeError(f"Expected obs_mean/obs_std shape (48,), got {obs_mean.shape}, {obs_std.shape}")

    print(f"Loading velocity estimator: {ESTIMATOR_PATH}")
    est_data = torch.load(ESTIMATOR_PATH, map_location=device, weights_only=False)

    estimator = DreamWaQEstimator(
        window_size=int(est_data["window_size"]),
        obs_dim=int(est_data["obs_dim"]),
        latent_dim=int(est_data["latent_dim"]),
    ).to(device)

    estimator.load_state_dict(clean_compile_state_dict(est_data["model_state_dict"]))
    estimator.eval()

    window_size = int(est_data["window_size"])
    obs_dim = int(est_data["obs_dim"])

    if obs_dim != 42:
        raise RuntimeError(f"Expected estimator obs_dim=42, got {obs_dim}")

    print(f"Estimator: window_size={window_size}, obs_dim={obs_dim}, latent={est_data['latent_dim']}")

    return LoadedModels(
        policy=policy,
        estimator=estimator,
        obs_mean=obs_mean,
        obs_std=obs_std,
        window_size=window_size,
        obs_dim=obs_dim,
        device=device,
    )


# ============================================================
# Homing logic from the test scripts
# ============================================================

def stall_motor(
    robot,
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

    for _ in range(max_iters):
        now = monotonic()
        if now < next_tick:
            sleep(next_tick - now)
        else:
            next_tick = now

        next_tick += dt

        robot.set_position(motor, pos)
        robot.request_torque(motor)
        torque = robot.get_torque(motor)[0]
        torque_filter.append(torque)

        avg_torque = sum(torque_filter) / len(torque_filter)

        if monotonic() - last_print >= print_period:
            print(f"{motor:8} pos={pos:+.4f} torque={torque:+.3f} avg={avg_torque:+.3f} {phase}")
            last_print = monotonic()

        if len(torque_filter) >= moving_average_size and abs(avg_torque) > threshold:
            if phase == "coarse":
                print(f"{motor}: coarse stall at pos={pos:+.4f}, backing off {backoff}")
                sleep(0.1)

                target = pos - backoff
                robot.interpolate(motor, target, duration=0.5).join()

                pos = target
                sleep(0.1)

                torque_filter.clear()
                increment = fine_increment
                phase = "fine"
                next_tick = monotonic()
                continue

            print(f"{motor}: fine stall at pos={pos:+.4f}, avg_torque={avg_torque:+.3f}")
            break

        pos += increment

    robot.set_offset(motor, 0)


def home_one_haa(robot, motor, increment=0.001, threshold=0.5):
    print(f"Starting HAA homing for {motor}")
    robot.closed_loop(motor)
    sleep(0.05)

    robot.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        robot,
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished HAA homing for {motor}")


def home_haa(robot):
    motors = ["fl_haa", "fr_haa", "rl_haa", "rr_haa"]

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_haa, args=(robot, motor))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    robot.set_offset("fl_haa", 0.2)
    robot.set_offset("fr_haa", 0.2)
    robot.set_offset("rl_haa", 0.2)
    robot.set_offset("rr_haa", 0.2)
    sleep(0.2)

    threads = []
    for motor in motors:
        threads.append(robot.interpolate(motor, 0.0, 0.5))

    for thread in threads:
        thread.join()

    offset_from_90 = 1.9
    robot.set_offset("fl_haa", offset_from_90)
    robot.set_offset("fr_haa", offset_from_90)
    robot.set_offset("rl_haa", offset_from_90)
    robot.set_offset("rr_haa", offset_from_90)

    print("HAA final offsets set.")


def home_one_hfe(robot, motor, increment=0.001, threshold=0.4):
    print(f"Starting HFE homing for {motor}")
    robot.closed_loop(motor)
    sleep(0.05)

    robot.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        robot,
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished HFE homing for {motor}")


def home_hfe(robot):
    motors = ["fl_hfe", "fr_hfe", "rl_hfe", "rr_hfe"]

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_hfe, args=(robot, motor))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    robot.set_offset("fl_hfe", 2)
    robot.set_offset("fr_hfe", 2)
    robot.set_offset("rl_hfe", 2)
    robot.set_offset("rr_hfe", 2)
    sleep(0.2)

    threads = []
    for motor in motors:
        threads.append(robot.interpolate(motor, 0.0, 0.5))

    for thread in threads:
        thread.join()

    offset_from_90 = -0.8
    robot.set_offset("fl_hfe", offset_from_90)
    robot.set_offset("fr_hfe", offset_from_90)
    robot.set_offset("rl_hfe", offset_from_90)
    robot.set_offset("rr_hfe", offset_from_90)

    print("HFE final offsets set.")


def home_one_kfe(robot, motor, increment=0.001, threshold=0.25):
    print(f"Starting KFE homing for {motor}")
    robot.closed_loop(motor)
    sleep(0.05)

    robot.set_offset(motor, 0)
    sleep(0.05)

    stall_motor(
        robot,
        motor,
        coarse_increment=increment * 4,
        fine_increment=increment / 2,
        threshold=threshold,
    )

    print(f"Finished KFE homing for {motor}")


def home_kfe(robot):
    motors = ["fl_kfe", "fr_kfe", "rl_kfe", "rr_kfe"]

    threads = []
    for motor in motors:
        thread = threading.Thread(target=home_one_kfe, args=(robot, motor))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    robot.set_offset("fl_kfe", 1)
    robot.set_offset("fr_kfe", 1)
    robot.set_offset("rl_kfe", 1)
    robot.set_offset("rr_kfe", 1)
    sleep(0.2)

    threads = []
    for motor in motors:
        threads.append(robot.interpolate(motor, 0.0, 0.5))

    for thread in threads:
        thread.join()

    offset_from_90 = -0.45
    robot.set_offset("fl_kfe", offset_from_90)
    robot.set_offset("fr_kfe", offset_from_90)
    robot.set_offset("rl_kfe", offset_from_90)
    robot.set_offset("rr_kfe", offset_from_90)

    print("KFE final offsets set.")


def home_all(robot):
    print("\nHoming HAA...")
    home_haa(robot)
    sleep(1)

    print("\nHoming HFE...")
    home_hfe(robot)
    sleep(1)

    print("\nHoming KFE...")
    home_kfe(robot)
    sleep(1)



# ============================================================
# Encoder sanity guard
# ============================================================

class EncoderSanityFilter:
    """
    Guards raw C3 motor-side encoder position reads.

    If a motor returns a crazy value, for example +128 rotations or NaN/inf,
    the filter ignores that sample and returns the last good value instead.

    This filter is applied BEFORE the /GEAR_RATIO conversion, because C3 returns
    motor-side rotations.

    Valid range is the original C3 clamp range for that motor type:
      HAA: [-3.0, +3.0]
      HFE: [-2.0, +1.5]
      KFE: [-3.0, +1.0]
    """

    def __init__(
        self,
        warn_period_s: float = ENCODER_WARN_PERIOD_S,
    ):
        self.warn_period_s = float(warn_period_s)
        self.last_good: dict[str, float] = {}
        self.bad_counts: dict[str, int] = {m: 0 for m in MODEL_JOINTS}
        self.last_warn_t: dict[str, float] = {m: 0.0 for m in MODEL_JOINTS}

    def _range_for_motor(self, motor: str) -> tuple[float, float]:
        if motor.endswith("_haa"):
            return C3_LIMITS["haa"]
        if motor.endswith("_hfe"):
            return C3_LIMITS["hfe"]
        if motor.endswith("_kfe"):
            return C3_LIMITS["kfe"]
        raise ValueError(f"Unknown motor type for encoder guard: {motor}")

    def _is_good(self, motor: str, value: float) -> bool:
        lo, hi = self._range_for_motor(motor)
        return math.isfinite(value) and lo <= value <= hi

    def read_position(self, robot, motor: str) -> float:
        raw = float(robot.get_position(motor))

        if self._is_good(motor, raw):
            self.last_good[motor] = raw
            return raw

        self.bad_counts[motor] = self.bad_counts.get(motor, 0) + 1

        lo, hi = self._range_for_motor(motor)

        if motor in self.last_good:
            now = monotonic()
            if now - self.last_warn_t.get(motor, 0.0) >= self.warn_period_s:
                self.last_warn_t[motor] = now
                print(
                    f"\nWARNING: bad encoder sample ignored for {motor}: "
                    f"raw={raw:+.6f} motor_rot, valid=[{lo:+.3f}, {hi:+.3f}], "
                    f"using last_good={self.last_good[motor]:+.6f} motor_rot "
                    f"(bad_count={self.bad_counts[motor]})"
                )
            return self.last_good[motor]

        raise RuntimeError(
            f"Bad first encoder sample for {motor}: {raw:+.6f} motor_rot, "
            f"valid=[{lo:+.3f}, {hi:+.3f}]. "
            "No last good value is available yet."
        )

    def snapshot_bad_counts(self) -> dict[str, int]:
        return dict(self.bad_counts)



# ============================================================
# Model/C3 conversion helpers
# ============================================================

def hfekferad_to_h90rot(hfe: float, kfe: float) -> float:
    """Joint-side model hfe/kfe radians -> joint-side C3 h90 rotations."""
    hfe_deg = hfe / (2 * math.pi) * 360.0
    kfe_deg = kfe / (2 * math.pi) * 360.0
    _ = kfe_deg
    h90deg = hfe_deg - 40.0
    return h90deg / 360.0


def hfekferad_to_k90rot(hfe: float, kfe: float) -> float:
    """Joint-side model hfe/kfe radians -> joint-side C3 k90 rotations."""
    hfe_deg = hfe / (2 * math.pi) * 360.0
    kfe_deg = kfe / (2 * math.pi) * 360.0
    k90deg = hfe_deg + kfe_deg - 50.0
    return k90deg / 360.0


def h90k90rot_to_hferad(h90rot: float, k90rot: float) -> float:
    """Joint-side C3 h90/k90 rotations -> model hfe radians."""
    h90deg = h90rot * 360.0
    _ = k90rot
    hfe_deg = h90deg + 40.0
    return hfe_deg / 360.0 * (2 * math.pi)


def h90k90rot_to_kferad(h90rot: float, k90rot: float) -> float:
    """Joint-side C3 h90/k90 rotations -> model kfe radians."""
    h90deg = h90rot * 360.0
    k90deg = k90rot * 360.0
    kfe_deg = k90deg - h90deg + 10.0
    return kfe_deg / 360.0 * (2 * math.pi)


def rad_to_joint_rot(rad: float) -> float:
    return rad / (2.0 * math.pi)


def joint_rot_to_rad(rot: float) -> float:
    return rot * (2.0 * math.pi)


def apply_reverse_to_vector(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    for i, name in enumerate(MODEL_JOINTS):
        if name in REVERSE_LIST:
            out[i] *= -1.0
    return out


def motor_side_to_joint_side_rot(motor_rot: float) -> float:
    return motor_rot / GEAR_RATIO


def joint_side_to_motor_side_rot(joint_rot: float) -> float:
    return joint_rot * GEAR_RATIO


def motor_side_to_joint_side_rotps(motor_rotps: float) -> float:
    return motor_rotps / GEAR_RATIO


def joint_side_to_motor_side_rotps(joint_rotps: float) -> float:
    return joint_rotps * GEAR_RATIO


def c3_position_to_model_rad(robot, encoder_filter: EncoderSanityFilter | None = None) -> np.ndarray:
    """
    Read motor-side C3 encoder positions, guard against crazy raw values,
    divide by GEAR_RATIO, convert to model radians, then apply reverse_list
    before RL input.

    If encoder_filter is provided, bad raw samples are replaced by last good
    raw motor-side samples.
    """
    q = []

    for leg in LEGS:
        if encoder_filter is None:
            haa_motor_rot = float(robot.get_position(f"{leg}_haa"))
            h90_motor_rot = float(robot.get_position(f"{leg}_hfe"))
            k90_motor_rot = float(robot.get_position(f"{leg}_kfe"))
        else:
            haa_motor_rot = encoder_filter.read_position(robot, f"{leg}_haa")
            h90_motor_rot = encoder_filter.read_position(robot, f"{leg}_hfe")
            k90_motor_rot = encoder_filter.read_position(robot, f"{leg}_kfe")

        # Motor-side encoder -> joint-side C3 rotations.
        haa_joint_rot = motor_side_to_joint_side_rot(haa_motor_rot)
        h90_joint_rot = motor_side_to_joint_side_rot(h90_motor_rot)
        k90_joint_rot = motor_side_to_joint_side_rot(k90_motor_rot)

        # Joint-side C3 rotations -> model radians.
        haa_rad = joint_rot_to_rad(haa_joint_rot)
        hfe_rad = h90k90rot_to_hferad(h90_joint_rot, k90_joint_rot)
        kfe_rad = h90k90rot_to_kferad(h90_joint_rot, k90_joint_rot)

        q.extend([haa_rad, hfe_rad, kfe_rad])

    q = np.asarray(q, dtype=np.float32)
    q = apply_reverse_to_vector(q)
    return q


def c3_velocity_to_model_radps(robot) -> np.ndarray:
    """
    Read motor-side C3 encoder velocities, divide by GEAR_RATIO,
    convert to model rad/s, then apply reverse_list before RL input.
    """
    qd = []

    for leg in LEGS:
        haa_motor_rotps = float(robot.get_velocity(f"{leg}_haa"))
        h90_motor_rotps = float(robot.get_velocity(f"{leg}_hfe"))
        k90_motor_rotps = float(robot.get_velocity(f"{leg}_kfe"))

        # Motor-side velocity -> joint-side C3 rot/s.
        haa_joint_rotps = motor_side_to_joint_side_rotps(haa_motor_rotps)
        h90_joint_rotps = motor_side_to_joint_side_rotps(h90_motor_rotps)
        k90_joint_rotps = motor_side_to_joint_side_rotps(k90_motor_rotps)

        # Joint-side C3 rot/s -> model rad/s.
        haa_radps = joint_rot_to_rad(haa_joint_rotps)
        hfe_radps = joint_rot_to_rad(h90_joint_rotps)
        kfe_radps = joint_rot_to_rad(k90_joint_rotps - h90_joint_rotps)

        qd.extend([haa_radps, hfe_radps, kfe_radps])

    qd = np.asarray(qd, dtype=np.float32)
    qd = apply_reverse_to_vector(qd)
    return qd


def clamp_c3_motor_position(motor: str, target: float) -> float:
    if motor.endswith("_haa"):
        lo, hi = C3_LIMITS["haa"]
    elif motor.endswith("_hfe"):
        lo, hi = C3_LIMITS["hfe"]
    elif motor.endswith("_kfe"):
        lo, hi = C3_LIMITS["kfe"]
    else:
        raise ValueError(f"Unknown motor type for clamp: {motor}")

    return float(np.clip(target, lo, hi))


def model_rad_targets_to_c3_motor_targets(target_model_rad: np.ndarray) -> dict[str, float]:
    """
    Convert 12-D model radian targets into final C3 motor-side rotation targets.

    Order:
      1. target_model_rad is in policy/model convention.
      2. reverse_list is applied after model output.
      3. model HAA/HFE/KFE radians -> joint-side C3 rotations.
      4. joint-side C3 rotations * GEAR_RATIO -> motor-side C3 rotations.
      5. clamp in motor-side C3 rotations.
    """
    target_model_rad = np.asarray(target_model_rad, dtype=np.float32).reshape(NUM_JOINTS)

    # Reverse after model output, before conversion functions.
    hw_model_rad = apply_reverse_to_vector(target_model_rad)

    targets: dict[str, float] = {}

    for leg_i, leg in enumerate(LEGS):
        base = leg_i * 3

        haa_rad = float(hw_model_rad[base + 0])
        hfe_rad = float(hw_model_rad[base + 1])
        kfe_rad = float(hw_model_rad[base + 2])

        # Model radians -> joint-side C3 rotations.
        haa_joint_rot = rad_to_joint_rot(haa_rad)
        h90_joint_rot = hfekferad_to_h90rot(hfe_rad, kfe_rad)
        k90_joint_rot = hfekferad_to_k90rot(hfe_rad, kfe_rad)

        # Joint-side C3 rotations -> motor-side C3 rotations.
        haa_motor_rot = joint_side_to_motor_side_rot(haa_joint_rot)
        h90_motor_rot = joint_side_to_motor_side_rot(h90_joint_rot)
        k90_motor_rot = joint_side_to_motor_side_rot(k90_joint_rot)

        # Clamp after * GEAR_RATIO.
        targets[f"{leg}_haa"] = clamp_c3_motor_position(f"{leg}_haa", haa_motor_rot)
        targets[f"{leg}_hfe"] = clamp_c3_motor_position(f"{leg}_hfe", h90_motor_rot)
        targets[f"{leg}_kfe"] = clamp_c3_motor_position(f"{leg}_kfe", k90_motor_rot)

    return targets


def set_c3_targets(robot, targets: dict[str, float]) -> None:
    for motor in MODEL_JOINTS:
        robot.set_position(motor, float(targets[motor]))


def interpolate_c3_targets(robot, targets: dict[str, float], duration: float = 2.0) -> None:
    threads = []

    for motor in MODEL_JOINTS:
        target = float(targets[motor])
        print(f"  {motor:8} -> {target:+.6f} motor rot")
        threads.append(robot.interpolate(motor, target, duration))

    for thread in threads:
        thread.join()


def print_c3_targets(title: str, targets: dict[str, float]) -> None:
    print(title)
    for motor in MODEL_JOINTS:
        print(f"  {motor:8} {targets[motor]:+.6f}")



# ============================================================
# Position-derived velocity
# ============================================================

class PositionDifferentiator:
    """
    Computes model-side joint velocity from model-side joint position.

    Why this exists:
      - C3 encoders are motor-side, and c3_position_to_model_rad() already divides
        by GEAR_RATIO and converts into model radians.
      - r.get_velocity() was observed producing impossible spikes on at least one
        channel while positions remained plausible.
      - This class avoids r.get_velocity() entirely for RL input.

    Input:
      q_model_rad, shape (12,), already in RL/model convention and already reversed.

    Output:
      qd_model_rad_s, shape (12,), filtered and clipped.
    """

    def __init__(
        self,
        alpha: float = JOINT_VEL_FILTER_ALPHA,
        clip_rad_s: float = JOINT_VEL_CLIP_RAD_S,
    ):
        self.alpha = float(alpha)
        self.clip_rad_s = float(clip_rad_s)
        self.prev_t: float | None = None
        self.prev_q: np.ndarray | None = None
        self.filtered_qd = np.zeros(NUM_JOINTS, dtype=np.float32)

    def reset(self, q_model_rad: np.ndarray | None = None) -> None:
        self.prev_t = monotonic()
        self.prev_q = None if q_model_rad is None else np.asarray(q_model_rad, dtype=np.float32).copy()
        self.filtered_qd[:] = 0.0

    def update(self, q_model_rad: np.ndarray) -> np.ndarray:
        q = np.asarray(q_model_rad, dtype=np.float32).reshape(NUM_JOINTS)
        now = monotonic()

        if self.prev_t is None or self.prev_q is None:
            self.prev_t = now
            self.prev_q = q.copy()
            self.filtered_qd[:] = 0.0
            return self.filtered_qd.copy()

        dt = now - self.prev_t
        if dt <= 1e-5:
            return self.filtered_qd.copy()

        raw_qd = (q - self.prev_q) / dt
        raw_qd = np.clip(raw_qd, -self.clip_rad_s, self.clip_rad_s)

        self.filtered_qd = (
            (1.0 - self.alpha) * self.filtered_qd
            + self.alpha * raw_qd
        ).astype(np.float32)

        self.prev_t = now
        self.prev_q = q.copy()

        return self.filtered_qd.copy()


# ============================================================
# Observation helpers
# ============================================================

def build_estimator_obs(
    imu_values,
    joint_angles_model_rad: np.ndarray,
    joint_velocities_model_rad_s: np.ndarray,
    last_action_for_obs: np.ndarray,
) -> np.ndarray:
    joint_pos_rel = np.asarray(joint_angles_model_rad, dtype=np.float32) - DEFAULT_POSE
    joint_vel = np.asarray(joint_velocities_model_rad_s, dtype=np.float32)
    last_action = np.asarray(last_action_for_obs, dtype=np.float32)

    return np.concatenate([
        imu_values.gyro_rad_s.astype(np.float32),
        imu_values.gravity_unit.astype(np.float32),
        joint_pos_rel,
        joint_vel,
        last_action,
    ]).astype(np.float32)


def build_policy_obs(
    imu_values,
    estimated_linvel: np.ndarray,
    joint_angles_model_rad: np.ndarray,
    joint_velocities_model_rad_s: np.ndarray,
    last_action_for_obs: np.ndarray,
) -> np.ndarray:
    joint_pos_rel = np.asarray(joint_angles_model_rad, dtype=np.float32) - DEFAULT_POSE
    joint_vel = np.asarray(joint_velocities_model_rad_s, dtype=np.float32)
    last_action = np.asarray(last_action_for_obs, dtype=np.float32)

    return np.concatenate([
        np.asarray(estimated_linvel, dtype=np.float32),
        imu_values.gyro_rad_s.astype(np.float32),
        imu_values.gravity_unit.astype(np.float32),
        joint_pos_rel,
        joint_vel,
        last_action,
        COMMAND,
    ]).astype(np.float32)


# ============================================================
# Keyboard emergency stop
# ============================================================

class TerminalCommandReader:
    """
    Non-blocking terminal key reader.

    Keys:
      q       emergency stop: calls r.es() and exits loop
      space   zero command
      w/s     forward command +/-
      j/l     strafe command +/-
      a/d     yaw command +/-

    Command vector:
      COMMAND = [forward, strafe, yaw]
    """

    def __init__(self):
        self.enabled = False
        self.fd = None
        self.old_settings = None
        self.estop_requested = False

    def __enter__(self):
        if sys.stdin.isatty():
            self.fd = sys.stdin.fileno()
            self.old_settings = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            self.enabled = True
        else:
            print("WARNING: stdin is not a TTY, so keyboard command control is disabled.")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled and self.old_settings is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def poll(self) -> bool:
        """
        Poll terminal input and update COMMAND in-place.

        Returns:
          True if emergency stop was requested, otherwise False.
        """
        if not self.enabled:
            return False

        changed = False

        while True:
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            if not readable:
                break

            ch = sys.stdin.read(1)

            if ch.lower() == "q":
                self.estop_requested = True
                return True

            if ch == " ":
                COMMAND[:] = 0.0
                changed = True
                continue

            ch = ch.lower()

            if ch == "w":
                COMMAND[0] += COMMAND_STEPS[0]
                changed = True
            elif ch == "s":
                COMMAND[0] -= COMMAND_STEPS[0]
                changed = True
            elif ch == "j":
                COMMAND[1] += COMMAND_STEPS[1]
                changed = True
            elif ch == "l":
                COMMAND[1] -= COMMAND_STEPS[1]
                changed = True
            elif ch == "a":
                COMMAND[2] += COMMAND_STEPS[2]
                changed = True
            elif ch == "d":
                COMMAND[2] -= COMMAND_STEPS[2]
                changed = True

        if changed:
            np.clip(COMMAND, -COMMAND_LIMITS, COMMAND_LIMITS, out=COMMAND)
            print(
                f"\nCOMMAND updated: "
                f"forward={COMMAND[0]:+.2f}, "
                f"strafe={COMMAND[1]:+.2f}, "
                f"yaw={COMMAND[2]:+.2f}"
            )

        return False


# ============================================================
# Debug printing
# ============================================================

def arr_str(x: np.ndarray, precision: int = 3) -> str:
    return np.array2string(
        np.asarray(x),
        precision=precision,
        suppress_small=False,
        separator=", ",
        max_line_width=200,
    )


def print_debug(
    step: int,
    imu_values,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    obs42: np.ndarray,
    est_linvel: np.ndarray,
    obs48: np.ndarray,
    action_policy: np.ndarray,
    target_model_rad: np.ndarray,
    c3_targets: dict[str, float],
) -> None:
    print("\n" + "=" * 80)
    print(f"step={step}  imu_age={imu_values.age_s:.3f}s  frame={imu_values.frame_count}")
    print(f"rpy_deg:       {arr_str(imu_values.rpy_deg)}")
    print(f"gyro_rad_s:    {arr_str(imu_values.gyro_rad_s)}")
    print(f"gravity_unit:  {arr_str(imu_values.gravity_unit)}")
    print(f"joint_pos_rad: {arr_str(joint_pos)}")
    print(f"joint_vel_rps: {arr_str(joint_vel)}")
    print(f"est_linvel:    {arr_str(est_linvel)}")
    print(f"command:       {arr_str(COMMAND)}")
    print(f"action_policy: {arr_str(action_policy)}")
    print(f"target_rad:    {arr_str(target_model_rad)}")
    print(f"obs42:         {arr_str(obs42)}")
    print(f"obs48:         {arr_str(obs48)}")
    print("c3_targets motor-side rot:")
    for motor in MODEL_JOINTS:
        print(f"  {motor:8} {c3_targets[motor]:+.6f}")
    print("=" * 80)


# ============================================================
# Main RL deployment
# ============================================================

def wait_for_imu(imu: EbimuRlSensor) -> None:
    print("Waiting for fresh IMU sample...")
    while True:
        try:
            values = imu.get_rl_imu_values(max_age_s=IMU_MAX_AGE_S)
            print(f"IMU ready: rpy={arr_str(values.rpy_deg)}, gyro={arr_str(values.gyro_rad_s)}, g={arr_str(values.gravity_unit)}")
            return
        except ImuNotReadyError as exc:
            print(f"\rIMU not ready: {exc}", end="", flush=True)
            sleep(0.05)


def reset_imu_right_before_rl_loop(imu: EbimuRlSensor) -> None:
    """
    Stop and restart/reconfigure the EBIMU immediately before the RL loop.

    This clears old serial buffers, resets the background reader state, and forces
    the estimator history to be initialized from fresh IMU samples collected after
    the final robot pose setup.
    """
    print("\nResetting IMU immediately before RL loop...")
    try:
        imu.stop(join_timeout_s=1.0)
    except Exception as exc:
        print(f"WARNING: imu.stop() during reset raised {type(exc).__name__}: {exc}")

    sleep(0.2)

    imu.start()
    wait_for_imu(imu)
    print("IMU reset complete. RL history will be rebuilt from fresh samples.\n")


def initialize_history(
    robot,
    imu: EbimuRlSensor,
    window_size: int,
    last_action_for_obs: np.ndarray,
    pos_differentiator: PositionDifferentiator,
    encoder_filter: EncoderSanityFilter,
) -> deque:
    obs_history = deque(maxlen=window_size)

    imu_values = imu.get_rl_imu_values(max_age_s=IMU_MAX_AGE_S)
    joint_pos = c3_position_to_model_rad(robot, encoder_filter)

    # Initialize position-derived velocity from the current pose.
    # First velocity sample is intentionally zero.
    pos_differentiator.reset(joint_pos)
    joint_vel = pos_differentiator.update(joint_pos)

    obs42 = build_estimator_obs(imu_values, joint_pos, joint_vel, last_action_for_obs)

    for _ in range(window_size):
        obs_history.append(obs42.copy())

    return obs_history


def run_policy_loop(robot, imu: EbimuRlSensor, models: LoadedModels) -> None:
    last_action_for_obs = np.zeros(NUM_JOINTS, dtype=np.float32)
    pos_differentiator = PositionDifferentiator()
    encoder_filter = EncoderSanityFilter()
    obs_history = initialize_history(
        robot,
        imu,
        models.window_size,
        last_action_for_obs,
        pos_differentiator,
        encoder_filter,
    )

    print("\nStarting RL loop.")
    print("Keyboard controls:")
    print("  q: emergency stop")
    print("  space: zero command")
    print("  w/s: forward +/-")
    print("  j/l: strafe +/-")
    print("  a/d: yaw +/-")
    print(f"Initial COMMAND=[{COMMAND[0]:+.2f}, {COMMAND[1]:+.2f}, {COMMAND[2]:+.2f}]")
    print(f"CTRL_HZ={CTRL_HZ}, GEAR_RATIO={GEAR_RATIO}, ACTION_SCALE_RAD={ACTION_SCALE_RAD}")
    print(f"Velocity source: finite difference of gear-corrected position, clipped to ±{JOINT_VEL_CLIP_RAD_S} rad/s")
    print(f"Velocity low-pass alpha: {JOINT_VEL_FILTER_ALPHA}")
    print("Encoder guard: reject raw motor-side encoder values outside original C3 clamp ranges and reuse last good value")
    print(f"Fall detector: gravity_z > {FALL_GZ_THRESHOLD} -> r.es()\n")

    step = 0
    next_tick = monotonic()
    last_print = monotonic()

    with TerminalCommandReader() as command_reader:
        while True:
            now = monotonic()
            if now < next_tick:
                sleep(next_tick - now)
            else:
                # If late, do not accumulate an unbounded backlog.
                next_tick = now

            next_tick += CTRL_DT

            if command_reader.poll():
                print("\nEmergency stop key q pressed. Calling r.es().")
                robot.es()
                return

            try:
                imu_values = imu.get_rl_imu_values(max_age_s=IMU_MAX_AGE_S)
                gravity_z = float(imu_values.gravity_unit[2])

                if gravity_z > FALL_GZ_THRESHOLD:
                    print(f"\nFALL DETECTED: gravity_z={gravity_z:+.3f} > {FALL_GZ_THRESHOLD:+.3f}. Calling r.es().")
                    robot.es()
                    return

                # Read current hardware state.
                # C3 encoders are motor-side, so c3_position_to_model_rad()
                # divides by GEAR_RATIO first.
                joint_pos = c3_position_to_model_rad(robot, encoder_filter)

                # IMPORTANT:
                # Do not use r.get_velocity() for RL input. Compute velocity
                # from position because C3 velocity produced impossible spikes.
                joint_vel = pos_differentiator.update(joint_pos)

                # Build estimator observation.
                obs42 = build_estimator_obs(imu_values, joint_pos, joint_vel, last_action_for_obs)
                obs_history.append(obs42.copy())

                window = np.asarray(list(obs_history), dtype=np.float32).reshape(1, -1)

                with torch.no_grad():
                    window_tensor = torch.from_numpy(window).to(models.device)
                    est_linvel = (
                        models.estimator
                        .estimate_velocity(window_tensor)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                # Build policy observation.
                obs48 = build_policy_obs(imu_values, est_linvel, joint_pos, joint_vel, last_action_for_obs)
                obs_normalized = ((obs48 - models.obs_mean) / models.obs_std).astype(np.float32)

                with torch.no_grad():
                    obs_tensor = torch.from_numpy(obs_normalized).to(models.device).unsqueeze(0)
                    raw_action = models.policy(obs_tensor).squeeze(0)
                    action_policy = torch.tanh(raw_action).cpu().numpy().astype(np.float32)

                # Model output -> model rad target.
                # ACTION_SCALE_RAD is set to match the sim checkpoint value.
                target_model_rad = DEFAULT_POSE + action_policy * ACTION_SCALE_RAD

                # Convert to final C3 motor-side targets.
                # Internally: reverse output -> model-to-C3 -> *8 -> clamp.
                c3_targets = model_rad_targets_to_c3_motor_targets(target_model_rad)

                # Command C3.
                set_c3_targets(robot, c3_targets)

                # User-confirmed: last_action is reversed before observation input.
                last_action_for_obs = apply_reverse_to_vector(action_policy)

                step += 1

                if monotonic() - last_print >= PRINT_DT:
                    last_print = monotonic()
                    print_debug(
                        step=step,
                        imu_values=imu_values,
                        joint_pos=joint_pos,
                        joint_vel=joint_vel,
                        obs42=obs42,
                        est_linvel=est_linvel,
                        obs48=obs48,
                        action_policy=action_policy,
                        target_model_rad=target_model_rad,
                        c3_targets=c3_targets,
                    )

            except ImuNotReadyError as exc:
                print(f"\nIMU not ready/stale, holding last commanded position: {exc}")
                continue

            except Exception as exc:
                # User-confirmed general exception behavior: hold last position.
                print(f"\nERROR in RL loop: {type(exc).__name__}: {exc}")
                print("Holding last commanded position. Press q to emergency-stop or Ctrl+C to exit.")
                sleep(0.02)
                continue


def main() -> int:
    print("============================================================")
    print("Orthrus RL deployment with 8:1 C3 gearbox fix")
    print("============================================================")
    print("C3/motor encoder reads are divided by 8 before RL input.")
    print("RL/model outputs are multiplied by 8 before C3 commands.")
    print("C3 clamps are applied after multiplying by 8.")
    print("============================================================\n")

    models = load_models()

    print(f"Connecting robot on {CAN_IFACE}...")
    robot = Orthrus(MOTORS, CAN_IFACE)
    sleep(1)

    # Match your existing startup behavior.
    robot.es()
    sleep(1)

    imu = EbimuRlSensor(
        port=IMU_PORT,
        rate_divisor=IMU_RATE_DIVISOR,
        configure=True,
        apply_sim_transform=True,
    )

    try:
        print(f"Starting IMU on {IMU_PORT}...")
        imu.start()
        wait_for_imu(imu)

        input("\nPress Enter to home motors...")

        home_all(robot)

        # Move to model zero pose using the fixed gear-ratio conversion.
        # With gear=8:
        #   hfe model 0 -> h90 joint -0.111111 -> motor -0.888889
        #   kfe model 0 -> k90 joint -0.138889 -> motor -1.111111
        zero_model_targets = model_rad_targets_to_c3_motor_targets(np.zeros(NUM_JOINTS, dtype=np.float32))

        print("\nMoving all joints to model zero pose using gear-ratio-fixed C3 targets.")
        print("Expected HFE motor target about -0.888889, KFE about -1.111111.")
        interpolate_c3_targets(robot, zero_model_targets, duration=2.0)

        input("\nPress Enter to reset IMU and start continuous RL policy loop...")

        # IMPORTANT:
        # Reset/reconfigure the IMU at the last possible moment, after homing and
        # after moving into the start pose. run_policy_loop() then rebuilds the
        # velocity-estimator history from fresh post-reset samples.
        reset_imu_right_before_rl_loop(imu)

        run_policy_loop(robot, imu, models)

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt. Holding current commanded positions.")

    except Exception as exc:
        # User-confirmed general exception behavior: hold last position.
        print(f"\nFATAL ERROR: {type(exc).__name__}: {exc}")
        print("Holding current commanded positions.")

    finally:
        print("Stopping IMU thread.")
        imu.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
