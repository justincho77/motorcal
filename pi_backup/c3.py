# c3.py
# By js314
# This inherits the original parsec.py, with the same interface, but with a CAN bus.

import can
import struct
import threading
import queue
import logging
import os
import json
import time
import math
from collections import deque
from typing import Optional, Callable, Any, Dict

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# Motor name -> (bridge, channel) mapping
# Update this to match your wiring
MOTORS = {
    "fl_hfe": (1, "A"),
    "fl_kfe": (1, "B"),

    "fr_kfe": (2, "A"),
    "fr_hfe": (2, "B"),

    "fr_haa": (3, "A"),
    "fl_haa": (3, "B"),

    "rr_haa": (4, "A"),
    "rl_haa": (4, "B"),

    "rl_hfe": (5, "A"),
    "rl_kfe": (5, "B"),

    "rr_kfe": (6, "A"),
    "rr_hfe": (6, "B"),
}


class Orthrus:
    # ODrive axis states
    IDLE = 1
    CLOSED_LOOP = 8

    def __init__(
        self,
        motors: Dict[str, tuple] = None,
        channel: str = "can0",
        bitrate: int = 500000,
        dead_threshold: float = 2.0,
    ):
        self.motor_map = motors or MOTORS
        self.names = list(self.motor_map.keys())
        self.motor_count = len(self.motor_map)

        # Reverse lookup: (bridge, channel) -> nid
        self._reverse_map = {v: k for k, v in self.motor_map.items()}

        # ---- CAN bus ----
        self.bus = can.Bus(channel=channel, interface="socketcan", bitrate=bitrate)
        self._lock = threading.Lock()

        # ---- Per-motor state ----
        self._pos = {nid: 0.0 for nid in self.names}
        self._vel = {nid: 0.0 for nid in self.names}
        self._voltage = {nid: 0.0 for nid in self.names}
        self._torque_meas = {nid: 0.0 for nid in self.names}
        self._torque_cmd = {nid: 0.0 for nid in self.names}

        # Last position target sent for each motor.
        # User-space command is useful for introspection; raw command is what
        # zero_absolute() uses so it does not depend on current measured position.
        self._last_commanded_position = {nid: None for nid in self.names}
        self._last_commanded_raw = {nid: None for nid in self.names}

        self.last_response = {nid: 0.0 for nid in self.names}
        self.last_voltage_update = {nid: 0.0 for nid in self.names}
        self.last_torque_update = {nid: 0.0 for nid in self.names}

        # Bridge-level debug counters
        self._debug = {}

        # Moving average for position/velocity filtering
        self.filter_size = 10
        self.moving_average: Dict[str, deque] = {
            nid: deque(maxlen=self.filter_size) for nid in self.names
        }

        # Monitoring
        self.dead_threshold = dead_threshold

        # Load offset configs
        if os.path.exists("pulsar_offsets.json"):
            with open("pulsar_offsets.json", "r") as f:
                self.offsets = json.load(f)
        else:
            self.offsets = {nid: 0.0 for nid in self.names}

        # Load reverse direction configs
        if os.path.exists("pulsar_reverse_directions.json"):
            with open("pulsar_reverse_directions.json", "r") as f:
                self.reverse_directions = json.load(f)
        else:
            self.reverse_directions = {nid: False for nid in self.names}

        # Interpolation motion state
        self.motion_running: Dict[str, bool] = {}
        self.motion_running_lock = threading.Lock()
        self.motion_threads: Dict[str, threading.Thread] = {}
        self.motion_threads_lock = threading.Lock()
        self.motion_locks: Dict[str, threading.Lock] = {}
        self.motion_locks_lock = threading.Lock()

        # ---- CAN ID lookup table ----
        self._rx_lookup = {}
        for nid, (bridge, ch) in self.motor_map.items():
            self._rx_lookup[self._can_id_posvel(bridge, ch)] = (nid, "posvel")
            self._rx_lookup[self._can_id_voltage(bridge, ch)] = (nid, "voltage")
            self._rx_lookup[self._can_id_torque(bridge, ch)] = (nid, "torque")
        for bridge in set(b for b, _ in self.motor_map.values()):
            self._rx_lookup[self._can_id_debug(bridge)] = (bridge, "debug")

        # ---- Threads ----
        self.running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)

        self.start()

    # =================================================================
    # CAN ID helpers (same as original Orthrus)
    # =================================================================

    @staticmethod
    def _can_id_posvel(bridge, channel):
        return bridge * 0x100 + (0x01 if channel == "A" else 0x21)

    @staticmethod
    def _can_id_voltage(bridge, channel):
        return bridge * 0x100 + (0x02 if channel == "A" else 0x22)

    @staticmethod
    def _can_id_torque(bridge, channel):
        return bridge * 0x100 + (0x03 if channel == "A" else 0x23)

    @staticmethod
    def _can_id_set_state(bridge, channel):
        return bridge * 0x100 + (0x10 if channel == "A" else 0x30)

    @staticmethod
    def _can_id_set_pos(bridge, channel):
        return bridge * 0x100 + (0x11 if channel == "A" else 0x31)

    @staticmethod
    def _can_id_save(bridge, channel):
        return bridge * 0x100 + (0x12 if channel == "A" else 0x32)

    @staticmethod
    def _can_id_reboot(bridge, channel):
        return bridge * 0x100 + (0x14 if channel == "A" else 0x34)

    @staticmethod
    def _can_id_get_torque(bridge, channel):
        return bridge * 0x100 + (0x15 if channel == "A" else 0x35)

    @staticmethod
    def _can_id_bridge_reboot(bridge):
        return bridge * 0x100 + 0xFF

    @staticmethod
    def _can_id_debug(bridge):
        return bridge * 0x100 + 0xFF

    # =================================================================
    # CAN encoding / decoding
    # =================================================================

    @staticmethod
    def _encode_int32(value):
        scaled = int(round(value * 10000))
        return struct.pack(">i", scaled)

    @staticmethod
    def _decode_int32(data, offset=0):
        raw = struct.unpack_from(">i", data, offset)[0]
        return raw / 10000.0

    def _send(self, arb_id, data):
        msg = can.Message(arbitration_id=arb_id, data=data, is_extended_id=False)
        self.bus.send(msg)

    # =================================================================
    # Receiver thread
    # =================================================================

    def _rx_loop(self):
        while self.running:
            msg = self.bus.recv(timeout=0.1)
            if msg is None:
                continue

            entry = self._rx_lookup.get(msg.arbitration_id)
            if entry is None:
                continue

            now = time.time()

            with self._lock:
                if entry[1] == "posvel" and msg.dlc == 8:
                    nid = entry[0]
                    pos = self._decode_int32(msg.data, 0)
                    vel = self._decode_int32(msg.data, 4)
                    self._pos[nid] = pos
                    self._vel[nid] = vel
                    self.moving_average[nid].append((pos, vel))
                    self.last_response[nid] = now

                elif entry[1] == "voltage" and msg.dlc == 4:
                    nid = entry[0]
                    self._voltage[nid] = self._decode_int32(msg.data, 0)
                    self.last_voltage_update[nid] = now

                elif entry[1] == "torque" and msg.dlc == 8:
                    nid = entry[0]
                    self._torque_meas[nid] = self._decode_int32(msg.data, 0)
                    self._torque_cmd[nid] = self._decode_int32(msg.data, 4)
                    self.last_torque_update[nid] = now

                elif entry[1] == "debug" and msg.dlc == 8:
                    d = msg.data
                    self._debug[entry[0]] = {
                        "a_ok": d[0],
                        "a_crc": d[1],
                        "b_ok": d[2],
                        "b_crc": d[3],
                        "can_tx_err": d[4],
                        "can_rx_err": d[5],
                        "can_full": d[6],
                        "time": now,
                    }

    # =================================================================
    # Lifecycle
    # =================================================================

    def start(self):
        self._rx_thread.start()
        logger.info("Orthrus started.")

    def stop(self):
        self._shutdown()

    def _shutdown(self):
        if not self.running:
            return
        self.running = False
        self._rx_thread.join(timeout=2)
        self.bus.shutdown()
        logger.info("Shutdown complete.")

    def __del__(self):
        self._shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._shutdown()

    # =================================================================
    # Position / velocity reading
    # =================================================================

    def get_position(self, nid: str) -> Optional[float]:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return None
        with self._lock:
            if not self.moving_average[nid]:
                return None
            pos = (
                sum(p for p, v in self.moving_average[nid])
                / len(self.moving_average[nid])
                - self.offsets.get(nid, 0.0)
            )
            return -pos if self.reverse_directions.get(nid, False) else pos

    def get_velocity(self, nid: str) -> Optional[float]:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return None
        with self._lock:
            if not self.moving_average[nid]:
                return None
            vel = sum(v for p, v in self.moving_average[nid]) / len(
                self.moving_average[nid]
            )
            return -vel if self.reverse_directions.get(nid, False) else vel

    def get_posvel(self, nid: str) -> Optional[tuple]:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return None
        with self._lock:
            if not self.moving_average[nid]:
                return None
            avg_pos = (
                sum(p for p, v in self.moving_average[nid])
                / len(self.moving_average[nid])
                - self.offsets.get(nid, 0.0)
            )
            avg_vel = sum(v for p, v in self.moving_average[nid]) / len(
                self.moving_average[nid]
            )
            if self.reverse_directions.get(nid, False):
                avg_pos = -avg_pos
                avg_vel = -avg_vel
            return (avg_pos, avg_vel)

    # =================================================================
    # Motor commands
    # =================================================================

    def set_position(self, nid: str, position: float):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return

        # Safety filter
        MAX_INSTANT_JUMP = 3.0
        current_pos = self.get_position(nid)
        if current_pos is not None:
            delta = abs(position - current_pos)
            if delta > MAX_INSTANT_JUMP:
                logger.critical(
                    f"SAFETY TRIGGER: {nid} commanded jump of {delta:.3f} turns! "
                    f"(Curr: {current_pos:.2f} -> Req: {position:.2f}). Command Dropped."
                )
                return

        actual_position = (
            -position if self.reverse_directions.get(nid, False) else position
        )
        raw_pos = actual_position + self.offsets.get(nid, 0.0)

        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_set_pos(bridge, ch)
        self._send(arb_id, self._encode_int32(raw_pos))

        with self._lock:
            self._last_commanded_position[nid] = position
            self._last_commanded_raw[nid] = raw_pos

    def closed_loop(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_set_state(bridge, ch)
        self._send(arb_id, bytes([self.CLOSED_LOOP]))
        logger.info(f"Set {nid} to CLOSED_LOOP_CONTROL")

    def idle(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_set_state(bridge, ch)
        self._send(arb_id, bytes([self.IDLE]))
        logger.info(f"Set {nid} to IDLE")

    def closed_loop_all(self):
        for nid in self.names:
            self.closed_loop(nid)

    def idle_all(self):
        for nid in self.names:
            self.idle(nid)

    def closed_loop_leg(self, leg: str):
        for nid in self.names:
            if nid.startswith(leg):
                self.closed_loop(nid)

    def idle_leg(self, leg: str):
        for nid in self.names:
            if nid.startswith(leg):
                self.idle(nid)

    def save_configuration(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_save(bridge, ch)
        self._send(arb_id, b"")
        logger.info(f"Saving configuration on {nid}")

    def reboot(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_reboot(bridge, ch)
        self._send(arb_id, b"")
        logger.info(f"Rebooting {nid}")
    
    def reboot_leg(self, leg: str):
        for nid in self.names:
            if nid.startswith(leg):
                self.reboot(nid)
    
    def reboot_all(self):
        for nid in self.names:
            self.reboot(nid)

    def reboot_bridge(self, bridge: int):
        arb_id = self._can_id_bridge_reboot(bridge)
        self._send(arb_id, b"")
        logger.info(f"Rebooting bridge {bridge}")

    def estop(self):
        self.idle_all()

    def es(self):
        self.idle_all()

    # =================================================================
    # Torque
    # =================================================================

    def request_torque(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        bridge, ch = self.motor_map[nid]
        arb_id = self._can_id_get_torque(bridge, ch)
        self._send(arb_id, b"")

    def get_torque(self, nid: str) -> Optional[tuple]:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return None
        with self._lock:
            return self._torque_meas[nid], self._torque_cmd[nid]

    # =================================================================
    # Offset management
    # =================================================================

    def set_offset(self, nid: str, offset: Optional[float] = 0.0):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        with self._lock:
            if not self.moving_average[nid]:
                logger.error(
                    f"Cannot set offset for {nid}: no position data available."
                )
                return
            raw_pos = sum(p for p, v in self.moving_average[nid]) / len(
                self.moving_average[nid]
            )
        self.offsets[nid] = raw_pos - (
            -offset if self.reverse_directions.get(nid, False) else offset
        )
        with open("pulsar_offsets.json", "w") as f:
            json.dump(self.offsets, f)
        logger.info(
            f"Set offset for {nid} to {self.offsets[nid]} (user target was {offset})"
        )

    def clear_offset(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        self.offsets[nid] = 0.0
        with open("pulsar_offsets.json", "w") as f:
            json.dump(self.offsets, f)
        logger.info(f"Cleared offset for {nid}.")

    def zero_all(self):
        for nid in self.names:
            self.set_offset(nid, 0.0)

    def zero(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        self.set_offset(nid, 0.0)

    def _save_offsets(self):
        with open("pulsar_offsets.json", "w") as f:
            json.dump(self.offsets, f)

    def zero_absolute(
        self,
        nid: str,
        commanded_position: Optional[float] = None,
    ):
        """Zero using the commanded target instead of the measured position.

        If commanded_position is omitted, the last raw target sent by set_position()
        is used. If commanded_position is provided, it is interpreted in the same
        user-space coordinates as set_position().
        """
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return

        if commanded_position is None:
            with self._lock:
                raw_cmd = self._last_commanded_raw.get(nid)
            if raw_cmd is None:
                logger.error(
                    f"Cannot zero_absolute {nid}: no commanded position has been recorded."
                )
                return
        else:
            actual_position = (
                -commanded_position
                if self.reverse_directions.get(nid, False)
                else commanded_position
            )
            raw_cmd = actual_position + self.offsets.get(nid, 0.0)

        self.offsets[nid] = raw_cmd
        self._save_offsets()

        # The old command target is now user-space zero, without changing the
        # raw target that was already sent to the bridge.
        with self._lock:
            self._last_commanded_position[nid] = 0.0
            self._last_commanded_raw[nid] = raw_cmd

        logger.info(f"Zeroed {nid} absolutely at raw commanded position {raw_cmd}")

    def zero_absolute_all(
        self,
        commanded_positions: Optional[Dict[str, float]] = None,
    ):
        """Run zero_absolute() for every motor.

        If commanded_positions is provided, it should map motor IDs to user-space
        commanded positions. Otherwise, each motor uses its last recorded command.
        """
        for nid in self.names:
            if commanded_positions is None:
                self.zero_absolute(nid)
            elif nid in commanded_positions:
                self.zero_absolute(nid, commanded_positions[nid])
            else:
                logger.warning(
                    f"Skipping zero_absolute for {nid}: no commanded position provided."
                )

    # =================================================================
    # Reverse direction
    # =================================================================

    def reverse(self, nid: str, rev: bool = True):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        self.reverse_directions[nid] = rev
        with open("pulsar_reverse_directions.json", "w") as f:
            json.dump(self.reverse_directions, f)
        logger.info(f"Set reverse direction for {nid} to {rev}")

    def get_reverse_direction(self, nid: str) -> bool:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return False
        return self.reverse_directions.get(nid, False)

    def toggle_reverse(self, nid: str):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        current = self.reverse_directions.get(nid, False)
        self.reverse(nid, not current)

    # =================================================================
    # Interpolated motion
    # =================================================================

    def interpolate_sync(
        self,
        nid: str,
        target: float,
        duration: float = 2.0,
        update_rate: float = 200.0,
        profile: str = "scurve",
    ):
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return
        done_event = threading.Event()
        self.interpolate(nid, target, duration, update_rate, profile, done_event.set)
        done_event.wait()

    def interpolate(
        self,
        nid: str,
        target: float,
        duration: float,
        update_rate: float = 200.0,
        profile: str = "scurve",
        done: Optional[Callable[[], None]] = None,
    ) -> Optional[threading.Thread]:
        if nid not in self.names:
            logger.error(f"Unknown motor ID {nid}")
            return

        if duration <= 0:
            logger.warning(
                f"Non-positive duration for interpolate on {nid}, sending step command."
            )
            self.set_position(nid, target)
            if done:
                try:
                    done()
                except Exception as e:
                    logger.error(f"Callback error in interpolate(done) for {nid}: {e}")
            return

        # Stop existing motion if running
        with self.motion_running_lock:
            if self.motion_running.get(nid, False):
                self.motion_running[nid] = False

        with self.motion_threads_lock:
            if nid in self.motion_threads:
                self.motion_threads[nid].join(timeout=0.01)

        with self.motion_locks_lock:
            if nid not in self.motion_locks:
                self.motion_locks[nid] = threading.Lock()

        thread = threading.Thread(
            target=self._motion_thread,
            args=(nid, target, duration, update_rate, profile, done),
            daemon=True,
        )
        with self.motion_threads_lock:
            self.motion_threads[nid] = thread
        with self.motion_running_lock:
            self.motion_running[nid] = True
        thread.start()
        return thread

    def _motion_thread(
        self,
        nid: str,
        target: float,
        duration: float,
        rate: float,
        profile: str,
        done: Optional[Callable[[], None]],
    ):
        interval = 1.0 / rate
        steps = max(2, int(duration * rate))

        start_pos = self.get_position(nid)
        if start_pos is None:
            logger.error(f"No position data from {nid}; can't interpolate.")
            with self.motion_running_lock:
                self.motion_running[nid] = False
            return

        delta = target - start_pos

        logger.info(
            f"[{nid}] interpolate({profile}) start={start_pos:.3f} "
            f"target={target:.3f} steps={steps} dur={duration:.3f}s"
        )

        start_time = time.time()

        for i in range(steps):
            with self.motion_running_lock:
                if not self.motion_running.get(nid, False):
                    logger.info(f"[{nid}] interpolate interrupted.")
                    return

            t = 1.0 if steps <= 1 else i / (steps - 1)

            if profile == "linear":
                s = t
            else:
                # S-curve: 3t^2 - 2t^3
                s = 3.0 * t * t - 2.0 * t * t * t

            pos = start_pos + delta * s
            self.set_position(nid, pos)

            next_time = start_time + i * interval
            remaining = next_time - time.time()
            if remaining > 0:
                time.sleep(remaining)

        # Final position exactly at target
        self.set_position(nid, target)
        with self.motion_running_lock:
            self.motion_running[nid] = False

        if done is not None:
            try:
                done()
            except Exception as e:
                logger.error(f"Callback error in interpolate(done) for {nid}: {e}")

        logger.info(f"[{nid}] interpolate({profile}) complete.")

    # =================================================================
    # Capture / reenact
    # =================================================================

    def capture(self, target=None) -> Dict[str, float]:
        if target is None:
            target = self.names
        captured = {}
        for nid in target:
            if nid not in self.names:
                logger.error(f"Unknown motor ID {nid}")
                continue
            pos = self.get_position(nid)
            if pos is not None:
                captured[nid] = pos
                logger.info(f"Captured position for {nid}: {pos:.3f}")
            else:
                logger.error(f"Failed to capture position for {nid}: no data.")
        return captured

    def capture_leg(self, leg: str) -> Dict[str, float]:
        target = [nid for nid in self.names if nid.startswith(leg)]
        rt = self.capture(target)
        simplified = {}
        for nid in rt:
            joint = nid.split("_")[1]
            simplified[joint] = rt[nid]
        return simplified

    def soft_reenact(
        self,
        captured: Dict[str, float],
        duration: float = 2.0,
        update_rate: float = 200.0,
        profile: str = "scurve",
    ):
        for nid in captured:
            if nid not in self.names:
                logger.error(f"Unknown motor ID {nid}")
                continue
            self.interpolate(nid, captured[nid], duration, update_rate, profile)

    def hard_reenact(self, captured: Dict[str, float]):
        for nid in captured:
            if nid not in self.names:
                logger.error(f"Unknown motor ID {nid}")
                continue
            self.set_position(nid, captured[nid])

    def reenact(self, **kwargs):
        self.soft_reenact(**kwargs)

    def reenact_leg(
        self,
        leg: str,
        captured: Dict[str, float],
        duration: float = 2.0,
        update_rate: float = 200.0,
        profile: str = "scurve",
    ):
        for joint in captured:
            nid = f"{leg}_{joint}"
            if nid in self.names:
                self.interpolate(nid, captured[joint], duration, update_rate, profile)
    
    def reenact_legs(
        self,
        captured: Dict[str,float],
        duration: float = 2.0,
        update_rate: float = 100.0,
        profile: str = "scurve",
    ):
        alldict = {}
        for leg in ['fl', 'fr', 'rl', 'rr']:
            for joint in captured:
                nid = f"{leg}_{joint}"
                if nid in self.names:
                    alldict[nid] = captured[joint]
        self.soft_reenact(alldict, duration, update_rate, profile)

    def hard_reenact_leg(self, leg: str, captured: Dict[str, float]):
        for joint in captured:
            nid = f"{leg}_{joint}"
            if nid in self.names:
                self.set_position(nid, captured[joint])

    # ================================================================
    # Kinematics
    # =================================================================

    # Forward / Inverse Kinematics
    @staticmethod
    def forward_kinematics(theta_rad, phi_rad, R = 200):
        x = -R * math.sin(theta_rad) - R * math.cos(phi_rad)
        y = -R * math.cos(theta_rad) + R * math.sin(phi_rad)
        return x, y
    
    @staticmethod
    def inverse_kinematics(x, y, R=200, elbow=1):
        # From:
        # x/R = -sin(theta) - cos(phi)
        # y/R = -cos(theta) + sin(phi)

        A = -x / R
        B = -y / R

        d = math.hypot(A, B)

        if d > 2:
            raise ValueError("Target is unreachable")

        gamma = math.atan2(B, A)
        alpha = math.acos(d / 2)

        # two possible IK branches
        lambda_u = gamma + elbow * alpha
        lambda_v = gamma - elbow * alpha

        theta_rad = math.pi / 2 - lambda_u
        phi_rad = -lambda_v

        return theta_rad, phi_rad

    def forward_leg(self, leg: str) -> Optional[tuple]:
        hfe_nid = f"{leg}_hfe"
        kfe_nid = f"{leg}_kfe"
        hfe_pos = self.get_position(hfe_nid)
        kfe_pos = self.get_position(kfe_nid)
        if hfe_pos is None or kfe_pos is None:
            logger.error(f"Cannot perform forward kinematics for {leg}: missing position data.")
            return None
        
        hfe_rad = (hfe_pos / 8) * (2 * math.pi)
        kfe_rad = (kfe_pos / 8) * (2 * math.pi)

        x, y = self.forward_kinematics(hfe_rad, kfe_rad)
        return x, y
    
    def inverse_leg(self, leg: str, x: float, y: float, profile : str = "scurve", elbow: int = 1, duration: float = 2.0, update_rate: float = 200.0):
        try:
            theta_rad, phi_rad = self.inverse_kinematics(x, y, elbow=elbow)
        except ValueError as e:
            logger.error(f"Inverse kinematics error for {leg}: {e}")
            return
        
        hfe_pos = (theta_rad / (2 * math.pi)) * 8
        kfe_pos = (phi_rad / (2 * math.pi)) * 8

        hfe_nid = f"{leg}_hfe"
        kfe_nid = f"{leg}_kfe"
        if profile == 'instant':
            self.set_position(hfe_nid, hfe_pos)
            self.set_position(kfe_nid, kfe_pos)
        elif profile == 'scurve':
            self.interpolate(hfe_nid, hfe_pos, profile='scurve', duration=duration, update_rate=update_rate)
            self.interpolate(kfe_nid, kfe_pos, profile='scurve', duration=duration, update_rate=update_rate)
        elif profile == 'linear':
            self.interpolate(hfe_nid, hfe_pos, profile='linear', duration=duration, update_rate=update_rate)
            self.interpolate(kfe_nid, kfe_pos, profile='linear', duration=duration, update_rate=update_rate)
        else:
            logger.error(f"Unknown profile {profile} for inverse_leg on {leg}.")

    # =================================================================
    # Voltage helpers
    # =================================================================

    @staticmethod
    def _lipo_voltage_to_percent(v: float) -> float:
        if v >= 4.20:
            return 100
        if v <= 3.30:
            return 0
        if v >= 4.00:
            return 85 + (v - 4.00) * (100 - 85) / (4.20 - 4.00)
        elif v >= 3.90:
            return 75 + (v - 3.90) * (85 - 75) / (4.00 - 3.90)
        elif v >= 3.80:
            return 50 + (v - 3.80) * (75 - 50) / (3.90 - 3.80)
        elif v >= 3.70:
            return 25 + (v - 3.70) * (50 - 25) / (3.80 - 3.70)
        elif v >= 3.60:
            return 10 + (v - 3.60) * (25 - 10) / (3.70 - 3.60)
        elif v >= 3.50:
            return 5 + (v - 3.50) * (10 - 5) / (3.60 - 3.50)
        else:
            return (v - 3.30) * (5 - 0) / (3.50 - 3.30)

    def get_voltage_percent(self) -> float:
        with self._lock:
            voltages = [self._voltage[nid] for nid in self.names]
        voltages_without_extremes = (
            sorted(voltages)[1:-1] if len(voltages) > 2 else voltages
        )
        avg_voltage = sum(voltages_without_extremes) / len(voltages_without_extremes)
        return self._lipo_voltage_to_percent(avg_voltage / 12)

    # =================================================================
    # Monitoring / status
    # =================================================================

    def summary(self) -> Dict[str, Any]:
        summary = {}
        now = time.time()
        for nid in self.names:
            with self._lock:
                if self.moving_average[nid]:
                    avg_pos = (
                        sum(p for p, v in self.moving_average[nid])
                        / len(self.moving_average[nid])
                        - self.offsets.get(nid, 0.0)
                    )
                    avg_vel = sum(v for p, v in self.moving_average[nid]) / len(
                        self.moving_average[nid]
                    )
                    if self.reverse_directions.get(nid, False):
                        avg_pos = -avg_pos
                        avg_vel = -avg_vel
                else:
                    avg_pos, avg_vel = None, None
                voltage = self._voltage[nid]
                since = now - self.last_response[nid]

            summary[nid] = {
                "average_position": avg_pos,
                "average_velocity": avg_vel,
                "since_last_response": since,
                "is_alive": since < self.dead_threshold,
                "voltage": voltage,
                "voltage_percent": self._lipo_voltage_to_percent(voltage / 12),
            }
        return summary

    def dead(self) -> list:
        now = time.time()
        dead_motors = []
        for nid in self.names:
            with self._lock:
                since = now - self.last_response[nid]
            if since >= self.dead_threshold:
                dead_motors.append(nid)
        return dead_motors

    def __str__(self):
        def fmt(v):
            try:
                f = float(v)
                s = f"{f:.2f}"
                return s[:4]
            except (ValueError, TypeError):
                return str(v)

        with self._lock:
            voltages = [self._voltage[nid] for nid in self.names]

        voltages_without_extremes = (
            sorted(voltages)[1:-1] if len(voltages) > 2 else voltages
        )
        avg_voltage = sum(voltages_without_extremes) / len(voltages_without_extremes)
        percent = self._lipo_voltage_to_percent(avg_voltage / 12)

        now = time.time()
        alive_count = 0
        for nid in self.names:
            with self._lock:
                if (now - self.last_response[nid]) < self.dead_threshold:
                    alive_count += 1

        warnings = []
        if 10.0 < percent < 20.0:
            warnings.append(
                f"Low average battery voltage: {avg_voltage:.2f} V ({percent:.1f}%)"
            )
        elif percent <= 10.0:
            warnings.append(
                f"CRITICAL battery voltage: {avg_voltage:.2f} V ({percent:.1f}%)"
            )

        headers = (
            f"Project Cerberus (CAN)\n"
            f"{alive_count} Out of {self.motor_count} Motors Alive | "
            f"Battery: {avg_voltage:.2f} V ({percent:.1f}%)"
        )
        warns = "".join([f"WARNING: {w}\n" for w in warnings])
        diagram = """                  ______
                 |      |
{}--{}--{}-|      |-{}--{}--{}
                 |      |
                 |      |
                 |      |
                 |      |
{}--{}--{}-|      |-{}--{}--{}
                 |      |
                  ------""".format(
            fmt(self.get_position("fl_haa") or "Dead"),
            fmt(self.get_position("fl_hfe") or "Dead"),
            fmt(self.get_position("fl_kfe") or "Dead"),
            fmt(self.get_position("fr_haa") or "Dead"),
            fmt(self.get_position("fr_hfe") or "Dead"),
            fmt(self.get_position("fr_kfe") or "Dead"),
            fmt(self.get_position("rl_haa") or "Dead"),
            fmt(self.get_position("rl_hfe") or "Dead"),
            fmt(self.get_position("rl_kfe") or "Dead"),
            fmt(self.get_position("rr_haa") or "Dead"),
            fmt(self.get_position("rr_hfe") or "Dead"),
            fmt(self.get_position("rr_kfe") or "Dead"),
        )

        return f"{headers}\n{warns}\n{diagram}\n\n"

    def __repr__(self):
        lines = []
        smr = self.summary()
        for nid in smr:
            bridge, ch = self.motor_map[nid]
            lines.append(f"{nid} (bridge {bridge}, channel {ch})")
            lines.append(f"\tPosition: {smr[nid]['average_position']}")
            lines.append(f"\tVelocity: {smr[nid]['average_velocity']}")
            lines.append(f"\tAlive: {smr[nid]['is_alive']}")
            lines.append(f"\tSince Last Response: {smr[nid]['since_last_response']}")
            lines.append(
                f"\tVoltage: {smr[nid]['voltage']:.2f} V "
                f"({smr[nid]['voltage_percent']:.1f}%)"
            )
            lines.append("")
        return "\n".join(lines)

    # =================================================================
    # Debug (from original Orthrus)
    # =================================================================

    def print_debug(self):
        print(
            f"{'Bridge':>7} {'A ok':>6} {'A crc':>6} {'B ok':>6} "
            f"{'B crc':>6} {'TXerr':>6} {'RXerr':>6} {'Full':>6}"
        )
        print("-" * 55)
        with self._lock:
            for bridge in sorted(self._debug.keys()):
                d = self._debug[bridge]
                print(
                    f"{bridge:>7} {d['a_ok']:>6} {d['a_crc']:>6} "
                    f"{d['b_ok']:>6} {d['b_crc']:>6} "
                    f"{d['can_tx_err']:>6} {d['can_rx_err']:>6} {d['can_full']:>6}"
                )

def sleep(seconds):
    time.sleep(seconds)
