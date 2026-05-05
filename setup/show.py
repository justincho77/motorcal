"""
ODrive Encoder Real-Time Plotter
Live plot of encoder values at max polling rate (~200-500Hz).
Shows pos_estimate, shadow_count, pos_abs, and vel_estimate.

Usage:
    python encoder_realtime.py
    python encoder_realtime.py --axis 1
    python encoder_realtime.py --window 10

Requires: odrive, matplotlib, numpy
"""

import odrive
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import argparse
import sys

# === Configuration ===
DEFAULT_AXIS = 0
DEFAULT_WINDOW = 5  # seconds of data to show

def connect():
    print("Connecting to ODrive...")
    odrv = odrive.find_any()
    print(f"Connected: {odrv.serial_number}")
    return odrv

class EncoderPlotter:
    def __init__(self, odrv, axis_num=0, window_sec=5):
        self.odrv = odrv
        self.axis = getattr(odrv, f"axis{axis_num}")
        self.enc = self.axis.encoder
        self.axis_num = axis_num
        self.window_sec = window_sec

        # Data buffers
        self.max_points = 2000
        self.t = deque(maxlen=self.max_points)
        self.pos_est = deque(maxlen=self.max_points)
        self.shadow = deque(maxlen=self.max_points)
        self.pos_abs = deque(maxlen=self.max_points)
        self.vel_est = deque(maxlen=self.max_points)

        self.t_start = time.time()
        self.sample_count = 0
        self.last_rate_time = time.time()
        self.last_rate_count = 0
        self.current_rate = 0

        # Set up plot
        self.fig, self.axes = plt.subplots(4, 1, figsize=(14, 9))
        self.fig.suptitle(f'ODrive Encoder Monitor — axis{axis_num}', fontsize=13)

        # pos_estimate
        self.line_pos, = self.axes[0].plot([], [], 'g-', linewidth=1)
        self.axes[0].set_ylabel('pos_estimate\n(turns)')
        self.axes[0].grid(True, alpha=0.3)

        # shadow_count (converted to turns)
        self.line_shadow, = self.axes[1].plot([], [], 'r-', linewidth=1)
        self.axes[1].set_ylabel('shadow_count\n(turns)')
        self.axes[1].grid(True, alpha=0.3)

        # pos_abs (raw 14-bit)
        self.line_abs, = self.axes[2].plot([], [], 'b-', linewidth=1)
        self.axes[2].set_ylabel('pos_abs\n(raw)')
        self.axes[2].grid(True, alpha=0.3)

        # vel_estimate
        self.line_vel, = self.axes[3].plot([], [], 'm-', linewidth=1)
        self.axes[3].set_ylabel('vel_estimate\n(turns/s)')
        self.axes[3].set_xlabel('Time (s)')
        self.axes[3].grid(True, alpha=0.3)

        # Rate display
        self.rate_text = self.fig.text(0.99, 0.99, '', ha='right', va='top',
                                       fontsize=10, fontfamily='monospace',
                                       transform=self.fig.transFigure)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

    def update(self, frame):
        try:
            pos_abs = self.enc.pos_abs
            shadow = self.enc.shadow_count
            pos_est = self.enc.pos_estimate
            vel_est = self.enc.vel_estimate
        except Exception:
            return self.line_pos, self.line_shadow, self.line_abs, self.line_vel, self.rate_text

        now = time.time() - self.t_start
        self.t.append(now)
        self.pos_est.append(pos_est)
        self.shadow.append(shadow / 16384.0)  # convert to turns
        self.pos_abs.append(pos_abs)
        self.vel_est.append(vel_est)
        self.sample_count += 1

        # Calculate polling rate
        rate_elapsed = time.time() - self.last_rate_time
        if rate_elapsed >= 1.0:
            self.current_rate = (self.sample_count - self.last_rate_count) / rate_elapsed
            self.last_rate_count = self.sample_count
            self.last_rate_time = time.time()

        # Convert to arrays for plotting
        t_arr = np.array(self.t)
        t_min = max(0, now - self.window_sec)
        t_max = now + 0.1

        # Update line data
        self.line_pos.set_data(t_arr, np.array(self.pos_est))
        self.line_shadow.set_data(t_arr, np.array(self.shadow))
        self.line_abs.set_data(t_arr, np.array(self.pos_abs))
        self.line_vel.set_data(t_arr, np.array(self.vel_est))

        # Update axes limits
        for ax in self.axes:
            ax.set_xlim(t_min, t_max)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        # Keep pos_abs y-axis showing full range context
        if len(self.pos_abs) > 0:
            abs_min = min(self.pos_abs)
            abs_max = max(self.pos_abs)
            margin = max((abs_max - abs_min) * 0.1, 100)
            self.axes[2].set_ylim(abs_min - margin, abs_max + margin)

        # Update rate text
        self.rate_text.set_text(
            f'{self.current_rate:.0f} Hz | pos={pos_est:.3f}t | shadow={shadow} | abs={pos_abs}'
        )

        return self.line_pos, self.line_shadow, self.line_abs, self.line_vel, self.rate_text

    def run(self):
        print(f"Starting real-time plot (window={self.window_sec}s)...")
        print("Close the plot window or Ctrl+C to stop.")
        ani = animation.FuncAnimation(
            self.fig, self.update, interval=1, blit=False, cache_frame_data=False
        )
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ODrive Encoder Real-Time Plotter')
    parser.add_argument('--axis', type=int, default=DEFAULT_AXIS, help='Axis number (0 or 1)')
    parser.add_argument('--window', type=float, default=DEFAULT_WINDOW, help='Time window in seconds')
    args = parser.parse_args()

    odrv = connect()
    plotter = EncoderPlotter(odrv, axis_num=args.axis, window_sec=args.window)
    plotter.run()