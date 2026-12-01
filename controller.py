"""Turns the target's pixel position into horizontal velocity commands.

Downward camera, top of the image = front of the drone:
    target above the image centre    -> fly forward (+vx)
    target right of the image centre -> fly right   (+vy)
Altitude and heading are not changed.
"""
import math


class FollowController:
    def __init__(self, kp=3.0, ki=0.6, kd=0.4, max_speed=2.0,
                 max_accel=3.0, deadzone=0.03):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.max_speed = max_speed    # m/s, limit on total horizontal speed
        self.max_accel = max_accel    # m/s^2, avoids jerky tilting
        self.deadzone = deadzone      # fraction of half the image width
        self.reset()

    def reset(self):
        self._integral = [0.0, 0.0]
        self._prev_error = None
        self._rate = [0.0, 0.0]
        self._output = (0.0, 0.0)

    def update(self, box, frame_shape, dt):
        """Return (vx forward, vy right) in m/s."""
        dt = min(max(dt, 1e-3), 0.2)
        height, width = frame_shape[:2]
        x, y, w, h = box
        half = width / 2.0  # same scale on both axes keeps direction correct
        error = [(height / 2.0 - (y + h / 2.0)) / half,
                 ((x + w / 2.0) - width / 2.0) / half]

        previous = self._prev_error or error
        self._prev_error = error
        command = []
        for i in range(2):
            # Low-pass the derivative: tracker boxes jitter by a few pixels.
            self._rate[i] += 0.3 * ((error[i] - previous[i]) / dt - self._rate[i])
            p = error[i] if abs(error[i]) > self.deadzone else 0.0
            command.append(self.kp * p + self.ki * self._integral[i]
                           + self.kd * self._rate[i])

        # The integral is what lets the drone keep pace with a moving target.
        # Stop accumulating when saturated to prevent overshoot.
        if math.hypot(*command) < self.max_speed:
            limit = self.max_speed / self.ki if self.ki else 0.0
            for i in range(2):
                self._integral[i] = max(-limit, min(limit, self._integral[i] + error[i] * dt))

        speed = math.hypot(*command)
        if speed > self.max_speed:
            command = [c * self.max_speed / speed for c in command]

        step = [command[i] - self._output[i] for i in range(2)]
        size = math.hypot(*step)
        if size > self.max_accel * dt:
            step = [s * self.max_accel * dt / size for s in step]
        self._output = (self._output[0] + step[0], self._output[1] + step[1])
        return self._output
