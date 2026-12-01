"""2D top-down simulator: a drone with a downward camera over moving objects."""
import math

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
PX_PER_M = 40.0
WORLD = 2400  # pixels (60 m square)


class SimDrone:
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        # Ground texture: soft patches plus fine grain, in earthy colours.
        coarse = rng.integers(-18, 19, (WORLD // 40, WORLD // 40)).astype(np.float32)
        coarse = cv2.resize(coarse, (WORLD, WORLD), interpolation=cv2.INTER_CUBIC)
        fine = rng.integers(-8, 9, (WORLD, WORLD)).astype(np.float32)
        base = np.array([70, 110, 95], np.float32)
        self.ground = np.clip(base + (coarse + fine)[..., None], 0, 255).astype(np.uint8)
        for _ in range(500):
            centre = tuple(int(v) for v in rng.integers(0, WORLD, 2))
            shade = int(rng.integers(50, 130))
            cv2.circle(self.ground, centre, int(rng.integers(3, 12)),
                       (shade // 2, shade, shade // 2), -1)
        self.pos = np.array([WORLD / 2, WORLD / 2]) / PX_PER_M  # metres (east, south)
        self.vel = np.zeros(2)
        self.command = np.zeros(2)
        self.time = 0.0

    def objects(self, t=None):
        """Name -> position in metres. Each object moves on its own loop."""
        t = self.time if t is None else t
        c = WORLD / 2 / PX_PER_M
        return {
            "red car": np.array([c - 3 + 6 * math.sin(0.12 * t), c - 1 - 3 * (1 - math.cos(0.12 * t))]),
            "blue box": np.array([c + 4, c + 1.5]),
            "person": np.array([c + 1 + 3 * math.sin(0.2 * t), c + 3 + math.sin(0.4 * t)]),
        }

    def send_velocity(self, vx, vy):
        # vx forward (up in the image), vy right. Heading is fixed.
        self.command = np.array([vy, -vx], dtype=float)

    def stop(self):
        self.send_velocity(0.0, 0.0)

    def step(self, dt):
        self.time += dt
        # First-order lag, similar to a real drone's velocity response.
        self.vel += (self.command - self.vel) * min(dt / 0.3, 1.0)
        self.pos += self.vel * dt

    def to_pixel(self, point):
        p = (point - self.pos) * PX_PER_M + (WIDTH / 2, HEIGHT / 2)
        return int(round(p[0])), int(round(p[1]))

    def read(self):
        centre = (float(self.pos[0] * PX_PER_M), float(self.pos[1] * PX_PER_M))
        frame = cv2.getRectSubPix(self.ground, (WIDTH, HEIGHT), centre)
        for name, position in self.objects().items():
            x, y = self.to_pixel(position)
            if name == "red car":
                cv2.rectangle(frame, (x - 26, y - 15), (x + 26, y + 15), (30, 30, 200), -1)
                cv2.rectangle(frame, (x + 4, y - 11), (x + 15, y + 11), (60, 40, 20), -1)
                cv2.rectangle(frame, (x - 20, y - 3), (x - 4, y + 3), (235, 235, 235), -1)
            elif name == "blue box":
                cv2.rectangle(frame, (x - 18, y - 18), (x + 18, y + 18), (190, 90, 20), -1)
                cv2.line(frame, (x - 18, y - 18), (x + 18, y + 18), (240, 220, 200), 4)
                cv2.circle(frame, (x + 8, y - 8), 5, (0, 220, 255), -1)
            else:
                cv2.ellipse(frame, (x, y), (18, 10), 0, 0, 360, (150, 40, 150), -1)
                cv2.circle(frame, (x, y), 7, (30, 60, 90), -1)
        return frame

    def close(self):
        pass
