"""Select an object, press Enter, and the drone follows it."""
import argparse
import time

import cv2
import numpy as np

from controller import FollowController
from tracker import ObjectTracker

WINDOW = "Drone Object Tracker"
ENTER_KEYS = (10, 13)
ESC = 27


class App:
    def __init__(self, drone, controller):
        self.drone, self.controller = drone, controller
        self.tracker = ObjectTracker()
        self.following = False
        self.command = (0.0, 0.0)
        self.drag_start = self.drag_end = None
        self.pending_box = None
        self.message = ""

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            # A new selection always stops the drone first.
            self.cancel()
            self.drag_start = self.drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            (x0, y0), self.drag_start = self.drag_start, None
            self.pending_box = (min(x0, x), min(y0, y), abs(x - x0), abs(y - y0))

    def stop_following(self):
        self.following = False
        self.command = (0.0, 0.0)
        self.controller.reset()
        self.drone.stop()

    def cancel(self):
        self.stop_following()
        self.tracker.reset()
        self.message = ""

    def handle_key(self, key):
        """Return False to quit."""
        if key in (ord("q"), ord("Q")):
            return False
        if key in ENTER_KEYS:
            if getattr(self.drone, "enable_control", False) and not self.drone.can_control:
                self.message = "Switch to GUIDED first, then press ENTER"
            elif self.tracker.box is not None:
                self.controller.reset()
                self.following = True
                self.message = ""
            else:
                self.message = "Select a visible object first"
        elif key == ord(" "):
            self.stop_following()   # hover, but keep tracking
        elif key in (ESC, ord("c"), ord("C")):
            self.cancel()
        return True

    def process(self, frame, dt):
        """Track on this frame and send one velocity command."""
        if self.pending_box is not None:
            if not self.tracker.start(frame, self.pending_box):
                self.message = "Box too small or too plain, select again"
            self.pending_box = None
            box = self.tracker.box
        else:
            box = self.tracker.update(frame)

        # If the pilot takes over (or the link drops), require ENTER again.
        if getattr(self.drone, "enable_control", False) and not self.drone.can_control:
            if self.following:
                self.following = False
                self.message = ""

        if self.following and box is not None:
            self.command = self.controller.update(box, frame.shape, dt)
        else:
            # Hover. Following resumes by itself if the target is found again.
            self.command = (0.0, 0.0)
            self.controller.reset()
        self.drone.send_velocity(*self.command)
        return box

    def draw(self, frame, box):
        h, w = frame.shape[:2]
        centre = (w // 2, h // 2)
        cv2.drawMarker(frame, centre, (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        if self.tracker.lost:
            state, colour = "TARGET LOST - hovering, searching", (0, 0, 255)
        elif box is not None:
            state, colour = (("FOLLOWING", (0, 255, 0)) if self.following
                             else ("LOCKED - press ENTER to follow", (0, 255, 255)))
            x, y, bw, bh = box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
            cv2.line(frame, centre, (x + bw // 2, y + bh // 2), colour, 1)
        elif self.tracker.active:
            state, colour = "UNCERTAIN - hovering", (0, 165, 255)
        else:
            state, colour = "Drag a box around an object", (255, 255, 255)

        if self.drag_start:
            cv2.rectangle(frame, self.drag_start, self.drag_end, (255, 255, 0), 1)

        lines = [(self.message or state, colour),
                 (f"forward {self.command[0]:+.2f}  right {self.command[1]:+.2f} m/s", (255, 255, 255)),
                 (getattr(self.drone, "status", "SIMULATOR"), (255, 255, 255))]
        for i, (text, c) in enumerate(lines):
            origin = (10, 24 + 24 * i)
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1, cv2.LINE_AA)
        cv2.putText(frame, "ENTER follow | SPACE hover | C cancel | Q quit", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        last = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                dt, last = min(now - last, 0.2), now
                self.drone.step(dt)
                frame = self.drone.read()
                if frame is None:
                    self.command = (0.0, 0.0)
                    self.controller.reset()
                    self.drone.stop()
                    shown = np.zeros((480, 640, 3), np.uint8)
                    cv2.putText(shown, "NO VIDEO - hovering", (150, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                else:
                    box = self.process(frame, dt)
                    shown = self.draw(frame.copy(), box)
                cv2.imshow(WINDOW, shown)
                key = cv2.waitKey(15) & 0xFF
                if not self.handle_key(key):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.drone.stop()
            self.drone.close()
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["sim", "mavlink"], default="sim")
    p.add_argument("--camera", default="0", help="camera index, video file or stream URL")
    p.add_argument("--camera-rotation", type=int, choices=[0, 90, 180, 270], default=0,
                   help="rotate video so the drone's nose is at the top of the image")
    p.add_argument("--connect", default="udp:127.0.0.1:14550", help="e.g. COM5 or udp:0.0.0.0:14550")
    p.add_argument("--baud", type=int, default=57600)
    p.add_argument("--enable-control", action="store_true",
                   help="actually send commands to the drone (default is dry run)")
    p.add_argument("--max-speed", type=float, help="m/s (default: 2.0 sim, 0.5 real)")
    args = p.parse_args()

    if args.mode == "sim":
        from sim import SimDrone
        drone = SimDrone()
        controller = FollowController(max_speed=args.max_speed or 2.0)
    else:
        from real import Camera, MavlinkDrone
        camera = Camera(args.camera, args.camera_rotation)
        drone = MavlinkDrone(args.connect, camera, args.baud, args.enable_control)
        # Deliberately gentle starting gains for first flights.
        controller = FollowController(kp=1.0, ki=0.1, kd=0.2, max_accel=1.0,
                                      max_speed=args.max_speed or 0.5)
    App(drone, controller).run()


if __name__ == "__main__":
    main()
