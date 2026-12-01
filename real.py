"""Real hardware: a camera stream plus a MAVLink flight controller (ArduPilot).

Velocity commands are sent in the body frame. ArduPilot only obeys them in
GUIDED mode, so switching to any other mode on the RC transmitter gives the
pilot control back. This script never arms, takes off, lands or changes mode.
"""
import threading
import time

import cv2

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Camera:
    """Reads in a background thread so that only the newest frame is used."""

    def __init__(self, source, rotation=0, stale_after=0.5):
        self._cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {source}")
        self._rotation = ROTATIONS.get(rotation)
        self._stale_after = stale_after
        self._frame, self._stamp = None, 0.0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            if self._rotation is not None:
                frame = cv2.rotate(frame, self._rotation)
            with self._lock:
                self._frame, self._stamp = frame, time.monotonic()

    def read(self):
        """Newest frame, or None if the video has frozen or not started."""
        with self._lock:
            if self._frame is None or time.monotonic() - self._stamp > self._stale_after:
                return None
            return self._frame.copy()

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        if not self._thread.is_alive():
            self._cap.release()


class MavlinkDrone:
    def __init__(self, connection, camera, baud=57600, enable_control=False):
        from pymavlink import mavutil
        self._mavutil = mavutil
        self.camera = camera
        self.enable_control = enable_control
        self.mode = "UNKNOWN"
        self._heartbeat_at = 0.0
        self._link = mavutil.mavlink_connection(connection, baud=baud)
        print(f"Waiting for autopilot heartbeat on {connection} ...")
        deadline = time.monotonic() + 30
        while not self._heartbeat_at:
            if time.monotonic() > deadline:
                raise RuntimeError("No heartbeat from the flight controller")
            self._poll()
            time.sleep(0.05)
        print(f"Connected. Mode: {self.mode}")

    def _poll(self):
        while True:
            msg = self._link.recv_match(blocking=False)
            if msg is None:
                return
            # Ignore heartbeats from ground stations, gimbals and so on.
            if (msg.get_type() == "HEARTBEAT"
                    and msg.get_srcComponent() == self._mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1):
                self._link.target_system = msg.get_srcSystem()
                self._link.target_component = msg.get_srcComponent()
                self.mode = self._mavutil.mode_string_v10(msg)
                self._heartbeat_at = time.monotonic()

    @property
    def can_control(self):
        return (self.enable_control and self.mode == "GUIDED"
                and time.monotonic() - self._heartbeat_at < 2.0)

    @property
    def status(self):
        if not self.enable_control:
            return f"DRY RUN (mode {self.mode})"
        return f"mode {self.mode}" + ("" if self.can_control else " - NOT SENDING")

    def read(self):
        return self.camera.read()

    def step(self, dt):
        self._poll()

    def send_velocity(self, vx, vy):
        if not self.can_control:
            return
        m = self._mavutil.mavlink
        self._link.mav.set_position_target_local_ned_send(
            0, self._link.target_system, self._link.target_component,
            m.MAV_FRAME_BODY_OFFSET_NED,
            0b0000_0101_1100_0111,  # use velocity and yaw rate only
            0, 0, 0,
            vx, vy, 0,              # vz = 0 holds altitude
            0, 0, 0,
            0, 0)                   # yaw rate 0 holds heading

    def stop(self):
        self.send_velocity(0.0, 0.0)

    def close(self):
        self.stop()
        self.camera.close()
        self._link.close()
