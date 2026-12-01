# Drone Object Tracker (2D, downward camera)

Drag a box around any object, press **Enter**, and the drone follows it.

## Run the simulator

    cd "$env:USERPROFILE\drone-object-tracker"
    .\.venv\Scripts\python main.py

| Input | Action |
|---|---|
| Drag mouse | Select object (tracking starts, drone does not move) |
| Enter | Start following |
| Space | Hover, keep tracking |
| C / Esc | Cancel selection |
| Q | Quit |

Tests: `.\.venv\Scripts\python test_follow.py`

## How it works

    camera frame -> tracker.py -> pixel offset from centre -> controller.py (PID) -> velocity -> drone

- `tracker.py`: CSRT tracker, appearance check, lost detection and re-search.
- `controller.py`: image up = fly forward, image right = fly right. Altitude and heading are unchanged.
- `sim.py`: simulated drone. `real.py`: camera and MAVLink drone.

## Real drone (ArduPilot) - not yet tested on hardware

Dry run first: shows the commands but sends nothing.

    .\.venv\Scripts\python main.py --mode mavlink --connect COM5 --camera 0

Move an object under the camera. If it moves toward the drone's nose, `forward`
must be positive. If it moves to the drone's right, `right` must be positive.
If not, fix it with `--camera-rotation 90|180|270`. A mirrored image is not
corrected, so turn mirroring off in the camera.

Then add `--enable-control`. Commands are sent only in GUIDED mode.

Safety:
1. Test in ArduPilot SITL first, then with propellers removed.
2. Keep an RC transmitter ready, with a mode switch to LOITER. That takes control back.
   Press Enter again to resume following after returning to GUIDED.
3. Fly in an open area away from people, with a geofence and failsafes configured.
   Follow local drone rules.
4. The drone needs a good position estimate (GPS, or optical flow indoors).
5. There is no obstacle avoidance.
6. If this program stops sending, ArduPilot stops after its guided timeout
   (about 3 s by default); check `GUID_TIMEOUT` on your firmware.

PX4 is not supported yet: it uses OFFBOARD mode instead of GUIDED.

## Limitations

- Similar-looking objects can be confused, especially after the target is lost.
  Following resumes automatically on re-detection, so watch the box.
- Plain, textureless selections are rejected. Include a little of the surroundings.
- Large changes in the target's rotation, size or lighting can lose it.
- Speed gains do not adjust for altitude; tune them at the height you fly.
