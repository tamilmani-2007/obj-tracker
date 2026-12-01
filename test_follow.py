"""Headless closed-loop tests: select -> Enter -> drone follows (simulator)."""
import numpy as np

from controller import FollowController
from main import App
from sim import HEIGHT, PX_PER_M, WIDTH, SimDrone

DT = 1 / 30
SIZES = {"red car": (60, 38), "blue box": (44, 44), "person": (44, 30)}


def follow(name, seconds=40):
    drone = SimDrone()
    app = App(drone, FollowController())
    x, y = drone.to_pixel(drone.objects()[name])
    w, h = SIZES[name]
    app.pending_box = (x - w // 2, y - h // 2, w, h)
    app.process(drone.read(), DT)
    assert app.tracker.box is not None, f"could not select {name}"
    app.handle_key(13)

    errors, lost = [], 0
    for i in range(int(seconds / DT)):
        drone.step(DT)
        box = app.process(drone.read(), DT)
        lost += box is None
        if i * DT > 6:  # after the initial approach
            errors.append(np.linalg.norm(drone.objects()[name] - drone.pos) * PX_PER_M)
    print(f"{name:9s} mean error {np.mean(errors):5.1f}px  max {np.max(errors):5.1f}px  "
          f"frames without target {lost}")
    return max(errors), lost


def test_follows_every_object():
    for name in SIZES:
        worst, _ = follow(name)
        # The object must stay well inside the view, near the centre.
        assert worst < min(WIDTH, HEIGHT) / 4, f"{name} drifted {worst:.0f}px"


def test_no_movement_before_enter_and_hover_when_target_vanishes():
    drone = SimDrone()
    app = App(drone, FollowController())
    x, y = drone.to_pixel(drone.objects()["blue box"])
    app.pending_box = (x - 22, y - 22, 44, 44)
    app.process(drone.read(), DT)
    for _ in range(10):
        app.process(drone.read(), DT)
    assert app.command == (0.0, 0.0)
    app.handle_key(13)
    for _ in range(10):
        app.process(drone.read(), DT)
    assert np.hypot(*app.command) > 0
    blank = drone.ground[:HEIGHT, :WIDTH].copy()
    app.process(blank, DT)
    for _ in range(15):
        app.process(blank, DT)
        assert app.command == (0.0, 0.0)
    assert app.tracker.lost
    for _ in range(3):
        app.process(drone.read(), DT)
    assert not app.tracker.lost, "did not reacquire"
    app.handle_key(ord("c"))
    assert app.command == (0.0, 0.0) and not app.following


if __name__ == "__main__":
    test_follows_every_object()
    test_no_movement_before_enter_and_hover_when_target_vanishes()
    print("ALL TESTS PASSED")
