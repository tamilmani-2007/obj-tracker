"""Single-object visual tracker for arbitrary objects.

CSRT does the frame-to-frame tracking. CSRT tends to keep reporting success
after the object is gone, so every result is also checked against saved
appearance templates. When the check keeps failing, the target is declared lost
and searched for in the whole frame.
"""
import cv2
import numpy as np

PATCH = (48, 48)


class ObjectTracker:
    LOST_SCORE = 0.35       # appearance similarity below this is a bad frame
    LOST_FRAMES = 5         # this many bad frames in a row means "lost"
    UPDATE_SCORE = 0.65     # only learn a new appearance from confident frames
    REACQUIRE_SCORE = 0.70  # stricter, to avoid locking on to the wrong thing
    MIN_SIZE = 12           # smallest selectable box side, pixels
    MIN_TEXTURE = 5.0       # grey-level std dev; flat patches cannot be matched

    def __init__(self):
        self.reset()

    def reset(self):
        self._csrt = None
        self._original = None   # full-resolution grey crop of the selection
        self._recent = None     # last confident appearance
        self._bad = 0
        self.box = None
        self.lost = False
        self.score = 0.0

    @property
    def active(self):
        return self._original is not None

    def start(self, frame, box):
        """Begin tracking box=(x, y, w, h). Returns False if it is unusable."""
        box = self._clip(box, frame.shape)
        if box is None:
            return False
        crop = self._crop(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), box)
        if crop.std() < self.MIN_TEXTURE:
            return False
        self.reset()
        self._original = crop.copy()
        self._recent = crop.copy()
        self._init_csrt(frame, box)
        self.box, self.score = box, 1.0
        return True

    def update(self, frame):
        """Return the target box, or None while the target is lost."""
        if not self.active:
            return None
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.lost:
            return self._reacquire(frame, grey)

        ok, raw = self._csrt.update(frame)
        box = self._clip(raw, frame.shape) if ok else None
        self.score = 0.0
        if box is not None:
            crop = self._crop(grey, box)
            self.score = max(self._similarity(crop, self._original),
                             self._similarity(crop, self._recent))

        if self.score < self.LOST_SCORE:
            self._bad += 1
            if self._bad >= self.LOST_FRAMES:
                self.lost, self.box = True, None
            # Never steer on a doubtful result.
            return None

        self._bad = 0
        self.box = box
        # The original check stops the recent template drifting onto background.
        if (self.score > self.UPDATE_SCORE
                and self._similarity(crop, self._original) > self.LOST_SCORE):
            self._recent = crop.copy()
        return box

    def _reacquire(self, frame, grey):
        best_score, best_box = 0.0, None
        for template in (self._original, self._recent):
            for scale in (0.85, 1.0, 1.18):
                t = cv2.resize(template, None, fx=scale, fy=scale)
                th, tw = t.shape
                if th >= grey.shape[0] or tw >= grey.shape[1]:
                    continue
                result = cv2.matchTemplate(grey, t, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(result)
                if score > best_score:
                    best_score, best_box = score, (x, y, tw, th)
        self.score = float(best_score)
        if best_box is None or best_score < self.REACQUIRE_SCORE:
            return None
        self._init_csrt(frame, best_box)
        self.lost, self._bad, self.box = False, 0, best_box
        return best_box

    def _init_csrt(self, frame, box):
        self._csrt = cv2.TrackerCSRT_create()
        self._csrt.init(frame, box)

    def _clip(self, box, shape):
        x, y, w, h = (int(round(v)) for v in box)
        x2, y2 = min(x + w, shape[1]), min(y + h, shape[0])
        x, y = max(x, 0), max(y, 0)
        if x2 - x < self.MIN_SIZE or y2 - y < self.MIN_SIZE:
            return None
        return x, y, x2 - x, y2 - y

    @staticmethod
    def _crop(grey, box):
        x, y, w, h = box
        return grey[y:y + h, x:x + w]

    @staticmethod
    def _similarity(a, b):
        a, b = cv2.resize(a, PATCH), cv2.resize(b, PATCH)
        value = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
        return value if np.isfinite(value) else 0.0
