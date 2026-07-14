"""
Shared hand-tracking core for the sign-typing system.

Provides, in one place, everything the record / train / type tools reuse:
  * make_landmarker()      - build a MediaPipe HandLandmarker (Tasks API)
  * read_hands()           - run detection on a BGR frame -> normalized hand list
  * fingers_up / count_fingers / classify_digit  - rule-based NUMBER mode
  * hands_to_features()    - turn landmarks into a fixed-length vector (LETTER mode)
  * draw_hand()            - draw the 21-point skeleton
  * StableLabel            - frame debounce

The feature vector is the important new piece: it normalizes landmarks so the
same sign looks identical regardless of where the hand is on screen or how far
it is from the camera. That invariance is what lets a small model learn a
custom alphabet from just a handful of samples.
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

# Landmark indices (MediaPipe hand model, 21 points).
WRIST = 0
MIDDLE_MCP = 9  # base knuckle of the middle finger -> used as a size reference
THUMB_TIP, THUMB_IP = 4, 3
FINGER_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Feature-vector layout: 2 hands x 21 points x (x, y) + 2 presence flags.
COORDS_PER_HAND = 21 * 2          # 42
FEATURE_LEN = COORDS_PER_HAND * 2 + 2   # 86


class Hand:
    """One detected hand: its 21 landmarks and left/right label (as seen)."""

    def __init__(self, landmarks, label):
        self.landmarks = landmarks  # list of 21 objects with .x, .y (, .z)
        self.label = label          # "Left" / "Right" from the viewer's side


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def make_landmarker(num_hands=2):
    # IMAGE mode: run full detection on every frame. VIDEO mode tracks the
    # hands it already found and only re-runs palm detection occasionally, so
    # a second hand added later often never gets picked up. For a two-handed
    # sign app we want both hands found reliably on every frame.
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def read_hands(landmarker, frame_bgr, timestamp_ms=0, mirror=True):
    """Detect hands in a BGR frame. Returns (frame, [Hand, ...]).

    If mirror is True the frame is flipped to a selfie view and the left/right
    labels are flipped to match what the user sees. timestamp_ms is unused in
    IMAGE mode and kept only for call-site compatibility.
    """
    if mirror:
        frame_bgr = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    hands = []
    for i, landmarks in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name
        if mirror:
            label = "Left" if label == "Right" else "Right"
        hands.append(Hand(landmarks, label))
    return frame_bgr, hands


# ---------------------------------------------------------------------------
# Rule-based NUMBER mode (unchanged behavior, now shared)
# ---------------------------------------------------------------------------

def fingers_up(hand):
    """Return {finger: bool} for which fingers look extended, for one Hand."""
    lm = hand.landmarks
    up = {}
    for name in ("index", "middle", "ring", "pinky"):
        up[name] = lm[FINGER_TIPS[name]].y < lm[FINGER_PIPS[name]].y - 0.02
    if hand.label == "Right":
        up["thumb"] = lm[THUMB_TIP].x < lm[THUMB_IP].x - 0.02
    else:
        up["thumb"] = lm[THUMB_TIP].x > lm[THUMB_IP].x + 0.02
    return up


def count_fingers(up):
    return sum(up.values())


def classify_digit(hands):
    """NUMBER mode: 1 hand -> 0-5, 2 hands -> 0-10 total fingers. None if no hand."""
    if not hands:
        return None
    total = sum(count_fingers(fingers_up(h)) for h in hands[:2])
    return str(total)


# ---------------------------------------------------------------------------
# Feature extraction for LETTER mode
# ---------------------------------------------------------------------------

def _one_hand_vector(hand):
    """21 landmarks -> 42 numbers, translated to the wrist and scaled by hand size."""
    lm = hand.landmarks
    wx, wy = lm[WRIST].x, lm[WRIST].y
    ref = (((lm[MIDDLE_MCP].x - wx) ** 2 + (lm[MIDDLE_MCP].y - wy) ** 2) ** 0.5) or 1e-6
    vec = []
    for p in lm:
        vec.append((p.x - wx) / ref)
        vec.append((p.y - wy) / ref)
    return vec


def hands_to_features(hands):
    """Turn 0-2 Hands into a fixed FEATURE_LEN vector.

    Hands are ordered left-to-right by wrist x so the same two-hand sign always
    maps to the same slots. A missing hand is zero-filled; two presence flags
    tell the model how many hands were shown.
    """
    ordered = sorted(hands[:2], key=lambda h: h.landmarks[WRIST].x)
    slots = [None, None]
    for i, h in enumerate(ordered):
        slots[i] = h

    feats = []
    presence = []
    for slot in slots:
        if slot is None:
            feats.extend([0.0] * COORDS_PER_HAND)
            presence.append(0.0)
        else:
            feats.extend(_one_hand_vector(slot))
            presence.append(1.0)
    feats.extend(presence)
    return feats


# ---------------------------------------------------------------------------
# Drawing & debounce
# ---------------------------------------------------------------------------

def draw_hand(frame, hand):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (200, 200, 200), 2)
    for (x, y) in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


class StableLabel:
    """Debounce: accept a label only after N consecutive frames agree."""

    def __init__(self, hold=6):
        self.hold = hold
        self.current = None
        self._candidate = None
        self._streak = 0

    def update(self, label):
        if label == self._candidate:
            self._streak += 1
        else:
            self._candidate = label
            self._streak = 1
        if self._streak >= self.hold and label != self.current:
            self.current = label
            return True
        return False
