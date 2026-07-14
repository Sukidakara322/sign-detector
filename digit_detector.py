"""
Live hand-sign digit detector (0-9), rule-based.

Pipeline:
  Camera frame -> MediaPipe HandLandmarker (Tasks API) finds 21 landmarks ->
  decide which fingers are extended -> map the pattern to a digit ->
  print/draw it once it's held steadily.

This is the "stage 1" rule-based version. It recognizes counting-style
digits, not ASL:
  * One hand  -> 0-5, the number of extended fingers.
  * Two hands -> 0-10, the total extended fingers across both (so 8 = 5+3,
    10 = all fingers). Much easier and more robust than one-hand thumb
    conventions for 6-9, which could mis-read a '4' as an '8'.
Later we can replace the classify_* functions with a trained model without
touching the camera/landmark plumbing.

Uses the modern MediaPipe Tasks API (mediapipe >= 0.10, which removed the old
mp.solutions.hands module). Needs the model file hand_landmarker.task next to
this script (downloaded during setup).

Controls:
  q or Esc  - quit
  m         - toggle mirror (selfie view)
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

# Landmark indices (MediaPipe hand model, 21 points).
THUMB_TIP, THUMB_IP = 4, 3
FINGER_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}

# Connections for drawing the hand skeleton (pairs of landmark indices).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]


def fingers_up(landmarks, handedness_label):
    """Return {finger: bool} for which fingers look extended.

    landmarks is a list of 21 normalized landmarks (each with .x, .y in 0..1).
    Four fingers: tip higher on screen (smaller y) than the PIP joint = up.
    Thumb is horizontal, so compare x against the IP joint, direction chosen
    by the hand's left/right label.
    """
    up = {}
    for name in ("index", "middle", "ring", "pinky"):
        tip_y = landmarks[FINGER_TIPS[name]].y
        pip_y = landmarks[FINGER_PIPS[name]].y
        up[name] = tip_y < pip_y - 0.02  # small margin against jitter

    tip_x = landmarks[THUMB_TIP].x
    ip_x = landmarks[THUMB_IP].x
    if handedness_label == "Right":
        up["thumb"] = tip_x < ip_x - 0.02
    else:  # Left
        up["thumb"] = tip_x > ip_x + 0.02
    return up


def count_fingers(up):
    """Number of extended fingers (0-5) for one hand."""
    return sum(up.values())


def classify_two_hands(up_a, up_b):
    """With two hands, the digit is just the total fingers up (0-10)."""
    return str(count_fingers(up_a) + count_fingers(up_b))


def classify_digit(up):
    """One hand -> digit 0-5, based purely on how many fingers are extended.

    We deliberately keep single-hand recognition to 0-5 (the natural range of
    one hand). The old 6-9 rules relied on thumb-plus-finger conventions, but
    thumb detection is noisy: a single mis-detected thumb could flip a '4' into
    an '8'. Since two hands now cover 6-10 as a plain finger total, those
    fragile rules are gone. A stray thumb here can at worst read 4 as 5.
    """
    return str(count_fingers(up))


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
            return True  # newly confirmed
        return False


def draw_hand(frame, landmarks):
    """Draw the 21-point skeleton on the BGR frame."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (200, 200, 200), 2)
    for (x, y) in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def make_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: model file not found: {MODEL_PATH}")
        print("Download it from:")
        print("  https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open the webcam (index 0).")
        print("Close other apps using the camera, or try a different index.")
        return

    mirror = True
    stable = StableLabel(hold=6)
    landmarker = make_landmarker()
    frame_idx = 0

    print("Camera running. Show 0-9 on your hand. Press q or Esc to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        if mirror:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode wants a monotonically increasing timestamp (ms).
        frame_idx += 1
        result = landmarker.detect_for_video(mp_image, frame_idx * 33)

        # Compute the finger pattern for every detected hand.
        hands_up = []
        for i, landmarks in enumerate(result.hand_landmarks):
            label = result.handedness[i][0].category_name  # "Left"/"Right"
            # When mirrored, flip left/right to match what the user sees.
            if mirror:
                label = "Left" if label == "Right" else "Right"
            hands_up.append(fingers_up(landmarks, label))
            draw_hand(frame, landmarks)

        digit = None
        if len(hands_up) == 1:
            digit = classify_digit(hands_up[0])          # 0-9, single-hand rules
        elif len(hands_up) >= 2:
            digit = classify_two_hands(hands_up[0], hands_up[1])  # 0-10 total

        if stable.update(digit) and digit is not None:
            print(f"Detected: {digit}")

        shown = stable.current if stable.current is not None else "-"
        n_hands = len(hands_up)
        cv2.rectangle(frame, (0, 0), (300, 90), (0, 0, 0), -1)
        cv2.putText(frame, f"Digit: {shown}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
        cv2.putText(frame, f"hands: {n_hands}", (15, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        cv2.imshow("Hand Digit Detector (q=quit, m=mirror)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mirror = not mirror

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
