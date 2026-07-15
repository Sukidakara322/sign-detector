"""
Sign typer: compose a string from hand signs, live.

Two modes (toggle with the 't' key, or the MODE control gesture in LETTER mode):
  NUMBER  - rule-based finger counting: 1 hand 0-5, 2 hands 0-10.
  LETTER  - your trained custom alphabet from sign_model.joblib
            (letters A-Z plus control gestures SPACE / BACKSP / CLEAR / MODE).

Typing works by DWELL-TO-COMMIT:
  hold a sign steady -> a progress bar fills -> one character is committed ->
  it locks until you drop or change the sign, so a held sign never repeats.

Keyboard (always available):
  t          toggle NUMBER / LETTER mode
  space      type a space
  backspace  delete last character
  c          clear the whole line
  s          save the line to typed_text.txt
  q / Esc    quit

Prereqs:
  * NUMBER mode works out of the box.
  * LETTER mode needs a trained model:  collect_data.py -> train_model.py
"""

import os
import cv2
import joblib

import handcore as hc

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "sign_model.joblib")
TEXT_OUT = os.path.join(HERE, "typed_text.txt")

CONFIDENCE_MIN = 0.60   # LETTER mode: ignore predictions below this probability
COMMIT_FRAMES = 30      # frames a sign must be held to commit one character


class LetterModel:
    """Wraps the trained classifier; predicts a label from a feature vector."""

    def __init__(self, path):
        self.ok = False
        if not os.path.exists(path):
            return
        blob = joblib.load(path)
        self.model = blob["model"]
        self.feature_len = blob["feature_len"]
        self.ok = True

    def predict(self, features):
        """Return (label, confidence) or (None, 0.0) if uncertain/unavailable."""
        if not self.ok or len(features) != self.feature_len:
            return None, 0.0
        proba = self.model.predict_proba([features])[0]
        idx = proba.argmax()
        conf = float(proba[idx])
        if conf < CONFIDENCE_MIN:
            return None, conf
        return self.model.classes_[idx], conf


class Typer:
    """Dwell-to-commit text builder shared by both modes."""

    def __init__(self, commit_frames=COMMIT_FRAMES):
        self.text = ""
        self.mode = "NUMBER"
        self.commit_frames = commit_frames
        self._label = None
        self._count = 0
        self._armed = True

    def progress(self):
        """0.0-1.0 fill of the current dwell (for the on-screen bar)."""
        if self._label is None or not self._armed:
            return 0.0
        return min(1.0, self._count / self.commit_frames)

    def feed(self, label):
        """Advance the state machine with this frame's stable label.

        Returns the committed label string when one fires this frame, else None.
        """
        if label != self._label:          # sign changed (or released) -> re-arm
            self._label = label
            self._count = 0
            self._armed = True
            return None
        if label is None or not self._armed:
            return None
        self._count += 1
        if self._count >= self.commit_frames:
            self._armed = False           # lock until the sign changes
            self._apply(label)
            return label
        return None

    def _apply(self, label):
        if label == "SPACE":
            self.text += " "
        elif label == "BACKSP":
            self.text = self.text[:-1]
        elif label == "CLEAR":
            self.text = ""
        elif label == "MODE":
            self.mode = "LETTER" if self.mode == "NUMBER" else "NUMBER"
        else:
            self.text += label            # letter or digit string


def wrap_text(text, width=28):
    """Split into display lines of at most `width` chars (keeps trailing space)."""
    lines, line = [], ""
    for ch in text:
        line += ch
        if len(line) >= width:
            lines.append(line)
            line = ""
    lines.append(line)
    return lines[-3:]  # show last 3 lines


def main():
    if not os.path.exists(hc.MODEL_PATH):
        print("ERROR: hand_landmarker.task not found.")
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open the webcam.")
        return

    letters = LetterModel(MODEL_PATH)
    if not letters.ok:
        print("No trained model found (sign_model.joblib). LETTER mode disabled.")
        print("Record + train it first:  collect_data.py -> train_model.py")

    typer = Typer()
    stable = hc.StableLabel(hold=3)
    landmarker = hc.make_landmarker(num_hands=2)
    frame_idx = 0

    print("Sign typer running. Keys: t=mode, space, backspace, c=clear, s=save, q=quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        frame, hands = hc.read_hands(landmarker, frame, frame_idx * 33, mirror=True)
        for h in hands:
            hc.draw_hand(frame, h)

        # ---- classify according to the active mode ----
        raw_label, conf = None, 0.0
        if typer.mode == "NUMBER":
            raw_label = hc.classify_digit(hands)
        elif hands and letters.ok:
            raw_label, conf = letters.predict(hc.hands_to_features(hands))

        stable.update(raw_label)
        committed = typer.feed(stable.current)
        if committed is not None:
            print(f"[{typer.mode}] committed: {committed!r} -> {typer.text!r}")

        _draw_hud(frame, typer, stable.current, conf)

        cv2.imshow("Sign Typer (t=mode, space, backspace, c=clear, s=save, q=quit)",
                   frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("t"):
            typer.mode = "LETTER" if typer.mode == "NUMBER" else "NUMBER"
        elif key == ord(" "):
            typer.text += " "
        elif key in (8, 127):            # backspace / delete
            typer.text = typer.text[:-1]
        elif key == ord("c"):
            typer.text = ""
        elif key == ord("s"):
            with open(TEXT_OUT, "w", encoding="utf-8") as f:
                f.write(typer.text)
            print(f"Saved to {TEXT_OUT}")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal text: {typer.text!r}")


def _draw_hud(frame, typer, current, conf):
    w = frame.shape[1]
    h = frame.shape[0]

    # top bar: mode + current sign + confidence
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"MODE: {typer.mode}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    label = current if current is not None else "-"
    extra = f"  ({conf*100:.0f}%)" if typer.mode == "LETTER" and conf else ""
    cv2.putText(frame, f"sign: {label}{extra}", (200, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # dwell progress bar
    p = typer.progress()
    cv2.rectangle(frame, (12, 44), (12 + 300, 60), (60, 60, 60), 1)
    cv2.rectangle(frame, (12, 44), (12 + int(300 * p), 60), (0, 200, 0), -1)

    # bottom: the composed text
    cv2.rectangle(frame, (0, h - 90), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, "TEXT:", (12, h - 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    for i, line in enumerate(wrap_text(typer.text)):
        cv2.putText(frame, line + "_", (12, h - 42 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


if __name__ == "__main__":
    main()
