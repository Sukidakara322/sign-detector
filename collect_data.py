"""
Record mode: capture samples of your custom hand signs into a dataset.

Workflow:
  1. Run this tool.  A live camera window opens.
  2. Pick the class you want to record:
        a-z          -> the uppercase letter A-Z
        [            -> control gesture SPACE
        ]            -> control gesture BACKSP (backspace)
        \\            -> control gesture MODE  (switch number/letter mode)
        -            -> control gesture CLEAR (erase the whole line)
     The current class is shown top-left.
  3. Form the sign with one or two hands, then press  r  to start recording.
     Hold the sign steady while it captures; wiggle/rotate slightly and move
     around the frame so the samples vary a little (this makes the model robust).
     Press  r  again to stop.
  4. Repeat for every class. Aim for ~80-150 samples each.
  5. Press  q / Esc  to quit. Samples are appended to data/gestures.csv.

Then run:  python train_model.py
"""

import os
import csv
import cv2

import handcore as hc

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "gestures.csv")

CONTROL_KEYS = {ord("["): "SPACE", ord("]"): "BACKSP", ord("\\"): "MODE",
                ord("-"): "CLEAR"}


def append_rows(path, label, feature_rows):
    """Append (label, *features) rows to the CSV, creating it if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            header = ["label"] + [f"f{i}" for i in range(hc.FEATURE_LEN)]
            writer.writerow(header)
        for row in feature_rows:
            writer.writerow([label] + [f"{v:.5f}" for v in row])


def delete_class(path, label):
    """Remove every saved sample for `label` from the CSV. Returns how many
    rows were deleted. Use this to redo a letter you recorded wrongly."""
    if not os.path.exists(path):
        return 0
    kept, removed, header = [], 0, None
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            if row[0] == label:
                removed += 1
            else:
                kept.append(row)
    if removed:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            if header:
                writer.writerow(header)
            writer.writerows(kept)
    return removed


def load_counts(path):
    """Return {label: sample_count} from an existing CSV (empty if none)."""
    counts = {}
    if not os.path.exists(path):
        return counts
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if row:
                counts[row[0]] = counts.get(row[0], 0) + 1
    return counts


def main():
    if not os.path.exists(hc.MODEL_PATH):
        print("ERROR: hand_landmarker.task not found next to the scripts.")
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open the webcam.")
        return

    counts = load_counts(CSV_PATH)
    current_class = "A"
    recording = False
    buffer = []          # feature rows captured in the current REC session
    landmarker = hc.make_landmarker(num_hands=2)
    frame_idx = 0

    print("Record mode. Pick a class (a-z, [ ] \\), press r to record, q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        frame, hands = hc.read_hands(landmarker, frame, frame_idx * 33, mirror=True)

        for h in hands:
            hc.draw_hand(frame, h)

        if recording and hands:
            buffer.append(hc.hands_to_features(hands))

        # ---- HUD ----
        total = counts.get(current_class, 0) + (len(buffer) if recording else 0)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 78), (0, 0, 0), -1)
        cv2.putText(frame, f"Class: {current_class}   samples: {total}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        status = f"REC ({len(buffer)})" if recording else "press r to record"
        color = (0, 0, 255) if recording else (180, 180, 180)
        cv2.putText(frame, status, (12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Record signs (a-z, [ ] \\ = controls, r=rec, q=quit)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            if recording:
                # stop: flush buffer to disk
                if buffer:
                    append_rows(CSV_PATH, current_class, buffer)
                    counts[current_class] = counts.get(current_class, 0) + len(buffer)
                    print(f"Saved {len(buffer)} samples for '{current_class}' "
                          f"(total {counts[current_class]}).")
                buffer = []
                recording = False
            else:
                buffer = []
                recording = True
        elif key in CONTROL_KEYS and not recording:
            current_class = CONTROL_KEYS[key]
        elif 97 <= key <= 122 and not recording:  # a-z
            current_class = chr(key).upper()

    if recording and buffer:  # save if quit mid-recording
        append_rows(CSV_PATH, current_class, buffer)
        print(f"Saved {len(buffer)} trailing samples for '{current_class}'.")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\nDataset summary:")
    for label, n in sorted(load_counts(CSV_PATH).items()):
        print(f"  {label:6} {n}")
    print(f"\nSaved to {CSV_PATH}\nNext: python train_model.py")


if __name__ == "__main__":
    main()
