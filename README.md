# Hand Sign Detector

A real-time desktop app that reads **hand signs from your webcam** and turns them into
**numbers and letters**, letting you type a string in the air with your hands.

It uses [MediaPipe](https://developers.google.com/mediapipe) to find 21 landmarks on
each hand, then classifies the pose:

- **Numbers (0-10)** work out of the box with simple finger-counting rules.
- **Letters (A-Z)** use a small machine-learning model that you train on **your own
  custom gestures** - you show the app each sign a few times and it learns them.

Everything is driven from a single window with a **mouse-clickable menu**. The only time
you touch the keyboard is when telling the app which letter you are recording.

---

## What it can do

- **Live hand tracking** of one or two hands from any webcam.
- **Number mode** - count fingers to type digits:
  - one hand -> **0-5**
  - two hands -> **0-10** (total fingers, e.g. 8 = 5 + 3, 10 = all ten fingers)
- **Letter mode** - recognize a **custom alphabet you record yourself**, plus control
  gestures for **space**, **backspace**, **clear**, and **mode-switch**.
- **Type by holding** - hold a sign steady and it commits one character (with a progress
  bar), then locks so it doesn't repeat until you change the sign.
- **Save** the composed text to a file.

---

## How it works

```
Webcam frame
   |
   v
MediaPipe HandLandmarker   ->  21 landmarks per hand
   |
   v
Feature normalization      ->  position/size-independent vector
   |
   +-- Number mode: finger-counting rules     ->  "0".."10"
   +-- Letter mode: trained KNN classifier     ->  "A".."Z" / SPACE / BACKSP / CLEAR / MODE
   |
   v
Dwell-to-commit typing     ->  builds the output string
```

The feature step normalizes the landmarks (relative to the wrist and scaled by hand
size), so the same sign is recognized wherever your hand is on screen and however far it
is from the camera. That is what lets the letter model learn from just a handful of
samples.

---

## Usage manual

Start the app:

```bash
python app.py
```

A window opens on the **main menu**. Click one of the options.

### 1. Collect Data - record your custom letter signs

This is where you teach the app your alphabet. (Numbers do not need training.)

1. **Pick the sign you are about to show** with the keyboard:
   - `a`-`z` -> letter **A-Z**
   - `[` -> **SPACE**, `]` -> **BACKSPACE**, `\` -> **MODE**, `-` -> **CLEAR**
     (control gestures)

   The selected class is shown top-left.
2. **Form the sign** with one or two hands.
3. Click **Record**. Every frame is captured as a sample (the counter climbs). Hold the
   sign and *wiggle / rotate / move around a little* - that variety makes the model
   robust. Aim for **~80-150 samples** per sign.
4. Click **Stop** to save that take.
5. Repeat for every sign, then go back to **Menu**.

**Tips**
- The top-right shows a live **hand count** (`REC hands 2/2`). While recording, only
  frames that match the hand-count of the first captured frame are kept, so a two-hand
  letter will not be polluted by frames where a hand briefly dropped out.
- **Two-hand signs:** MediaPipe struggles when hands **touch or overlap**. Since your
  alphabet is custom, design two-hand letters with a **small gap** between the hands
  (near each other, but not touching) so both stay detected.
- **Delete a sign:** if you recorded the wrong gesture for a letter, select that letter
  and click **Delete** -> it asks to confirm -> click again to wipe all its samples, then
  re-record.

### 2. Train Model - build the classifier

1. Click **Train Model**. It trains on everything you have recorded and shows a report:
   each class, its sample count, and a cross-validated accuracy estimate.
2. Scroll the list with the **mouse wheel** or the **Up / Down** buttons if you have many
   signs.
3. Click **Re-train** after changing your data, or **Menu** to go back.

The trained model is saved to `sign_model.joblib`. **Re-train whenever you add or delete
samples** - the model does not update until you do.

### 3. Sign Typer - type with signs

1. Click **Sign Typer**. The camera shows on top; your composed text and the buttons are
   in the panel below.
2. Switch between modes with the **Mode** button (the current mode is shown top-left):
   - **NUMBER** - finger counting, no training needed.
   - **LETTER** - your trained alphabet (needs a trained model).
3. **Hold a sign** to type it: a progress bar fills, then one character is committed. It
   will not repeat until you drop or change the sign.
4. Buttons: **Mode**, **Space**, **Back** (backspace), **Clear**, **Save** (writes
   `typed_text.txt`), **Menu**.

---

## Project structure

| File | Purpose |
|------|---------|
| `app.py` | **Main entry point** - the menu and all screens |
| `handcore.py` | Hand detection, feature extraction, number rules, shared helpers |
| `collect_data.py` | Recording samples to `data/gestures.csv` |
| `train_model.py` | Training the KNN classifier -> `sign_model.joblib` |
| `sign_typer.py` | Dwell-to-commit typing logic |
| `ui.py` | Minimal mouse-button toolkit for the OpenCV window |
| `digit_detector.py` | Standalone number-only demo (optional) |
| `hand_landmarker.task` | MediaPipe hand model (bundled) |
| `requirements.txt` | Python dependencies |

---

## Installation guide (run it on another computer)

Follow these steps to launch the app on a fresh machine from this repository.

### Prerequisites
- A **webcam**.
- **Python 3.9-3.13** installed and on your PATH. Check with:
  ```bash
  python --version
  ```
  (On Windows, install from [python.org](https://www.python.org/downloads/) and tick
  *"Add Python to PATH"* during setup.)
- **Git** installed.

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/hand-sign-detector.git
   cd hand-sign-detector
   ```

2. *(Recommended)* **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Check the model file is present.** The repo includes `hand_landmarker.task` next to
   `app.py`. If it is missing, download it:
   ```
   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   ```
   and place it in the project folder.

5. **Run the app**
   ```bash
   python app.py
   ```

That is it - the menu should appear.

### First-run notes
- **Number mode works immediately** - no setup needed.
- **Letter mode needs a trained model.** If the repo did **not** include `data/` and
  `sign_model.joblib` (they may be excluded to keep gesture data private), you must record
  your own signs and train first: **Collect Data -> Train Model -> Sign Typer**.
- If the camera does not open, close any other app using the webcam, or make sure your OS
  has granted camera permission to the terminal/Python.

---

## Tech stack

Python, [MediaPipe](https://developers.google.com/mediapipe), OpenCV, scikit-learn,
NumPy.
