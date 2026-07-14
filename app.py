"""
Sign Detector - main application (START HERE).

Run:  python app.py

A single window with a mouse-driven menu. Everything is clicked, not typed --
the ONLY keyboard use is in Collect Data, where you press a letter key to say
which sign you are currently showing.

Screens:
  MENU          -> Collect Data | Train Model | Sign Typer | Quit
  Collect Data  -> record samples of your custom signs (mouse: Record/Stop, Menu;
                   keyboard: a-z / [ ] \\ to choose the class being shown)
  Train Model   -> trains the classifier from your samples, shows accuracy
  Sign Typer    -> compose text from signs (mouse: Mode, Space, Backspace,
                   Clear, Save, Menu). Hold a sign to type it.
"""

import os
import cv2
import numpy as np

import handcore as hc
import collect_data as cd
import train_model as tm
from sign_typer import Typer, LetterModel, wrap_text
from ui import Mouse, Button

WINDOW = "Sign Detector"
HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_OUT = os.path.join(HERE, "typed_text.txt")

# Colors (BGR)
BG = (30, 30, 30)
ACCENT = (120, 90, 40)
GREEN = (40, 120, 40)
RED = (40, 40, 150)


class App:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.landmarker = hc.make_landmarker(num_hands=2)
        self.mouse = Mouse()
        self.frame_idx = 0
        self.state = "MENU"

        # per-screen state, (re)initialized on entry
        self.collect = None
        self.typer_state = None
        self.train_report = None
        self.train_scroll = 0

    # ---- frame helpers -------------------------------------------------
    def grab(self):
        ok, raw = self.cap.read()
        if not ok:
            return None
        self.frame_idx += 1
        return raw

    def detect(self, raw):
        return hc.read_hands(self.landmarker, raw, self.frame_idx * 33, mirror=True)

    # ---- main loop -----------------------------------------------------
    def run(self):
        if not self.cap.isOpened():
            print("ERROR: could not open the webcam.")
            return
        if not os.path.exists(hc.MODEL_PATH):
            print("ERROR: hand_landmarker.task not found next to app.py.")
            return

        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.mouse.on_event)

        while self.state != "QUIT":
            raw = self.grab()
            if raw is None:
                break
            if self.state == "MENU":
                self.screen_menu(raw)
            elif self.state == "COLLECT":
                self.screen_collect(raw)
            elif self.state == "TRAIN":
                self.screen_train(raw)
            elif self.state == "TYPER":
                self.screen_typer(raw)

            # window closed via the X button -> quit
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

        self.landmarker.close()
        self.cap.release()
        cv2.destroyAllWindows()

    # ---- MENU ----------------------------------------------------------
    def screen_menu(self, raw):
        frame = cv2.flip(raw, 1)
        frame = (frame * 0.25).astype("uint8")  # dim the camera as a backdrop
        h, w = frame.shape[:2]

        cv2.putText(frame, "SIGN DETECTOR", (w // 2 - 190, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(frame, "click an option", (w // 2 - 90, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        bw, bh, gap = 320, 60, 20
        bx = w // 2 - bw // 2
        by = 170
        items = [
            ("Collect Data", ACCENT, "COLLECT"),
            ("Train Model", ACCENT, "TRAIN"),
            ("Sign Typer", GREEN, "TYPER"),
            ("Quit", RED, "QUIT"),
        ]
        buttons = []
        for i, (label, color, target) in enumerate(items):
            b = Button(bx, by + i * (bh + gap), bw, bh, label, color)
            buttons.append((b, target))

        clicked = None
        for b, target in buttons:
            b.draw(frame, hover=b.contains(*self.mouse.pos))
            if self.mouse.clicked_in(b):
                clicked = target

        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)

        if clicked == "COLLECT":
            self.collect = {"class": "A", "recording": False, "buffer": [],
                            "counts": cd.load_counts(cd.CSV_PATH),
                            "pending_delete": False, "expected_hands": None}
            self.state = "COLLECT"
        elif clicked == "TRAIN":
            self.train_report = None
            self.train_scroll = 0
            self.state = "TRAIN"
        elif clicked == "TYPER":
            self.typer_state = {"typer": Typer(), "stable": hc.StableLabel(hold=3),
                                "letters": LetterModel(
                                    os.path.join(HERE, "sign_model.joblib"))}
            self.state = "TYPER"
        elif clicked == "QUIT":
            self.state = "QUIT"

    # ---- COLLECT DATA --------------------------------------------------
    def screen_collect(self, raw):
        st = self.collect
        frame, hands = self.detect(raw)
        for hnd in hands:
            hc.draw_hand(frame, hnd)
        n_hands = len(hands)

        # Capture, but only frames that match this take's hand-count. The count
        # is locked on the first captured frame; if a hand later drops out (two
        # hands touching/overlapping is MediaPipe's weak spot), those frames are
        # skipped so a two-hand letter isn't polluted with one-hand samples.
        if st["recording"] and hands:
            if st["expected_hands"] is None:
                st["expected_hands"] = n_hands
            if n_hands == st["expected_hands"]:
                st["buffer"].append(hc.hands_to_features(hands))

        h, w = frame.shape[:2]
        # top HUD
        cv2.rectangle(frame, (0, 0), (w, 96), (0, 0, 0), -1)
        saved = st["counts"].get(st["class"], 0)
        live = len(st["buffer"]) if st["recording"] else 0
        cv2.putText(frame, f"Class: {st['class']}    saved: {saved}   this take: {live}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Keyboard: a-z = letter,  [ = SPACE  ] = BACKSP  \\ = MODE",
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        # live hand-count indicator (top-right) — key feedback for two-hand signs
        exp = st["expected_hands"]
        if st["recording"] and exp is not None:
            match = n_hands == exp
            col = (0, 255, 0) if match else (0, 165, 255)
            cv2.putText(frame, f"REC  hands {n_hands}/{exp}", (w - 300, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            if not match:
                cv2.putText(frame, "hand lost - not capturing", (w - 300, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1)
        else:
            col = (0, 255, 0) if n_hands else (120, 120, 120)
            cv2.putText(frame, f"hands: {n_hands}", (w - 200, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

        # bottom toolbar: Record | Delete | Menu, all sized to the frame width.
        margin, gap, bh, by = 8, 8, 46, h - 54
        side_w = min(170, (w - 2 * margin - 2 * gap) // 3)   # Record & Menu widths
        rec_label = "Stop" if st["recording"] else "Record"
        rec_color = RED if st["recording"] else GREEN
        b_rec = Button(margin, by, side_w, bh, rec_label, rec_color)
        b_menu = Button(w - margin - side_w, by, side_w, bh, "Menu", ACCENT)

        # Delete-with-confirm button (hidden while recording) fills the middle.
        b_del = None
        if not st["recording"]:
            if st["pending_delete"]:
                del_label = f"Confirm delete {st['class']}?"
                del_color = RED
            else:
                del_label = f"Delete {st['class']} ({saved})"
                del_color = (60, 60, 90)
            del_x = margin + side_w + gap
            del_w = (w - margin - side_w) - gap - del_x
            b_del = Button(del_x, by, del_w, bh, del_label, del_color)

        for b in (b_rec, b_menu, b_del):
            if b is not None:
                b.draw(frame, hover=b.contains(*self.mouse.pos))

        rec_click = self.mouse.clicked_in(b_rec)
        menu_click = self.mouse.clicked_in(b_menu)
        del_click = b_del is not None and self.mouse.clicked_in(b_del)

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF

        # class selection via keyboard (only when not recording).
        # Changing the selected class cancels any pending delete confirmation.
        if not st["recording"]:
            new_class = None
            if key in cd.CONTROL_KEYS:
                new_class = cd.CONTROL_KEYS[key]
            elif 97 <= key <= 122:  # a-z
                new_class = chr(key).upper()
            if new_class is not None and new_class != st["class"]:
                st["class"] = new_class
                st["pending_delete"] = False

        if del_click:
            if st["pending_delete"]:
                removed = cd.delete_class(cd.CSV_PATH, st["class"])
                st["counts"][st["class"]] = 0
                st["pending_delete"] = False
                print(f"Deleted {removed} samples for {st['class']!r}.")
            else:
                st["pending_delete"] = True   # arm; next click confirms

        if rec_click:
            st["pending_delete"] = False       # starting/stopping cancels a pending delete
            if st["recording"]:
                if st["buffer"]:
                    cd.append_rows(cd.CSV_PATH, st["class"], st["buffer"])
                    st["counts"][st["class"]] = saved + len(st["buffer"])
                    print(f"Saved {len(st['buffer'])} samples for {st['class']!r}.")
                st["buffer"] = []
                st["recording"] = False
            else:
                st["buffer"] = []
                st["expected_hands"] = None   # lock it on the first captured frame
                st["recording"] = True

        if menu_click:
            if st["recording"] and st["buffer"]:  # don't lose an in-progress take
                cd.append_rows(cd.CSV_PATH, st["class"], st["buffer"])
            self.state = "MENU"

    # ---- TRAIN MODEL ---------------------------------------------------
    def screen_train(self, raw):
        if self.train_report is None:
            # run training once on entry (blocks briefly, no camera needed)
            self.train_report = tm.train()
            print(self.train_report)

        frame = cv2.flip(raw, 1)
        frame = (frame * 0.2).astype("uint8")
        h, w = frame.shape[:2]
        lines = self.train_report.splitlines()

        cv2.putText(frame, "TRAIN MODEL", (30, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        # Scrollable text area between the title and the toolbar. The class list
        # can be long (26+ letters), so only the visible slice is drawn and the
        # rest is reached by the wheel or the Up/Down buttons.
        y_top, line_h, y_bottom = 70, 26, h - 96
        max_visible = max(1, (y_bottom - y_top) // line_h)
        max_scroll = max(0, len(lines) - max_visible)

        self.train_scroll -= self.mouse.take_wheel()       # wheel up -> scroll up
        self.train_scroll = max(0, min(self.train_scroll, max_scroll))

        visible = lines[self.train_scroll:self.train_scroll + max_visible]
        for i, line in enumerate(visible):
            cv2.putText(frame, line, (30, y_top + 18 + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        if max_scroll > 0:
            last = self.train_scroll + len(visible)
            cv2.putText(frame, f"{self.train_scroll + 1}-{last} of {len(lines)} "
                               f"(wheel or Up/Down)", (30, h - 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            # scrollbar: track + thumb on the right edge
            tx, area = w - 18, y_bottom - y_top
            cv2.rectangle(frame, (tx, y_top), (tx + 8, y_bottom), (60, 60, 60), -1)
            thumb_h = max(24, int(max_visible / len(lines) * area))
            thumb_y = y_top + int(self.train_scroll / max_scroll * (area - thumb_h))
            cv2.rectangle(frame, (tx, thumb_y), (tx + 8, thumb_y + thumb_h),
                          (0, 200, 0), -1)

        # toolbar: Re-train | Up | Down | Menu, sized to the frame width
        defs = [("Re-train", ACCENT, "retrain"), ("Up", (70, 70, 70), "up"),
                ("Down", (70, 70, 70), "down"), ("Menu", GREEN, "menu")]
        margin, gap, bh = 8, 8, 48
        n = len(defs)
        bw = (w - 2 * margin - (n - 1) * gap) // n
        by = h - bh - 8
        x = margin
        buttons = []
        for label, color, act in defs:
            b = Button(x, by, bw, bh, label, color)
            buttons.append((b, act))
            x += bw + gap

        action = None
        for b, act in buttons:
            b.draw(frame, hover=b.contains(*self.mouse.pos))
            if self.mouse.clicked_in(b):
                action = act

        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)

        if action == "retrain":
            self.train_report = None
            self.train_scroll = 0
        elif action == "up":
            self.train_scroll = max(0, self.train_scroll - 3)
        elif action == "down":
            self.train_scroll = min(max_scroll, self.train_scroll + 3)
        elif action == "menu":
            self.state = "MENU"

    # ---- SIGN TYPER ----------------------------------------------------
    def screen_typer(self, raw):
        ts = self.typer_state
        typer, stable, letters = ts["typer"], ts["stable"], ts["letters"]
        frame, hands = self.detect(raw)
        for hnd in hands:
            hc.draw_hand(frame, hnd)

        raw_label, conf = None, 0.0
        if typer.mode == "NUMBER":
            raw_label = hc.classify_digit(hands)
        elif hands and letters.ok:
            raw_label, conf = letters.predict(hc.hands_to_features(hands))

        stable.update(raw_label)
        committed = typer.feed(stable.current)
        if committed is not None:
            print(f"[{typer.mode}] typed {committed!r} -> {typer.text!r}")

        # Top HUD overlays only the thin strip at the top of the camera.
        self._draw_typer_hud(frame, typer, stable.current, conf, letters.ok)

        # Add a black strip BELOW the video for text + buttons, so they no
        # longer cover the camera (keeps the hands fully visible).
        fh, fw = frame.shape[:2]
        strip_h = 140
        canvas = np.zeros((fh + strip_h, fw, 3), dtype=np.uint8)
        canvas[:fh] = frame

        # composed text, drawn in the strip
        cv2.putText(canvas, "TEXT:", (12, fh + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        for i, line in enumerate(wrap_text(typer.text, width=max(20, fw // 16))[-2:]):
            cv2.putText(canvas, line + "_", (12, fh + 52 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # toolbar: equal-width buttons sized to the frame width, placed in the strip
        defs = [
            ("Mode", ACCENT, "mode"),          # current mode is shown in the top HUD
            ("Space", (70, 70, 70), "space"),
            ("Back", (70, 70, 70), "back"),
            ("Clear", (70, 70, 70), "clear"),
            ("Save", GREEN, "save"),
            ("Menu", RED, "menu"),
        ]
        margin, gap, bh = 8, 8, 44
        n = len(defs)
        bw = (fw - 2 * margin - (n - 1) * gap) // n
        by = fh + strip_h - bh - 8
        x = margin
        buttons = []
        for label, color, act in defs:
            b = Button(x, by, bw, bh, label, color)
            buttons.append((b, act))
            x += bw + gap

        action = None
        for b, act in buttons:
            b.draw(canvas, hover=b.contains(*self.mouse.pos))
            if self.mouse.clicked_in(b):
                action = act

        cv2.imshow(WINDOW, canvas)
        cv2.waitKey(1)

        if action == "mode":
            typer.mode = "LETTER" if typer.mode == "NUMBER" else "NUMBER"
        elif action == "space":
            typer.text += " "
        elif action == "back":
            typer.text = typer.text[:-1]
        elif action == "clear":
            typer.text = ""
        elif action == "save":
            with open(TEXT_OUT, "w", encoding="utf-8") as f:
                f.write(typer.text)
            print(f"Saved text to {TEXT_OUT}")
        elif action == "menu":
            self.state = "MENU"

    def _draw_typer_hud(self, frame, typer, current, conf, model_ok):
        w = frame.shape[1]
        cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(frame, f"MODE: {typer.mode}", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        label = current if current is not None else "-"
        extra = f" ({conf*100:.0f}%)" if typer.mode == "LETTER" and conf else ""
        cv2.putText(frame, f"sign: {label}{extra}", (230, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if typer.mode == "LETTER" and not model_ok:
            cv2.putText(frame, "no model - train first", (230, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)

        # dwell progress bar
        p = typer.progress()
        cv2.rectangle(frame, (12, 44), (312, 60), (60, 60, 60), 1)
        cv2.rectangle(frame, (12, 44), (12 + int(300 * p), 60), (0, 200, 0), -1)


def main():
    App().run()


if __name__ == "__main__":
    main()
