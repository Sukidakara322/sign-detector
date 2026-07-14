"""
Tiny mouse-driven UI toolkit for OpenCV windows: clickable buttons.

OpenCV has no widgets, so we draw rectangles and hit-test the mouse against
them. Usage:

    mouse = Mouse()
    cv2.setMouseCallback(window, mouse.on_event)
    ...
    btn = Button(x, y, w, h, "Record")
    btn.draw(frame, hover=btn.contains(*mouse.pos))
    if mouse.clicked_in(btn):
        ...   # button was pressed this frame
"""

import cv2


class Mouse:
    """Tracks cursor position and the most recent unconsumed left-click."""

    def __init__(self):
        self.pos = (0, 0)
        self._click = None  # (x, y) of a click not yet consumed
        self._wheel = 0     # accumulated wheel steps (+up / -down), unconsumed

    def on_event(self, event, x, y, flags, param):
        self.pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._click = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            # The signed wheel delta lives in the high 16 bits of `flags`.
            # (cv2.getMouseWheelDelta isn't present in every OpenCV build.)
            if hasattr(cv2, "getMouseWheelDelta"):
                delta = cv2.getMouseWheelDelta(flags)
            else:
                delta = (flags >> 16) & 0xFFFF
                if delta >= 0x8000:
                    delta -= 0x10000
            if delta > 0:
                self._wheel += 1
            elif delta < 0:
                self._wheel -= 1

    def take_wheel(self):
        """Return net wheel steps since the last call (+up / -down) and reset."""
        s = self._wheel
        self._wheel = 0
        return s

    def clicked_in(self, button):
        """True (once) if the pending click falls inside `button`. Consumes it."""
        if self._click and button.contains(*self._click):
            self._click = None
            return True
        return False

    def end_frame(self):
        """Drop any click that didn't land on a button this frame."""
        self._click = None


class Button:
    def __init__(self, x, y, w, h, label, color=(70, 70, 70),
                 text_color=(255, 255, 255)):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.label = label
        self.color = color
        self.text_color = text_color

    def contains(self, px, py):
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def draw(self, frame, hover=False):
        c = tuple(min(255, v + 55) for v in self.color) if hover else self.color
        cv2.rectangle(frame, (self.x, self.y),
                      (self.x + self.w, self.y + self.h), c, -1)
        cv2.rectangle(frame, (self.x, self.y),
                      (self.x + self.w, self.y + self.h), (200, 200, 200), 1)
        # center the label, shrinking the font until it fits the button width
        scale = 0.7
        pad = 12
        (tw, th), _ = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX,
                                      scale, 2)
        while tw > self.w - pad and scale > 0.3:
            scale -= 0.05
            (tw, th), _ = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX,
                                          scale, 2)
        tx = self.x + (self.w - tw) // 2
        ty = self.y + (self.h + th) // 2
        cv2.putText(frame, self.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, self.text_color, 2)
