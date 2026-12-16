import sys
import time
from math import hypot

import pyautogui as pag

from smart_workspace.cursor_mapping import HandPose, RelativeCursorMapper
from smart_workspace.gestures import Signal, threshold_signal

RELEASE_DEBOUNCE_MS = 60
TRACKING_GRACE_MS = 180
CLICK_DEADZONE_PX = 10.0


def move_cursor_by(dx: int, dy: int, *, dragging: bool = False) -> bool:
    """Move the pointer by a relative pixel delta and report whether control can continue."""
    width, height = pag.size()
    if width < 3 or height < 3:
        print("Desktop cursor needs an active display.", file=sys.stderr)
        return False
    if dx == 0 and dy == 0:
        return True

    cur_x, cur_y = pag.position()
    # Leave the outermost pixels reachable by the physical mouse for the fail-safe.
    target_x = min(max(int(cur_x) + dx, 1), width - 2)
    target_y = min(max(int(cur_y) + dy, 1), height - 2)
    if target_x == int(cur_x) and target_y == int(cur_y):
        return True

    try:
        if dragging:
            pag.dragTo(target_x, target_y, button=pag.LEFT, mouseDownUp=False, _pause=False)
        else:
            pag.moveTo(target_x, target_y, _pause=False)
    except pag.FailSafeException:
        print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
        return False
    return True


class DesktopCursor:
    def __init__(
        self,
        mapper: RelativeCursorMapper | None = None,
        *,
        release_debounce_ms: int = RELEASE_DEBOUNCE_MS,
        tracking_grace_ms: int = TRACKING_GRACE_MS,
        click_deadzone_px: float = CLICK_DEADZONE_PX,
    ) -> None:
        self.mapper = mapper if mapper is not None else RelativeCursorMapper()
        self.release_debounce_ms = release_debounce_ms
        self.tracking_grace_ms = tracking_grace_ms
        self.click_deadzone_px = click_deadzone_px

        self.dragging = False
        self._ready_to_drag = False
        self._open_since_ms: int | None = None
        self._lost_since_ms: int | None = None
        self._drag_slop_active = False
        self._slop_dx = 0.0
        self._slop_dy = 0.0

    def update(
        self,
        pose: HandPose | None,
        pinch_ratio: float | None,
        timestamp_ms: int | None = None,
    ) -> bool:
        return self.update_signal(pose, threshold_signal(pinch_ratio), timestamp_ms)

    def update_signal(
        self,
        pose: HandPose | None,
        signal: Signal,
        timestamp_ms: int | None = None,
    ) -> bool:
        """Handle one camera frame and report whether desktop control can continue."""
        now_ms = time.monotonic_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms

        if pose is None or signal is None:
            self.mapper.reset()
            self._open_since_ms = None
            if self._lost_since_ms is None:
                self._lost_since_ms = now_ms
            if now_ms - self._lost_since_ms >= self.tracking_grace_ms:
                if self.dragging:
                    self.cancel_drag()
                else:
                    self._ready_to_drag = False
            return True

        self._lost_since_ms = None
        width, height = pag.size()
        if width < 3 or height < 3:
            print("Desktop cursor needs an active display.", file=sys.stderr)
            self.cancel_drag()
            return False
        dx, dy = self.mapper.update(pose, now_ms, (width - 2, height - 2))

        if signal == "open":
            if self.dragging:
                if self._open_since_ms is None:
                    self._open_since_ms = now_ms
                if now_ms - self._open_since_ms >= self.release_debounce_ms:
                    self._release_button()
                    self._ready_to_drag = True
                    self._open_since_ms = None
                    return True
                else:
                    # Freeze drag motion briefly while fingers open so drops stay accurate.
                    return True
            else:
                self._ready_to_drag = True
                self._open_since_ms = None
        elif signal == "close":
            self._open_since_ms = None
            if not self.dragging and self._ready_to_drag:
                self._ready_to_drag = False
                self.dragging = True
                self._drag_slop_active = self.click_deadzone_px > 0
                self._slop_dx = 0.0
                self._slop_dy = 0.0
                try:
                    # Grab at the position already aimed at before the fingers close.
                    pag.mouseDown(button=pag.LEFT, _pause=False)
                except pag.FailSafeException:
                    self.dragging = False
                    self._drag_slop_active = False
                    print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
                    return False
                return True
        else:
            self._open_since_ms = None

        if self.dragging and self._drag_slop_active:
            self._slop_dx += dx
            self._slop_dy += dy
            if hypot(self._slop_dx, self._slop_dy) < self.click_deadzone_px:
                return True
            self._drag_slop_active = False

        if move_cursor_by(dx, dy, dragging=self.dragging):
            return True
        self.cancel_drag()
        return False

    def reset(self) -> None:
        """Cancel any active drag and clear relative motion state."""
        self.cancel_drag()
        self.mapper.reset()

    def cancel_drag(self) -> None:
        self._ready_to_drag = False
        self._open_since_ms = None
        self._lost_since_ms = None
        self._drag_slop_active = False
        self._slop_dx = 0.0
        self._slop_dy = 0.0
        self._release_button()

    def _release_button(self) -> None:
        if not self.dragging:
            return

        try:
            pag.mouseUp(button=pag.LEFT, _pause=False)
        except pag.FailSafeException:
            # A corner stops normal commands, but the held button still needs an up event.
            pag.platformModule._mouseUp(*pag.position(), pag.LEFT)
        self.dragging = False
        self._drag_slop_active = False


def minimize_window():
    """
    Minimizes the currently active window using the Command + M keyboard shortcut.
    """
    pag.hotkey("cmd", "m")


def maximize_window():
    """
    Maximizes the currently active window using the Command + Control + F keyboard shortcut.
    """
    pag.hotkey("cmd", "ctrl", "f")
