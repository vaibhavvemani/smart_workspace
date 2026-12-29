import sys
import time
from math import hypot
from typing import Literal

import pyautogui as pag

from smart_workspace.cursor_mapping import HandPose, RelativeCursorMapper
from smart_workspace.gesture_engine import GestureAction, GestureEngine
from smart_workspace.gestures import PoseName, Signal, threshold_signal
from smart_workspace.window_drag import SnapZone, WindowDragger, detect_snap_zone

try:
    import Quartz
except ImportError:
    Quartz = None

RELEASE_DEBOUNCE_MS = 60
TRACKING_GRACE_MS = 180
CLICK_DEADZONE_PX = 10.0

# macOS virtual key codes for Quartz CGEvents.
_MAC_KEY_COMMAND = 55
_MAC_KEY_CONTROL = 59
_MAC_KEY_M = 46
_MAC_KEY_F = 3
_MAC_KEY_LEFT = 123
_MAC_KEY_RIGHT = 124


def _send_macos_hotkey(
    key_code: int,
    flags: int,
    fallback_keys: tuple[str, ...],
    *,
    modifier_keys: tuple[int, ...] = (),
) -> bool:
    """Send a system shortcut with explicit modifier key events and flags on macOS."""
    if sys.platform == "darwin" and Quartz is not None:
        source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
        for mod_code in modifier_keys:
            mod_down = Quartz.CGEventCreateKeyboardEvent(source, mod_code, True)
            if mod_down is not None:
                Quartz.CGEventSetFlags(mod_down, flags)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, mod_down)
        if modifier_keys:
            time.sleep(0.015)

        down = Quartz.CGEventCreateKeyboardEvent(source, key_code, True)
        up = Quartz.CGEventCreateKeyboardEvent(source, key_code, False)
        if down is None or up is None:
            return False
        Quartz.CGEventSetFlags(down, flags)
        Quartz.CGEventSetFlags(up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        time.sleep(0.015)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

        if modifier_keys:
            time.sleep(0.015)
            for mod_code in reversed(modifier_keys):
                mod_up = Quartz.CGEventCreateKeyboardEvent(source, mod_code, False)
                if mod_up is not None:
                    Quartz.CGEventSetFlags(mod_up, 0)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, mod_up)
        return True

    try:
        pag.hotkey(*fallback_keys)
    except pag.FailSafeException:
        print("Desktop shortcut stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
        return False
    return True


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


def scroll_content(clicks: int) -> bool:
    """Scroll vertically at the current cursor location."""
    if clicks == 0:
        return True
    try:
        pag.scroll(clicks, _pause=False)
    except pag.FailSafeException:
        print("Desktop scroll stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
        return False
    return True


def switch_space(direction: Literal["left", "right"]) -> bool:
    """Switch macOS Spaces/Desktops using Control + Left/Right Arrow."""
    key_code = _MAC_KEY_LEFT if direction == "left" else _MAC_KEY_RIGHT
    flags = (
        Quartz.kCGEventFlagMaskControl
        | Quartz.kCGEventFlagMaskSecondaryFn
        | Quartz.kCGEventFlagMaskNumericPad
        if Quartz is not None
        else 0
    )
    return _send_macos_hotkey(
        key_code, flags, ("ctrl", direction), modifier_keys=(_MAC_KEY_CONTROL,)
    )


def minimize_window() -> bool:
    """Minimize the currently active window using Command + M."""
    flags = Quartz.kCGEventFlagMaskCommand if Quartz is not None else 0
    return _send_macos_hotkey(
        _MAC_KEY_M, flags, ("command", "m"), modifier_keys=(_MAC_KEY_COMMAND,)
    )


def maximize_window() -> bool:
    """Toggle full screen for the currently active window using Command + Control + F."""
    flags = (
        Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
        if Quartz is not None
        else 0
    )
    return _send_macos_hotkey(
        _MAC_KEY_F,
        flags,
        ("command", "ctrl", "f"),
        modifier_keys=(_MAC_KEY_COMMAND, _MAC_KEY_CONTROL),
    )


class DesktopCursor:
    def __init__(
        self,
        mapper: RelativeCursorMapper | None = None,
        gesture_engine: GestureEngine | None = None,
        window_dragger: WindowDragger | None = None,
        *,
        release_debounce_ms: int = RELEASE_DEBOUNCE_MS,
        tracking_grace_ms: int = TRACKING_GRACE_MS,
        click_deadzone_px: float = CLICK_DEADZONE_PX,
    ) -> None:
        self.mapper = mapper if mapper is not None else RelativeCursorMapper()
        self.gesture_engine = gesture_engine if gesture_engine is not None else GestureEngine()
        self.window_dragger = window_dragger if window_dragger is not None else WindowDragger()
        self.release_debounce_ms = release_debounce_ms
        self.tracking_grace_ms = tracking_grace_ms
        self.click_deadzone_px = click_deadzone_px

        self.dragging = False
        self.last_action = GestureAction()
        self._drag_mode: Literal["pending", "window", "mouse"] | None = None
        self._pending_snap_zone: SnapZone | None = None
        self._ready_to_drag = False
        self._open_since_ms: int | None = None
        self._lost_since_ms: int | None = None
        self._slop_dx = 0.0
        self._slop_dy = 0.0

    def update(
        self,
        pose: HandPose | None,
        pinch_ratio: float | None,
        timestamp_ms: int | None = None,
        *,
        pose_name: PoseName | None = None,
    ) -> bool:
        return self.update_signal(pose, threshold_signal(pinch_ratio), timestamp_ms, pose_name=pose_name)

    def update_signal(
        self,
        pose: HandPose | None,
        signal: Signal,
        timestamp_ms: int | None = None,
        *,
        pose_name: PoseName | None = None,
    ) -> bool:
        """Handle one camera frame and report whether desktop control can continue."""
        now_ms = time.monotonic_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms

        if pose is None or signal is None:
            self.mapper.reset()
            self.last_action = self.gesture_engine.update(None, None, now_ms, dragging=self.dragging)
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

        # Handle pinch click / pinch-anywhere window drag / release transitions first.
        if signal == "open":
            if self.dragging:
                if self._open_since_ms is None:
                    self._open_since_ms = now_ms
                if now_ms - self._open_since_ms >= self.release_debounce_ms:
                    ok = self._finish_pinch()
                    self._ready_to_drag = True
                    self._open_since_ms = None
                    self.mapper.update(pose, now_ms, (width - 2, height - 2))
                    self.last_action = self.gesture_engine.update(pose, pose_name, now_ms, dragging=False)
                    return ok
                self.mapper.update(pose, now_ms, (width - 2, height - 2))
                self.last_action = GestureAction()
                return True
            self._ready_to_drag = True
            self._open_since_ms = None
        elif signal == "close":
            self._open_since_ms = None
            if not self.dragging and self._ready_to_drag:
                self._ready_to_drag = False
                self.dragging = True
                self._slop_dx = 0.0
                self._slop_dy = 0.0
                self.mapper.update(pose, now_ms, (width - 2, height - 2))
                self.last_action = self.gesture_engine.update(pose, "pinch", now_ms, dragging=True)
                if self.click_deadzone_px > 0:
                    # Wait for either release (clean click) or pull past deadzone (window drag).
                    self._drag_mode = "pending"
                    return True
                return self._begin_drag_mode()
        else:
            self._open_since_ms = None

        # Evaluate secondary gestures (scroll, desktop swipe, dwell minimize) when not pinching.
        action = self.gesture_engine.update(pose, pose_name, now_ms, dragging=self.dragging)
        self.last_action = action

        if action.minimize:
            self.mapper.reset()
            if not minimize_window():
                self.cancel_drag()
                return False
            return True

        if action.switch_space is not None:
            self.mapper.reset()
            if not switch_space(action.switch_space):
                self.cancel_drag()
                return False
            return True

        if action.scroll_clicks != 0:
            if not scroll_content(action.scroll_clicks):
                self.cancel_drag()
                return False

        if action.suppress_cursor:
            self.mapper.reset()
            return True

        dx, dy = self.mapper.update(pose, now_ms, (width - 2, height - 2))

        if self.dragging:
            if self._drag_mode == "pending":
                self._slop_dx += dx
                self._slop_dy += dy
                if hypot(self._slop_dx, self._slop_dy) < self.click_deadzone_px:
                    return True
                if not self._begin_drag_mode():
                    return False

            if self._drag_mode == "window":
                return self._move_window_and_cursor(dx, dy, width, height)

            if move_cursor_by(dx, dy, dragging=True):
                return True
            self.cancel_drag()
            return False

        if move_cursor_by(dx, dy, dragging=False):
            return True
        self.cancel_drag()
        return False

    def _begin_drag_mode(self) -> bool:
        """Start dragging the window under the cursor, falling back to a normal mouse drag."""
        cur_x, cur_y = pag.position()
        if self.window_dragger.begin(cur_x, cur_y):
            self._drag_mode = "window"
            return True

        try:
            pag.mouseDown(button=pag.LEFT, _pause=False)
        except pag.FailSafeException:
            self.dragging = False
            self._drag_mode = None
            print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
            return False
        self._drag_mode = "mouse"
        return True

    def _move_window_and_cursor(self, dx: int, dy: int, width: int, height: int) -> bool:
        cur_x, cur_y = pag.position()
        target_x = min(max(int(cur_x) + dx, 1), width - 2)
        target_y = min(max(int(cur_y) + dy, 1), height - 2)
        actual_dx = target_x - int(cur_x)
        actual_dy = target_y - int(cur_y)

        if actual_dx != 0 or actual_dy != 0:
            self.window_dragger.move_by(actual_dx, actual_dy)
            try:
                pag.moveTo(target_x, target_y, _pause=False)
            except pag.FailSafeException:
                print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
                self.cancel_drag()
                return False

        self._pending_snap_zone = detect_snap_zone(target_x, target_y, (width, height))
        if self._pending_snap_zone == "left":
            self.last_action = GestureAction(active_gesture="Snap left half")
        elif self._pending_snap_zone == "right":
            self.last_action = GestureAction(active_gesture="Snap right half")
        elif self._pending_snap_zone == "full":
            self.last_action = GestureAction(active_gesture="Snap full screen")
        else:
            self.last_action = GestureAction()
        return True

    def _finish_pinch(self) -> bool:
        """Complete a pinch: emit a click if still in deadzone, or release an active drag."""
        mode = self._drag_mode
        snap_zone = self._pending_snap_zone
        self._drag_mode = None
        self._pending_snap_zone = None
        self.dragging = False

        if mode == "pending":
            try:
                pag.mouseDown(button=pag.LEFT, _pause=False)
                pag.mouseUp(button=pag.LEFT, _pause=False)
            except pag.FailSafeException:
                print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
                return False
            return True

        if mode == "window":
            if snap_zone is not None:
                self.window_dragger.snap_to_zone(snap_zone, pag.size())
            self.window_dragger.end()
            return True

        if mode == "mouse":
            self._release_mouse_button()
        return True

    def reset(self) -> None:
        """Cancel any active drag and clear relative motion and gesture state."""
        self.cancel_drag()
        self.mapper.reset()
        self.gesture_engine.reset()
        self.last_action = GestureAction()

    def cancel_drag(self) -> None:
        self._ready_to_drag = False
        self._open_since_ms = None
        self._lost_since_ms = None
        self._slop_dx = 0.0
        self._slop_dy = 0.0
        mode = self._drag_mode
        self._drag_mode = None
        self._pending_snap_zone = None
        self.dragging = False
        if mode == "window":
            self.window_dragger.end()
        elif mode == "mouse":
            self._release_mouse_button()

    def _release_mouse_button(self) -> None:
        try:
            pag.mouseUp(button=pag.LEFT, _pause=False)
        except pag.FailSafeException:
            # A corner stops normal commands, but the held button still needs an up event.
            pag.platformModule._mouseUp(*pag.position(), pag.LEFT)
