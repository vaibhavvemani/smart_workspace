import sys

import pyautogui as pag

from smart_workspace.cursor_mapping import CAMERA_BOX, map_to_screen
from smart_workspace.gestures import Signal, threshold_signal


def move_cursor(fingertip: tuple[float, float], *, dragging: bool = False) -> bool:
    """Move the pointer on the primary display and report whether control can continue."""
    width, height = pag.size()
    if width < 3 or height < 3:
        print("Desktop cursor needs an active display.", file=sys.stderr)
        return False

    # Leave the outermost pixels reachable by the physical mouse for the fail-safe.
    x, y = map_to_screen(fingertip, CAMERA_BOX, (width - 2, height - 2))
    try:
        if dragging:
            pag.dragTo(x + 1, y + 1, button=pag.LEFT, mouseDownUp=False, _pause=False)
        else:
            pag.moveTo(x + 1, y + 1, _pause=False)
    except pag.FailSafeException:
        print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
        return False
    return True


class DesktopCursor:
    def __init__(self) -> None:
        self.dragging = False
        self._ready_to_drag = False

    def update(
        self, fingertip: tuple[float, float] | None, pinch_ratio: float | None
    ) -> bool:
        return self.update_signal(fingertip, threshold_signal(pinch_ratio))

    def update_signal(self, fingertip: tuple[float, float] | None, signal: Signal) -> bool:
        """Handle one camera frame and report whether desktop control can continue."""
        if fingertip is None:
            self.cancel_drag()
            return True

        if signal is None:
            self.cancel_drag()
        elif signal == "open":
            self._release_button()
            self._ready_to_drag = True
        elif self._ready_to_drag and signal == "close":
            self._ready_to_drag = False
            self.dragging = True
            try:
                # Grab at the position already aimed at before the fingers close.
                pag.mouseDown(button=pag.LEFT, _pause=False)
            except pag.FailSafeException:
                self.dragging = False
                print("Desktop cursor stopped by the PyAutoGUI fail-safe.", file=sys.stderr)
                return False
            return True

        if move_cursor(fingertip, dragging=self.dragging):
            return True
        self.cancel_drag()
        return False

    def cancel_drag(self) -> None:
        self._ready_to_drag = False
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


def minimize_window():
    """
    Minimizes the currently active window using the Command + M keyboard shortcut.
    """
    pag.hotkey('cmd', 'M')

def maximize_window():
    """
    Maximizes the currently active window using the Command + Control + F keyboard shortcut.
    """
    pag.hotkey('cmd', 'ctrl', 'f')

