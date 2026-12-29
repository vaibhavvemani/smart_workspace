import ctypes
import sys
from typing import Literal

try:
    import Quartz
except ImportError:
    Quartz = None

SnapZone = Literal["left", "right", "full"]
EDGE_SNAP_MARGIN_PX = 24
MACOS_MENU_BAR_HEIGHT_PX = 28


def detect_snap_zone(
    cursor_x: int,
    cursor_y: int,
    screen_size: tuple[int, int],
    *,
    margin_px: int = EDGE_SNAP_MARGIN_PX,
) -> SnapZone | None:
    """Return a screen-edge snap zone when dragging a window to the top, left, or right edge."""
    width, height = screen_size
    if width < 1 or height < 1:
        return None
    if cursor_y <= margin_px:
        return "full"
    if cursor_x <= margin_px:
        return "left"
    if cursor_x >= width - 1 - margin_px:
        return "right"
    return None


def snap_zone_frame(
    zone: SnapZone,
    screen_size: tuple[int, int],
    *,
    top_inset_px: int = MACOS_MENU_BAR_HEIGHT_PX,
) -> tuple[float, float, float, float]:
    """Return target (x, y, width, height) for a screen snap zone."""
    width, height = screen_size
    usable_y = float(top_inset_px)
    usable_h = float(max(height - top_inset_px, 1))
    half_w = float(width // 2)
    if zone == "left":
        return 0.0, usable_y, half_w, usable_h
    if zone == "right":
        return half_w, usable_y, float(width) - half_w, usable_h
    return 0.0, usable_y, float(width), usable_h

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_K_AX_ERROR_SUCCESS = 0
_K_AX_VALUE_CGPOINT_TYPE = 1
_K_AX_VALUE_CGSIZE_TYPE = 2
_MAX_PARENT_DEPTH = 16


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _MacOSAccessibility:
    """Thin ctypes wrapper around macOS ApplicationServices AXUIElement APIs."""

    def __init__(self) -> None:
        self._app = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        self._cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )

        # CoreFoundation helpers
        self._cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        self._cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        self._cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32,
        ]
        self._cf.CFStringGetCString.restype = ctypes.c_bool
        self._cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        self._cf.CFArrayGetCount.restype = ctypes.c_long
        self._cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        self._cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        self._cf.CFRetain.argtypes = [ctypes.c_void_p]
        self._cf.CFRetain.restype = ctypes.c_void_p
        self._cf.CFRelease.argtypes = [ctypes.c_void_p]
        self._cf.CFRelease.restype = None

        self.cf_boolean_true = ctypes.c_void_p.in_dll(self._cf, "kCFBooleanTrue").value

        # Accessibility helpers
        self._app.AXUIElementCreateSystemWide.argtypes = []
        self._app.AXUIElementCreateSystemWide.restype = ctypes.c_void_p
        self._app.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
        self._app.AXUIElementCreateApplication.restype = ctypes.c_void_p
        self._app.AXUIElementCopyElementAtPosition.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_void_p),
        ]
        self._app.AXUIElementCopyElementAtPosition.restype = ctypes.c_int32
        self._app.AXUIElementCopyAttributeValue.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        self._app.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
        self._app.AXUIElementSetAttributeValue.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._app.AXUIElementSetAttributeValue.restype = ctypes.c_int32
        self._app.AXUIElementIsAttributeSettable.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool),
        ]
        self._app.AXUIElementIsAttributeSettable.restype = ctypes.c_int32
        self._app.AXUIElementPerformAction.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._app.AXUIElementPerformAction.restype = ctypes.c_int32
        self._app.AXUIElementGetPid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        self._app.AXUIElementGetPid.restype = ctypes.c_int32
        self._app.AXValueGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        self._app.AXValueGetValue.restype = ctypes.c_bool
        self._app.AXValueCreate.argtypes = [ctypes.c_int32, ctypes.c_void_p]
        self._app.AXValueCreate.restype = ctypes.c_void_p

        # Intern commonly used CFString attribute/action keys once.
        self._strings: dict[str, int] = {}
        self.system_wide = self._app.AXUIElementCreateSystemWide()

    def cfstr(self, text: str) -> int:
        cached = self._strings.get(text)
        if cached is None:
            cached = self._cf.CFStringCreateWithCString(None, text.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)
            self._strings[text] = cached
        return cached

    def retain(self, ref: int) -> int:
        return self._cf.CFRetain(ref)

    def release(self, ref: int | None) -> None:
        if ref:
            self._cf.CFRelease(ref)

    def copy_attr(self, elem: int, attr_name: str) -> int | None:
        out = ctypes.c_void_p()
        err = self._app.AXUIElementCopyAttributeValue(elem, self.cfstr(attr_name), ctypes.byref(out))
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return None
        return out.value

    def get_role(self, elem: int) -> str | None:
        role_ref = self.copy_attr(elem, "AXRole")
        if not role_ref:
            return None
        try:
            buf = ctypes.create_string_buffer(128)
            if self._cf.CFStringGetCString(role_ref, buf, len(buf), _K_CF_STRING_ENCODING_UTF8):
                return buf.value.decode("utf-8", errors="ignore")
            return None
        finally:
            self.release(role_ref)

    def is_position_settable(self, window: int) -> bool:
        settable = ctypes.c_bool(False)
        err = self._app.AXUIElementIsAttributeSettable(
            window, self.cfstr("AXPosition"), ctypes.byref(settable)
        )
        return err == _K_AX_ERROR_SUCCESS and bool(settable.value)

    def get_position(self, window: int) -> tuple[float, float] | None:
        val = self.copy_attr(window, "AXPosition")
        if not val:
            return None
        try:
            pt = _CGPoint()
            if self._app.AXValueGetValue(val, _K_AX_VALUE_CGPOINT_TYPE, ctypes.byref(pt)):
                return float(pt.x), float(pt.y)
            return None
        finally:
            self.release(val)

    def get_size(self, window: int) -> tuple[float, float] | None:
        val = self.copy_attr(window, "AXSize")
        if not val:
            return None
        try:
            sz = _CGSize()
            if self._app.AXValueGetValue(val, _K_AX_VALUE_CGSIZE_TYPE, ctypes.byref(sz)):
                return float(sz.width), float(sz.height)
            return None
        finally:
            self.release(val)

    def set_position(self, window: int, x: float, y: float) -> bool:
        pt = _CGPoint(x=float(x), y=float(y))
        val = self._app.AXValueCreate(_K_AX_VALUE_CGPOINT_TYPE, ctypes.byref(pt))
        if not val:
            return False
        try:
            err = self._app.AXUIElementSetAttributeValue(window, self.cfstr("AXPosition"), val)
            return err == _K_AX_ERROR_SUCCESS
        finally:
            self.release(val)

    def set_size(self, window: int, width: float, height: float) -> bool:
        sz = _CGSize(width=float(width), height=float(height))
        val = self._app.AXValueCreate(_K_AX_VALUE_CGSIZE_TYPE, ctypes.byref(sz))
        if not val:
            return False
        try:
            err = self._app.AXUIElementSetAttributeValue(window, self.cfstr("AXSize"), val)
            return err == _K_AX_ERROR_SUCCESS
        finally:
            self.release(val)

    def raise_window(self, window: int) -> None:
        self._app.AXUIElementPerformAction(window, self.cfstr("AXRaise"))
        pid = ctypes.c_int32(0)
        if self._app.AXUIElementGetPid(window, ctypes.byref(pid)) == _K_AX_ERROR_SUCCESS and pid.value > 0:
            app_ref = self._app.AXUIElementCreateApplication(pid.value)
            if app_ref:
                try:
                    self._app.AXUIElementSetAttributeValue(
                        app_ref, self.cfstr("AXFrontmost"), self.cf_boolean_true
                    )
                finally:
                    self.release(app_ref)

    def find_window_at(self, x: float, y: float) -> int | None:
        window = self._find_window_via_hit_test(x, y)
        if window is not None:
            return window
        return self._find_window_via_window_list(x, y)

    def _find_window_via_hit_test(self, x: float, y: float) -> int | None:
        if not self.system_wide:
            return None
        elem_out = ctypes.c_void_p()
        err = self._app.AXUIElementCopyElementAtPosition(
            self.system_wide, ctypes.c_float(x), ctypes.c_float(y), ctypes.byref(elem_out)
        )
        if err != _K_AX_ERROR_SUCCESS or not elem_out.value:
            return None

        elem = elem_out.value
        try:
            if self.get_role(elem) == "AXWindow" and self.is_position_settable(elem):
                return self.retain(elem)

            win = self.copy_attr(elem, "AXWindow")
            if win:
                if self.is_position_settable(win):
                    return win
                self.release(win)

            curr = self.retain(elem)
            for _ in range(_MAX_PARENT_DEPTH):
                parent = self.copy_attr(curr, "AXParent")
                self.release(curr)
                if not parent:
                    return None
                if self.get_role(parent) == "AXWindow" and self.is_position_settable(parent):
                    return parent
                curr = parent
            self.release(curr)
            return None
        finally:
            self.release(elem)

    def _find_window_via_window_list(self, x: float, y: float) -> int | None:
        if Quartz is None:
            return None
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        if not windows:
            return None

        for info in windows:
            if info.get("kCGWindowLayer", 0) != 0:
                continue
            bounds = info.get("kCGWindowBounds")
            pid = info.get("kCGWindowOwnerPID")
            if not bounds or not pid:
                continue
            bx, by = float(bounds.get("X", 0)), float(bounds.get("Y", 0))
            bw, bh = float(bounds.get("Width", 0)), float(bounds.get("Height", 0))
            if not (bx <= x <= bx + bw and by <= y <= by + bh):
                continue

            app_ref = self._app.AXUIElementCreateApplication(int(pid))
            if not app_ref:
                continue
            try:
                arr = self.copy_attr(app_ref, "AXWindows")
                if not arr:
                    continue
                try:
                    count = self._cf.CFArrayGetCount(arr)
                    for idx in range(count):
                        win = self._cf.CFArrayGetValueAtIndex(arr, idx)
                        if not win or not self.is_position_settable(win):
                            continue
                        pos = self.get_position(win)
                        size = self.get_size(win)
                        if pos is None or size is None:
                            continue
                        if (
                            abs(pos[0] - bx) <= 4.0
                            and abs(pos[1] - by) <= 4.0
                            and abs(size[0] - bw) <= 4.0
                            and abs(size[1] - bh) <= 4.0
                        ):
                            return self.retain(win)
                finally:
                    self.release(arr)
            finally:
                self.release(app_ref)
        return None


class WindowDragger:
    """Move any macOS application window from anywhere inside its bounds."""

    def __init__(self) -> None:
        self._ax: _MacOSAccessibility | None = None
        if sys.platform == "darwin":
            try:
                self._ax = _MacOSAccessibility()
            except OSError:
                self._ax = None
        self._active_window: int | None = None
        self._window_x = 0.0
        self._window_y = 0.0

    @property
    def active(self) -> bool:
        return self._active_window is not None

    def begin(self, cursor_x: float, cursor_y: float) -> bool:
        """Grab the movable window under (cursor_x, cursor_y). Returns True if acquired."""
        self.end()
        if self._ax is None:
            return False

        window = self._ax.find_window_at(cursor_x, cursor_y)
        if not window:
            return False

        pos = self._ax.get_position(window)
        if pos is None:
            self._ax.release(window)
            return False

        self._ax.raise_window(window)
        self._active_window = window
        self._window_x, self._window_y = pos
        return True

    def move_by(self, dx: float, dy: float) -> bool:
        """Translate the grabbed window by (dx, dy) screen points."""
        if self._ax is None or self._active_window is None:
            return False
        if dx == 0 and dy == 0:
            return True

        next_x = self._window_x + dx
        next_y = self._window_y + dy
        if not self._ax.set_position(self._active_window, next_x, next_y):
            return False
        self._window_x = next_x
        self._window_y = next_y
        return True

    def snap_to_zone(
        self,
        zone: SnapZone,
        screen_size: tuple[int, int],
        *,
        top_inset_px: int = MACOS_MENU_BAR_HEIGHT_PX,
    ) -> bool:
        """Resize and position the grabbed window to fill a left, right, or full snap zone."""
        if self._ax is None or self._active_window is None:
            return False
        x, y, width, height = snap_zone_frame(zone, screen_size, top_inset_px=top_inset_px)
        # Apply position -> size -> position so macOS apps that clamp against old size align cleanly.
        pos_ok = self._ax.set_position(self._active_window, x, y)
        size_ok = self._ax.set_size(self._active_window, width, height)
        self._ax.set_position(self._active_window, x, y)
        if pos_ok or size_ok:
            self._window_x, self._window_y = x, y
            return True
        return False

    def end(self) -> None:
        """Release the currently grabbed window handle."""
        if self._ax is not None and self._active_window is not None:
            self._ax.release(self._active_window)
        self._active_window = None
