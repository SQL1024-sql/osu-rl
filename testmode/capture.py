"""The game's window and its picture: finding the osu-rl build's window (by the process id its bridge reports), where
lazer lays out the playfield in it, and Windows Graphics Capture of that one window (its own picture, also while other
windows cover it). Windows only.
"""
import ctypes
import time
from collections import deque
from ctypes import wintypes

import cv2
import numpy as np

import vision.student as S
from vision.render import H, PX, W, X0, Y0

user32 = ctypes.WinDLL("user32")
user32.GetForegroundWindow.restype = ctypes.c_void_p

FOV_SIDE = 96  # close-up side in pixels (for a model with a close-up branch, student.FOVEA)
FOV_SPAN = FOV_SIDE / S.FOVEA_PX  # osu! pixels it covers


def game_window(pid):
    """The visible window of process pid whose title starts with "osu!" (lazer adds the map's name while playing)."""
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(hwnd, _):
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(ctypes.c_void_p(hwnd), title, 256)
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(ctypes.c_void_p(hwnd)) and title.value.startswith("osu!"):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, None)
    if not found:
        raise RuntimeError(f"no game window for process {pid}")
    return found[0]


def pid_alive(pid):
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000 | 0x00100000, False, int(pid))  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT: still running
    finally:
        k32.CloseHandle(h)


class Playfield:
    """osu! pixels -> screen pixels, as lazer's OsuPlayfieldAdjustmentContainer lays the playfield out."""

    def __init__(self, hwnd):
        self.hwnd = hwnd
        r, p = (ctypes.c_long * 4)(), (ctypes.c_long * 2)()
        user32.GetClientRect(ctypes.c_void_p(hwnd), r)
        user32.ClientToScreen(ctypes.c_void_p(hwnd), p)
        w, h = r[2], r[3]
        box_h = min(0.8 * h, 0.8 * w * 3 / 4)  # 80% of the window, fitted to 4:3
        self.scale = box_h * 4 / 3 / 512
        self.x0 = p[0] + (w - box_h * 4 / 3) / 2
        self.y0 = p[1] + (h - box_h) / 2 + 8 * self.scale  # AlignWithStoryboard shifts it 8 osu! pixels down

    def __call__(self, x, y):
        return self.x0 + x * self.scale, self.y0 + y * self.scale

    def frame_box(self):
        """The screen region of the student's frame (W/PX x H/PX osu! px from X0, Y0)."""
        x0, y0 = self(X0, Y0)
        return {"left": round(x0), "top": round(y0), "width": round(W / PX * self.scale), "height": round(H / PX * self.scale)}


def fovea_crop(gray, cursor):
    """The close-up around the cursor from a full-resolution grey capture of the frame region: FOV_SIDE x FOV_SIDE
    uint8 centred on cursor (osu! px), black outside the capture. -> (crop, its top-left in osu! px)."""
    scale = gray.shape[1] / (W / PX)  # capture pixels per osu! pixel
    origin = np.asarray(cursor, np.float64) - FOV_SPAN / 2
    x0, y0 = int(round((origin[0] - X0) * scale)), int(round((origin[1] - Y0) * scale))
    side = max(2, int(round(FOV_SPAN * scale)))
    hh, ww = gray.shape
    out = np.zeros((side, side), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(ww, x0 + side), min(hh, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (FOV_SIDE, FOV_SIDE), interpolation=cv2.INTER_AREA), origin.astype(np.float32)


class WindowCapture:
    """Windows Graphics Capture of one window (the windows-capture package): a ring of (capture time, 160 x 120 grey
    frame of the playfield region[, close-up, its origin]). box: that region in screen pixels."""

    def __init__(self, hwnd, box, keep=64):
        from windows_capture import WindowsCapture
        r = (ctypes.c_long * 4)()
        user32.GetWindowRect(ctypes.c_void_p(hwnd), r)
        x, y = box["left"] - r[0], box["top"] - r[1]  # the frame is the window, from its top left corner
        self.crop = (y, y + box["height"], x, x + box["width"])
        self.box, self.ring, self.stop = box, deque(maxlen=keep), False
        self.cursor = None  # the student's cursor (osu! px): each frame keeps a close-up around it
        # a colour picture of the whole window for the page's game video: set want_color and the next frame leaves
        # (time, BGR at about 960 px wide) in color; nothing is copied while nobody asks
        self.want_color, self.color = False, None
        self._wgc = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=hwnd, minimum_update_interval=1)

        @self._wgc.event
        def on_frame_arrived(frame, control):
            t = time.perf_counter()
            if self.stop:
                control.stop()
                return
            if self.want_color:
                self.want_color = False
                buf = frame.frame_buffer
                k = max(1, buf.shape[1] // 960)
                self.color = (t, np.ascontiguousarray(buf[::k, ::k, :3]))
            y0, y1, x0, x1 = self.crop
            img = frame.frame_buffer[max(0, y0):y1, max(0, x0):x1]
            if img.shape[0] < 2 or img.shape[1] < 2:
                return
            full = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            g = cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA)
            self.ring.append((t, g, *(fovea_crop(full, self.cursor) if self.cursor is not None else (None, None))))

        @self._wgc.event
        def on_closed():
            self.stop = True

        self._control = None

    def start(self):
        self._control = self._wgc.start_free_threaded()

    def is_alive(self):
        return self._control is not None and not self.stop and not self._control.is_finished()

    def close(self, timeout=5.0):
        """Stop the capture thread and wait for it, before the window goes away: a capture left running on a window
        that was killed made the next start crash the process."""
        self.stop = True
        if self._control is None:
            return
        try:
            self._control.stop()
        except Exception:  # noqa: BLE001 - already stopped
            pass
        t0 = time.time()
        while not self._control.is_finished() and time.time() - t0 < timeout:
            time.sleep(0.05)

    def frames(self, times, fovea=False):
        """The latest frame captured at or before each time (oldest kept if none). fovea: also their close-ups and
        the close-ups' origins (osu! px) -> (frames, times[, crops, origins])"""
        ring = list(self.ring)
        ts = np.array([r[0] for r in ring])
        k = np.clip(np.searchsorted(ts, times, side="right") - 1, 0, len(ring) - 1)
        if not fovea:
            return np.stack([ring[i][1] for i in k]), ts[k]
        crops = [ring[i][2] if ring[i][2] is not None else np.zeros((FOV_SIDE, FOV_SIDE), np.uint8) for i in k]
        origins = [ring[i][3] if ring[i][3] is not None else np.zeros(2, np.float32) for i in k]
        return np.stack([ring[i][1] for i in k]), ts[k], np.stack(crops), np.stack(origins)

    def fps(self):
        ts = [r[0] for r in list(self.ring)]
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0
