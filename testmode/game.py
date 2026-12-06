"""One map at a time in the osu-rl build: the connection (starting the game if it is not running), its setup for the
student, and a play from start to end with the game's own record of it.
"""
import ctypes
import os
import time

import numpy as np

import vision.student as S
from testmode.bridge import BridgeClock, launch, md5_of, skin_name
from testmode.capture import pid_alive
from testmode.player import VisionPlayer


class _MemCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def private_mb(pid):
    """A process's private memory in MB, or None if it cannot be read."""
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.OpenProcess.restype = ctypes.c_void_p
    h = k32.OpenProcess(0x1000 | 0x0010, False, int(pid))
    if not h:
        return None
    try:
        c = _MemCounters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(ctypes.c_void_p(h), ctypes.byref(c), c.cb):
            return None
        return round(c.PrivateUsage / 2 ** 20)
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


def keep_awake(on=True):
    """Keeps Windows from sleeping or turning the display off (the window capture slows down without a display)."""
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0))


class Game:
    """The game and the student playing it, kept between maps. say: where progress messages go."""

    def __init__(self, ckpt, out, skin=None, min_fps=50, restart_mb=6000, say=print, **player):
        self.out, self.skin, self.min_fps, self.restart_mb, self.say = out, skin, min_fps, restart_mb, say
        os.makedirs(out, exist_ok=True)
        self.clock, self.pid = None, None
        self.player = VisionPlayer(ckpt, **player)
        self.stop = None  # () -> True gives up the map being played

    # ------------------------------------------------------------- the game
    def status(self):
        return self.clock.call(cmd="status", timeout=10) or {}

    def connect(self):
        """A live connection to the game, starting it (again) if needed, set up for the student."""
        if self.clock is not None and self.clock.connected:
            return
        try:
            self.clock = BridgeClock(connect_timeout=3)
        except ConnectionError:
            self.say("the game is not running: starting it")
            launch()
            self.clock = BridgeClock(connect_timeout=180)
            time.sleep(10)  # the intro
        st = self.status()
        self.pid = st.get("pid")
        self.say(f"connected to the game (process {self.pid}, {st.get('online')})")
        # a borderless window (stays up and captured behind other windows), no HUD, no menu cursor following the mouse,
        # and no beatmap background: the student learnt on black. The skin, if one was given: the student needs one
        # that looks like the simulator's (docs/SIMULATOR.md)
        setup = dict(cmd="setup", window="borderless", hud=False, background=False, cursor=False)
        if self.skin:
            setup["skin"] = skin_name(self.skin)
        r = self.clock.call(**setup)
        if not r.get("ok") and "no skin" in str(r.get("error")):  # a fresh data folder: import it once
            self.say(f"importing the skin {os.path.basename(self.skin)}: {self.clock.import_files(self.skin)}")
            r = self.clock.call(**setup)
        if not r.get("ok"):
            self.say(f"setup failed: {r.get('error')}")

    def problem(self):
        """Why the game may not play now, or None. A bridge play only runs logged out (the game refuses it otherwise);
        nor while the game is in multiplayer or in a play somebody started by hand."""
        st = self.status()
        screen = st.get("screen") or ""
        if st.get("online") != "Offline":
            return f"the game is logged in ({st.get('online')}): log out in the game (test plays stay offline)"
        if screen.startswith(("Multiplayer", "MultiSpectator", "Playlists")):
            return "the game is in multiplayer"
        if not screen.startswith("OsuRL") and screen.endswith(("Player", "PlayerLoader")):
            return f"a play started by hand is on ({screen})"
        return None

    def restart(self):
        """Closes the game (between maps): the next connect starts it afresh."""
        self.player.release_capture()  # before the window goes away
        pid = self.pid
        if pid:
            os.kill(pid, 9)
            t0 = time.time()  # gone before reconnecting: a dying game still took the connection, then never answered
            while time.time() - t0 < 20 and pid_alive(pid):
                time.sleep(0.2)
        self.clock, self.pid = None, None

    # ------------------------------------------------------------- one map
    def play(self, path, mods):
        """Plays one map to its end. -> a row: accuracy, statistics, capture and step speed, the game's record of the
        play (lazer: its judgements, cursor and clock) and the student's step log (out)."""
        name = os.path.basename(path)[:-4]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = os.path.join(self.out, f"{stamp}-{name[:40]}.npz")
        lazer_out = out[:-4] + "-lazer.json"
        row = dict(time=stamp, map=path, md5=md5_of(path), model=self.player.ckpt, out=out)
        self.connect()
        self.player.attach(self.pid)
        time.sleep(0.5)
        fps = self.player.cap.fps()
        for _ in range(3):  # just after the game started or the capture restarted it can be briefly slow
            if fps >= self.min_fps:
                break
            time.sleep(2)
            fps = self.player.cap.fps()
        row["capture_fps"] = round(fps, 1)
        if fps < self.min_fps:
            row["error"] = f"capture at {fps:.0f} fps (< {self.min_fps}): is the display off?"
            return row

        try:
            self.clock.play(path, mods, lazer_out, "bridge")
        except RuntimeError as e:
            if "no beatmap" not in str(e):
                raise
            self.say(f"importing {os.path.basename(path)}: {self.clock.import_osu(path)}")
            self.clock.play(path, mods, lazer_out, "bridge")
        sc = S.scene(path)
        length = (sc.end.max() - min(0, sc.start.min())) / 1000
        self.say(f"playing {name} ({length:.0f} s)")
        if self.player.obs_view is not None:
            self.player.obs_view.set_map(path)
        result = self.player.play(self.clock, start_timeout=60, max_seconds=length + 30, stop=self.stop)
        if result is None:
            row["error"] = "the map did not start within 60 s"
            self.clock.call(cmd="menu")
            return row
        stopped = result["stopped"]
        if not stopped:
            self.clock.done_event.wait(15)  # the game writes its record when the results come up
        done = self.clock.done
        if stopped or result["timed_out"] or not done or done.get("quit"):
            self.clock.call(cmd="menu")  # leave the paused or stuck play
            self.clock.done_event.wait(10)
            done = self.clock.done
        arr = result["log"]
        if len(arr):
            self.player.save(result, out, row["md5"], {"lazer": done["file"]} if done and done.get("file") else None)
            w = arr[:, 0]
            row.update(step_hz=round(len(w) / max(1e-9, w[-1] - w[0]), 1), frame_age_ms=round(float(np.median(arr[:, 10])), 1),
                       clicks=int(arr[:, 8].sum()))
        if done:
            row.update(accuracy=done["accuracy"], statistics=done["statistics"], quit=done.get("quit"), lazer=done.get("file"))
        row["game_mb"] = private_mb(self.pid) if self.pid else None
        if stopped or result["timed_out"] or (done and done.get("quit")):
            row["accuracy"] = None  # an interrupted play is not a score
            row["error"] = "skipped" if stopped else "timed out" if result["timed_out"] else "quit"
            row["skipped"] = bool(stopped)
        return row

    def housekeeping(self, row):
        """Between maps: start the game afresh when its memory grew past restart_mb (a leak would end a long run)."""
        mb = row.get("game_mb")
        if mb and self.restart_mb and mb > self.restart_mb and self.clock is not None:
            self.say(f"the game uses {mb} MB (> {self.restart_mb}): restarting it")
            self.restart()
