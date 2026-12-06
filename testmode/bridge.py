"""The connection to the osu-rl build of osu!lazer (lazer/bridge/) over its local bridge: start a map with mods, read
the gameplay clock exactly (the game sends (QPC seconds, gameplay ms) pairs taken in the same update, and QPC is
time.perf_counter's clock), send the student's input, and get every judgement plus the game's own record of the play.

    python -m testmode.bridge launch      # start the build (its own data folder, %APPDATA%/osu-rl)
    python -m testmode.bridge status

The build only starts a bridge play while it is logged out, and a bridge play never takes a score token: nothing
reaches any osu! server.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import zipfile
from collections import deque

import numpy as np

# several copies can run at once: copy N (OSU_RL_INSTANCE, 0 = the first) has its own port and data folder
INSTANCE = int(os.environ.get("OSU_RL_INSTANCE") or 0)
PORT = 24051 + INSTANCE
# the build: OSU_RL_FORK_EXE, else a Release build of a ppy/osu clone next to this repository (../ppy-osu)
EXE = os.environ.get("OSU_RL_FORK_EXE") or os.path.join("..", "ppy-osu", "osu.Desktop", "bin", "Release", "net10.0", "osu!.exe")
DATA = os.path.join(os.environ.get("APPDATA", ""), "osu-rl" + (f"-{INSTANCE}" if INSTANCE else ""))

# the screen the student learnt on (docs/SIMULATOR.md): a black background, nothing but the hit objects. Set on every
# start, so a fresh data folder gets them too (with a grey background the student does not click at all)
GAMEPLAY_SETTINGS = {
    "ShowFirstRunSetup": "False", "DimLevel": "1.0", "BlurLevel": "1.0", "LightenDuringBreaks": "False",
    "ShowStoryboard": "False", "HitLighting": "False", "BeatmapSkins": "False", "BeatmapColours": "False",
    "GameplayLeaderboard": "False", "ShowHealthDisplayWhenCantFail": "False", "StarFountains": "False",
}


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


class BridgeInput:
    """The student's keys and cursor over the bridge: positions in osu! px, straight into the play. On a step where a
    key goes down, the press is sent where the cursor was and the move after it (the game applies them in that order),
    as the simulator judges a step."""

    def __init__(self, clock):
        self.clock, self.buttons, self.at = clock, 0, None

    def send(self, x, y, buttons):
        if buttons & ~self.buttons and self.at is not None:
            self.clock.send_input(*self.at, buttons)
        self.clock.send_input(x, y, buttons)
        self.buttons, self.at = buttons, (x, y)

    def release(self):
        if self.at is not None and self.buttons:
            try:
                self.clock.send_input(*self.at, 0)
            except OSError:
                pass
        self.buttons = 0


class BridgeClock(threading.Thread):
    """The connection to the game. call() sends a command and waits for its reply; events update state, the clock
    model (wall = icept + game_s, from the last samples), judgements and, when a play ends, done and done_event."""

    def __init__(self, port=PORT, connect_timeout=60):
        super().__init__(daemon=True)
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                if time.time() - t0 > connect_timeout:
                    raise ConnectionError(f"no osu-rl bridge on 127.0.0.1:{port}") from None
                time.sleep(0.5)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.file = self.sock.makefile("rb")
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.replies, self.reply_ready = {}, threading.Condition()
        self.state, self.map_md5, self.done, self.error = None, None, None, None
        self.expect_out = None
        self.done_event = threading.Event()
        self.samples = deque(maxlen=64)  # (qpc s, gameplay ms)
        self.judgements = []
        self.start()

    @property
    def model(self):
        """(wall clock at gameplay time 0, rate) from the last clock samples, or None before the play runs."""
        if not self.samples:
            return None
        s = np.array(self.samples)
        return float(np.median(s[:, 0] - s[:, 1] / 1000)), 1.0

    @property
    def playing(self):
        return self.state == "playing"

    @property
    def connected(self):
        """False once the game closed the connection (it quit or crashed)."""
        return self.is_alive()

    def call(self, timeout=60, **cmd):
        cmd["id"] = i = next(self.ids)
        with self.lock:
            self.sock.sendall((json.dumps(cmd) + "\n").encode())
        with self.reply_ready:
            if not self.reply_ready.wait_for(lambda: i in self.replies, timeout):
                raise TimeoutError(f"no reply to {cmd['cmd']} in {timeout} s")
            return self.replies.pop(i)

    def send_input(self, x, y, buttons):
        """The cursor at (x, y) osu! px with these buttons held (bit 0: K1, bit 1: K2), for a play started with
        input="bridge". No reply; the game applies them in the order sent."""
        line = '{"cmd":"input","x":%.2f,"y":%.2f,"b":%d}\n' % (x, y, buttons)
        with self.lock:
            self.sock.sendall(line.encode())

    def play(self, osu_path, mods=("NF",), out=None, input=None):
        """Start a map; returns once the game took the command (the play itself starts after loading)."""
        self.map_md5 = md5_of(osu_path)
        self.done, self.judgements = None, []
        self.done_event.clear()
        self.samples.clear()
        # a play the game was still in (abandoned when this one starts) reports its end after this command: only the
        # end of the play writing to this out counts
        self.expect_out = os.path.normcase(os.path.abspath(out)) if out else None
        cmd = dict(cmd="play", md5=self.map_md5, mods=list(mods), out=os.path.abspath(out) if out else None)
        if input:
            cmd["input"] = input
        r = self.call(**cmd)
        if not r.get("ok"):
            raise RuntimeError(f"play {osu_path}: {r.get('error')}")
        return r

    def import_files(self, *paths):
        """lazer deletes what it imports: it gets copies. -> the game's reply"""
        tmp = tempfile.mkdtemp(prefix="osu_rl_import_")
        copies = []
        for p in paths:
            copies.append(os.path.join(tmp, os.path.basename(p)))
            shutil.copy(p, copies[-1])
        r = self.call(cmd="import", paths=copies, timeout=300)
        time.sleep(2)
        return r

    def import_osu(self, path):
        """A bare .osu, zipped into a set of its own (no music)."""
        tmp = tempfile.mkdtemp(prefix="osu_rl_import_")
        osz = os.path.join(tmp, os.path.basename(path)[:-4] + ".osz")
        with zipfile.ZipFile(osz, "w") as z:
            z.write(path, os.path.basename(path))
        return self.import_files(osz)

    def run(self):
        for line in self.file:
            m = json.loads(line)
            ev = m.get("ev")
            if ev is None:
                with self.reply_ready:
                    self.replies[m.get("id")] = m
                    self.reply_ready.notify_all()
            elif ev == "clock":
                self.samples.append((m["qpc"], m["t"]))
            elif ev == "state":
                self.state = m["state"]
            elif ev == "judge":
                self.judgements.append(m)
            elif ev == "done":
                if self.expect_out and os.path.normcase(m.get("file") or "") != self.expect_out:
                    continue  # the end of an earlier play
                self.state, self.done = "done", m
                self.done_event.set()
            elif ev == "error":
                self.error = m["error"]
        self.state = None


def ini_defaults(path, values):
    """Sets these keys in a lazer .ini (key = value lines), adding the file or the keys if missing."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else []
    keys = {l.split("=", 1)[0].strip(): i for i, l in enumerate(lines) if "=" in l}
    for k, v in values.items():
        if k in keys:
            lines[keys[k]] = f"{k} = {v}"
        else:
            lines.append(f"{k} = {v}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def skin_name(osk):
    """The name lazer lists an .osk under: its skin.ini's Name (else the file name)."""
    with zipfile.ZipFile(osk) as z:
        ini = next((n for n in z.namelist() if n.lower() == "skin.ini"), None)
        text = z.read(ini).decode("utf-8-sig", "replace") if ini else ""
    m = re.search(r"^\s*Name\s*:\s*(.+?)\s*$", text, re.M | re.I)
    return m.group(1) if m else os.path.splitext(os.path.basename(osk))[0]


def launch(port=PORT):
    """Start the build with its bridge on. Its data folder is its own: nothing (no login) is taken from an installed
    osu!lazer, and the display and gameplay settings the student needs are set on every start."""
    if not os.path.exists(EXE):
        raise SystemExit(f"{EXE} is missing: build the osu-rl lazer (lazer/bridge/README.md) or set OSU_RL_FORK_EXE")
    os.makedirs(DATA, exist_ok=True)
    ini_defaults(os.path.join(DATA, "game.ini"), GAMEPLAY_SETTINGS)
    # borderless stays up (and captured) when another window is in front; fullscreen minimizes itself
    ini_defaults(os.path.join(DATA, "framework.ini"), {"WindowMode": "Borderless", "MinimiseOnFocusLossInFullscreen": "False"})
    env = dict(os.environ, OSU_RL_BRIDGE=str(port), OSU_RL_INSTANCE=str(INSTANCE))
    subprocess.Popen([os.path.abspath(EXE)], cwd=os.path.dirname(os.path.abspath(EXE)), env=env,
                     creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["launch", "status", "menu"])
    p.add_argument("--port", type=int, default=PORT)
    a = p.parse_args()
    if a.cmd == "launch":
        launch(a.port)
        BridgeClock(a.port, connect_timeout=180)
        print(f"the game is up, bridge on 127.0.0.1:{a.port}; data in {DATA}")
        return
    b = BridgeClock(a.port, connect_timeout=3)
    print(b.call(cmd=a.cmd))


if __name__ == "__main__":
    main()
