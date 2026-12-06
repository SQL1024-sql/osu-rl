"""The student's view for OBS: a video stream to put in a corner of a recording or stream of test mode's plays.

    python -m testmode                         # serves it at http://127.0.0.1:8770/ (--obs-view 0: off)
    python -m testmode --obs-view-style input  # the frames the model actually got, sharp pixels, with its moves

OBS: Sources -> + -> Browser, URL http://127.0.0.1:8770/, width 640, height 480 (any 4:3 size; the picture scales
to it), and drag it into a corner. The page reconnects by itself, so it can stay in the scene between runs of test mode
(transparent while nothing streams); if it was added while test mode was not running, refresh it once (source
properties -> Refresh cache of current page). A Local file source does not work: OBS's browser will not let a file
page read the localhost stream.

Two styles:
  neuro (default)  the map drawn plain and blurred from the game state (the map, the gameplay time of each decision),
                   like the AI view in the corner of Neuro-sama's osu! streams: white solid circles, thin grey approach
                   circles, grey slider bodies, no cursor; PNG with the brightness as alpha, so the game shows through
                   its black. It shows where things are as the student plays, not the pixels it got.
  input            the newest frame the model decided on (160 x 120 grey, the cursor dot drawn in as the model gets
                   it), scaled up with sharp pixels, with a HUD: an arrow for its move, a ring when it clicks, K1/K2.
"""
import http.server
import os
import socketserver
import threading
import time

import cv2
import numpy as np

from vision import render as R
from vision.render import H, PX, W, X0, Y0

PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_view.html"), "rb").read()

ARROW = (255, 200, 0)    # BGR: the move
RING = (80, 80, 255)     # a click
KEY_ON = (80, 220, 80)
KEY_OFF = (70, 70, 70)
STALE = 0.25             # s without a decision -> the idle picture, if any (test mode has none: the last frame stays)


class NeuroRenderer(R.Renderer):
    """The map at a moment drawn plain, like the AI view in the corner of Neuro-sama's osu! streams: white solid circles,
    thin grey approach circles, grey slider bodies, objects fading in as grey, the cursor a grey dot. It is drawn from
    the game state (map, gameplay time, the student's cursor), not from the pixels the model got."""

    CIRCLE, APPROACH, BODY, EDGE, CURSOR, SPIN = 1.0, 0.45, 0.3, 0.55, 0.5, 0.45

    def hit_object(self, out, i, t):
        bm, r = self.bm, self.r
        start, end = bm.objects[i, 2], bm.ends[i]
        appear = start - self.preempt
        alpha = min(1.0, (t - appear) / self.fade)
        if t > end:
            alpha *= max(0.0, 1 - (t - end) / R.FADE_OUT)
        head = R.px(bm.objects[i, :2]).astype(np.int32)
        rad = int(r * PX * R.SUB * 0.9)
        slider = bm.kinds[i] == R.SLIDER

        def draw(layer, mask):
            if slider:
                path = self.paths[i]
                n = max(2, int(len(path) * min(1.0, (t - appear) / (self.preempt / 3))))
                body = np.zeros((H, W), np.float32)
                cv2.polylines(body, [path[:n]], False, 1.0, max(1, round(1.8 * r * PX)), cv2.LINE_AA, 4)
                layer[:] = np.maximum(layer, self.BODY * body)
                mask[:] = np.maximum(mask, body)
            c = head if t <= start or not slider else R.px(bm.sliders[i].ball(t)).astype(np.int32)
            cv2.circle(layer, tuple(c), rad, self.CIRCLE, -1, cv2.LINE_AA, 4)
            cv2.circle(mask, tuple(c), rad, 1.0, -1, cv2.LINE_AA, 4)
            if t < start:
                ar = int(rad * (1 + 2.5 * (start - t) / self.preempt))
                cv2.circle(layer, tuple(head), ar, self.APPROACH, 1, cv2.LINE_AA, 4)
                cv2.circle(mask, tuple(head), ar, 1.0, 1, cv2.LINE_AA, 4)

        self.blend(out, max(0.0, alpha), draw)

    def spinner(self, out, i, t):
        s = self.bm.spinners[i]
        alpha = min(1.0, max(0.0, (t - (s.start - 500)) / 500)) * (1 if t <= s.end else max(0.0, 1 - (t - s.end) / R.FADE_OUT))
        c = tuple(R.px((256, 192)).astype(np.int32))

        def draw(layer, mask):
            cv2.circle(layer, c, int(150 * PX * R.SUB), self.SPIN, 2, cv2.LINE_AA, 4)
            cv2.circle(mask, c, int(150 * PX * R.SUB), 1.0, 2, cv2.LINE_AA, 4)

        self.blend(out, alpha, draw)

    def view(self, t, cursor, size):
        """(H, W) map frame at t ms -> the blurred low-resolution look at size (w, h), uint8 grey. cursor (osu! px)
        is drawn as a grey dot; None: no cursor (the stream's corner shows only the map)."""
        f = self.frame(t).astype(np.float32) / 255
        if cursor is not None:
            c = tuple(R.px(cursor).astype(np.int32))
            cur = np.zeros((H, W), np.float32)
            cv2.circle(cur, c, int(self.r * PX * R.SUB * 0.45), 1.0, -1, cv2.LINE_AA, 4)
            f = f * (1 - cur) + self.CURSOR * cur
        low = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)  # 80 x 60, Neuro's input size
        big = cv2.resize(low, size, interpolation=cv2.INTER_CUBIC)
        k = (size[0] // 50) | 1
        big = cv2.GaussianBlur(big, (k, k), 0)
        return (np.clip(big, 0, 1) * 255).astype(np.uint8)


class View:
    """Serves the student's view as MJPEG. Call want() / put() from the play loop; everything else runs on its own threads.
    style "input": the frames the model got, sharp pixels, with a HUD of its move, clicks and keys; "neuro": the map drawn
    plain and blurred from the game state (NeuroRenderer; set_map() before each map, put() with the gameplay time),
    with no cursor unless show_cursor, as PNG with the brightness as alpha, so the game shows through its black."""

    def __init__(self, port=8770, scale=4, hud=True, fps=60, idle=None, host="127.0.0.1", style="input", show_cursor=False):
        self.scale, self.hud, self.dt = scale, hud, 1 / fps
        self.style, self.neuro, self.show_cursor = style, None, show_cursor
        self.mime = "image/png" if style == "neuro" else "image/jpeg"
        self.blank = False  # the last frame sent was the empty one (style "neuro" between maps)
        if style == "neuro":
            idle = None  # between maps: nothing (the page is transparent then)
        self.idle = idle            # () -> newest raw (H, W) uint8 frame, shown while the student is not deciding
        self.state, self.t_state, self.taken = None, 0.0, True
        self.last_fire = -1.0
        self.jpeg, self.seq = None, 0
        self.cond = threading.Condition()
        threading.Thread(target=self._render, daemon=True).start()
        view = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    self._send(200, "text/html; charset=utf-8", PAGE)
                elif path == "/frame.jpg":
                    with view.cond:
                        view.cond.wait_for(lambda: view.jpeg is not None, timeout=2)
                        data = view.jpeg
                    self._send(200, view.mime, data or b"")
                elif path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    seen = -1
                    try:
                        while True:
                            with view.cond:
                                view.cond.wait_for(lambda: view.seq != seen, timeout=2)
                                seen, data = view.seq, view.jpeg
                            if data is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: %s\r\nContent-Length: %d\r\n\r\n" % (view.mime.encode(), len(data)))
                            self.wfile.write(data)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.server = Server((host, port), Handler)
        self.url = f"http://{host}:{port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def want(self):
        """True when the last decision has been drawn, so the play loop copies a frame only as often as it is shown."""
        return self.taken

    def set_map(self, path):
        """The map about to be played (style "neuro" draws it)."""
        if self.style == "neuro":
            from core.beatmap import parse_osu
            self.neuro = NeuroRenderer(parse_osu(path))

    def put(self, frame, cursor, move, held, fire, game_ms=None):
        """frame (H, W) uint8: the newest model input frame; cursor in osu! px; move in [-1, 1] (x max speed); held (2,) bool;
        game_ms: the gameplay time of this decision (style "neuro")."""
        now = time.perf_counter()
        if fire:
            self.last_fire = now
        self.state = (frame, np.array(cursor, float), np.array(move, float), np.array(held, bool), game_ms)
        self.t_state, self.taken = now, False

    def _render(self):
        nxt = time.perf_counter()
        while True:
            now = time.perf_counter()
            img = None
            if self.state is not None and now - self.t_state < STALE:
                frame, cursor, move, held, game_ms = self.state
                if self.style == "neuro":
                    if self.neuro is not None and game_ms is not None and np.isfinite(game_ms):
                        t = game_ms + (now - self.t_state) * 1000  # between decisions the map moves on smoothly
                        grey = self.neuro.view(t, cursor if self.show_cursor else None, (W * self.scale, H * self.scale))
                        img = np.dstack([np.full_like(grey, 255)] * 3 + [grey])  # white, as opaque as it is bright
                else:
                    img = self.draw(frame, cursor, move, held, ring=now - self.last_fire < 0.12)
                self.taken = True
            elif self.idle is not None:
                try:
                    raw = self.idle()
                except Exception:
                    raw = None
                if raw is not None:
                    img = self.upscale(raw)
            elif self.style == "neuro" and not self.blank:
                # no map being played: one fully transparent frame, so the corner does not hold the map's last moment
                img = np.zeros((H * self.scale, W * self.scale, 4), np.uint8)
            if img is not None:
                self.blank = self.style == "neuro" and not img[..., 3].any()
                if img.shape[2] == 4:
                    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                else:
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok:
                    with self.cond:
                        self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                        self.cond.notify_all()
            nxt += self.dt
            wait = nxt - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                nxt = time.perf_counter()

    def upscale(self, frame):
        big = cv2.resize(frame, (W * self.scale, H * self.scale), interpolation=cv2.INTER_NEAREST)
        return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

    def draw(self, frame, cursor, move, held, ring=False):
        img = self.upscale(frame)
        if not self.hud:
            return img
        s = self.scale
        c = ((cursor[0] - X0) * PX * s, (cursor[1] - Y0) * PX * s)
        if np.hypot(*move) > 0.05:
            tip = (c[0] + move[0] * 18 * s, c[1] + move[1] * 18 * s)
            cv2.arrowedLine(img, tuple(map(round, c)), tuple(map(round, tip)), ARROW, max(1, s // 2), cv2.LINE_AA, tipLength=0.3)
        if ring:
            cv2.circle(img, tuple(map(round, c)), 6 * s, RING, max(1, s // 2), cv2.LINE_AA)
        bw, bh, pad = 9 * s, 6 * s, 2 * s
        for i, name in enumerate(("K1", "K2")):
            x = W * s - (2 - i) * (bw + pad)
            y = H * s - bh - pad
            on = bool(held[i])
            cv2.rectangle(img, (x, y), (x + bw, y + bh), KEY_ON if on else KEY_OFF, -1)
            cv2.putText(img, name, (x + s, y + bh - 2 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.09 * s, (0, 0, 0) if on else (200, 200, 200),
                        max(1, s // 3), cv2.LINE_AA)
        return img
