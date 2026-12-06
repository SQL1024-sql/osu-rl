"""The vision student playing the osu-rl build of lazer from its window's picture alone: every 1/120 s it takes the
newest frames of the playfield (160 x 120 grey, as the simulator renders them for training), the cursor drawn where it
is, and decides the next move and keys, which go to the game over the bridge. Nothing is read from the game but its
picture; the bridge's clock only says when the map is being played, so the student is idle in menus.
"""
import os
import time
from collections import deque

import numpy as np
import torch

import vision.student as S
from state.env import CURSOR_MARGIN, CURSOR_MAX, MAX_CURSOR_SPEED
from testmode.bridge import BridgeInput
from testmode.capture import FOV_SIDE, Playfield, WindowCapture, game_window
from vision.gpu_render import draw_dots
from vision.render import H, PX, W

COLS = "wall game x y mx my click hold fire buttons lat newest".split()
# how the student's outputs become keys in the game. click_th: the click logit's peaks above it are clicks; min_hold:
# steps a clicked key stays held; hold_th: the hold logit under which a held key is let go; hold_press: a key goes down
# when none is and the hold logit is over it (spinners right after a slider); smooth: the move averaged with the last
PLAYER = dict(click_th=-0.75, min_hold=5, hold_th=-1.5, hold_press=8.0, smooth=0.5)


class FastStep:
    """A step's GPU work (frames uint8 -> [0, 1], the cursor dots drawn in, the model in bf16, the when head's softmax)
    captured as one CUDA graph: a few small copies in, one replay, one copy out. Built again whenever the weights change
    (it holds its own bf16 copy of them). A slow step moves the cursor slower: each step moves it m * speed * DT."""

    def __init__(self, model, dev):
        import copy
        self.nf, self.fov = S.N_FRAMES, model.fovea is not None
        self.model = copy.deepcopy(model).to(torch.bfloat16).eval()
        nf = self.nf
        self.img_u8 = torch.zeros(nf, H, W, dtype=torch.uint8, device=dev)
        self.crop_u8 = torch.zeros(nf, FOV_SIDE, FOV_SIDE, dtype=torch.uint8, device=dev)
        self.nfl = nf * 3 + nf * 3 + nf * 2 + S.AUX  # dots, close-up dots, close-up origins, aux: one copy
        self.fl = torch.zeros(self.nfl, device=dev)
        self.host = torch.zeros(self.nfl).pin_memory()
        self.out = None
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._body()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                self._body()
        torch.cuda.synchronize()

    def _body(self):
        nf, m = self.nf, self.model
        d, db = self.fl[:nf * 3].view(nf, 3), self.fl[nf * 3:nf * 6].view(nf, 3)
        org, aux = self.fl[nf * 6:nf * 8].view(nf, 2), self.fl[nf * 8:].view(1, S.AUX)
        img = draw_dots(self.img_u8.float().div(255), d).view(1, nf, H, W)
        crop = None
        if self.fov:
            crop = draw_dots(self.crop_u8.float().div(255), db, org, S.FOVEA_PX).view(1, nf, FOV_SIDE, FOV_SIDE)
        mv, kl = S.apply_model(m, img.to(torch.bfloat16), None if crop is None else crop.to(torch.bfloat16), aux.to(torch.bfloat16))
        parts = [mv.float()[0], kl.float()[0]]
        if m.when is not None:
            parts.append(torch.softmax(m.when(m.last_h).float(), 1)[0])
        self.img = img  # the newest input frame (the page's student view)
        self.out = torch.cat(parts)

    def __call__(self, imgs, dots, crops=None, dots_crop=None, origins=None, aux=None):
        """numpy in -> (move (2,), (click, hold) logits (2,), when-head probabilities or None)."""
        nf = self.nf
        self.img_u8.copy_(torch.from_numpy(np.ascontiguousarray(imgs)).view(nf, H, W))
        if self.fov:
            self.crop_u8.copy_(torch.from_numpy(np.ascontiguousarray(crops)).view(nf, FOV_SIDE, FOV_SIDE))
        h = self.host.numpy()
        h[:nf * 3] = dots.ravel()
        if self.fov:
            h[nf * 3:nf * 6] = dots_crop.ravel()
            h[nf * 6:nf * 8] = origins.ravel()
        h[nf * 8:] = aux.ravel()
        self.fl.copy_(self.host, non_blocking=True)
        self.graph.replay()
        o = self.out.cpu().numpy()
        return o[:2], o[2:4], (o[4:] if len(o) > 4 else None)


class VisionPlayer:
    """The student with its model and window capture, kept between maps. attach() finds the game's playfield and starts
    capturing it; play() plays one map, from when the clock says it started to when it says it ended."""

    def __init__(self, ckpt, click_th, min_hold, hold_th, hold_press=None, smooth=None):
        S.CLICK_TH, S.MIN_HOLD = click_th, min_hold
        self.click_th, self.min_hold, self.hold_th, self.hold_press, self.smooth = click_th, min_hold, hold_th, hold_press, smooth
        self._cur = np.array([256.0, 192.0])  # where the student left the cursor (there is no OS cursor in play)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = S.make_model(ckpt, self.dev)  # with a close-up branch if the checkpoint has one
        self.ckpt = ckpt
        # osu! px added to where the cursor is sent (the student keeps its own idea of where it is): a checkpoint's own
        # <ckpt>.aim.json if it has one, else none
        self.aim_offset = S.aim_offset_of(ckpt)
        self._warm_up()
        self.field = self.cap = self.box = None
        # the page's student view: set want_view and the next step leaves (input frame, cursor, keys held, click) here
        self.want_view, self.view = False, None
        self.obs_view = None  # testmode.obs_view.View: the student's view for OBS, fed every step it wants one

    def _warm_up(self):
        with torch.no_grad(), S.autocast(self.dev):  # the first CUDA calls are slow
            S.apply_model(self.model, torch.zeros(1, S.N_FRAMES, H, W, device=self.dev),
                          torch.zeros(1, S.N_FRAMES, FOV_SIDE, FOV_SIDE, device=self.dev), torch.zeros(1, S.AUX, device=self.dev))
        self.fast = None
        if self.dev == "cuda" and os.environ.get("OSU_RL_EAGER") != "1":
            try:
                self.fast = FastStep(self.model, self.dev)
            except Exception as e:  # noqa: BLE001 - the eager step still works
                print(f"no CUDA graph for the step ({e!r}): eager", flush=True)

    def _eager_step(self, imgs, dots, got, fov, cur, lat_ms):
        """The step's GPU work without FastStep -> (move, (click, hold) logits, when-head probabilities or None,
        the input frames on the GPU)."""
        dev, model = self.dev, self.model
        img = torch.tensor(imgs, device=dev).float().div_(255).view(S.N_FRAMES, H, W)
        d = torch.tensor(np.c_[dots, np.full(S.N_FRAMES, 2.2)], dtype=torch.float32, device=dev)
        img = draw_dots(img, d).view(1, S.N_FRAMES, H, W)
        crop = None
        if fov:  # the close-ups those frames kept, the cursor drawn in at the same places, 3x the size
            crop = torch.tensor(got[2], device=dev).float().div_(255)
            db = torch.tensor(np.c_[dots, np.full(S.N_FRAMES, 2.2 * S.FOVEA_PX / PX)], dtype=torch.float32, device=dev)
            crop = draw_dots(crop, db, torch.tensor(got[3], device=dev), S.FOVEA_PX).view(1, S.N_FRAMES, FOV_SIDE, FOV_SIDE)
        aux = torch.tensor([[cur[0] / 512, cur[1] / 384, lat_ms / S.MAX_LAT]], dtype=torch.float32, device=dev)
        with torch.no_grad(), S.autocast(dev):
            m, kl = S.apply_model(model, img, crop, aux)
            wp = torch.softmax(model.when(model.last_h).float(), 1)[0].cpu().numpy() if model.when is not None else None
        return m.float().cpu().numpy()[0], kl.float().cpu().numpy()[0], wp, img

    def load(self, ckpt):
        """Play with other weights from now on (the network is rebuilt if it is another size or shape)."""
        sd = torch.load(ckpt, map_location=self.dev)
        if S.fovea_of(sd) != (self.model.fovea_side or 0) or ("when.weight" in sd) != (self.model.when is not None) \
                or S.arch_of(sd) != S.arch_of(self.model.state_dict()):
            self.model = S.make_model(sd, self.dev)
        else:
            self.model.load_state_dict(sd)
            self.model.eval()
        self._warm_up()  # FastStep holds its own copy of the weights
        self.ckpt = ckpt
        self.aim_offset = S.aim_offset_of(ckpt)

    def attach(self, pid):
        """Find the game's window (process pid) and its playfield, and capture it. Again after the window moved or the
        game restarted: the capture follows the new playfield."""
        field = Playfield(game_window(pid))
        box = field.frame_box()
        if box != self.box or self.cap is None or not self.cap.is_alive():
            self.release_capture()
            self.cap = WindowCapture(field.hwnd, box)
            self.cap.start()
            t0 = time.time()
            while not self.cap.ring:
                if time.time() - t0 > 10:
                    raise RuntimeError("no frames from the window capture in 10 s (is the window minimized?)")
                time.sleep(0.01)
        self.field, self.box = field, box

    def play(self, clock, start_timeout=None, max_seconds=None, stop=None):
        """One map: idle until clock.playing (None if it does not start within start_timeout s), then play until it
        stops (the map ended, or the game paused) or for max_seconds at most. stop(): True to give up on the map now.
        -> dict(log=(n, len(COLS)), timed_out=bool, stopped=bool)."""
        stopped, timed_out = False, False
        cap, fast = self.cap, self.fast
        keys = BridgeInput(clock)
        dt = S.DT / 1000
        log, live, t_live = [], False, None
        cur = self._cur.copy()
        hist = deque([(time.perf_counter(), cur.copy())], maxlen=16)  # (wall, osu! px) where the cursor was
        held, last, clicked = np.zeros(2, bool), 0, False
        prev, fired, last_fire, step = -np.inf, False, -10 ** 9, 0
        m_prev = np.zeros(2)
        t_wait = nxt = time.perf_counter()
        try:
            while True:
                if stop is not None and stop():
                    stopped = True
                    break
                if not (clock.playing and clock.model is not None):
                    if live:
                        break  # the map ended or paused
                    if start_timeout is not None and time.perf_counter() - t_wait > start_timeout:
                        return None
                    time.sleep(0.005)
                    nxt = time.perf_counter()
                    continue
                if live and max_seconds is not None and time.perf_counter() - t_live > max_seconds:
                    timed_out = True
                    break
                if not live:
                    live, t_live = True, time.perf_counter()
                    hist.clear()
                    hist.append((t_live, cur.copy()))
                    cap.cursor = cur.copy()  # each captured frame keeps a close-up around it
                now = time.perf_counter()
                # frames: the newest, and the ones FRAME_STEPS steps before it, each with where the cursor was then
                newest = cap.ring[-1][0]
                fov = self.model.fovea is not None
                got = cap.frames(newest - np.array(S.FRAME_STEPS) * dt, fovea=fov)
                imgs, shown = got[0], got[1]
                lat_ms = float(np.clip((now - newest) * 1000, 0, S.MAX_LAT))
                hs_t = np.array([h[0] for h in hist])
                dots = np.array([hist[int(np.clip(np.searchsorted(hs_t, s, side="right") - 1, 0, len(hist) - 1))][1] for s in shown])
                if fast is not None:
                    aux = np.array([cur[0] / 512, cur[1] / 384, lat_ms / S.MAX_LAT], np.float32)
                    m, (c, h), _ = fast(imgs, np.c_[dots, np.full(S.N_FRAMES, 2.2)], got[2] if fov else None,
                                        np.c_[dots, np.full(S.N_FRAMES, 2.2 * S.FOVEA_PX / PX)] if fov else None,
                                        got[3] if fov else None, aux)
                    img = fast.img
                else:
                    m, (c, h), _, img = self._eager_step(imgs, dots, got, fov, cur, lat_ms)
                game = (now - clock.model[0]) * 1000
                if self.smooth is not None:  # damps the step-to-step zigzag
                    m = self.smooth * m + (1 - self.smooth) * m_prev
                m_prev = m
                # keys as in training (student.rollouts): one click per peak of the click logit above the threshold
                fire = prev > S.CLICK_TH and c < prev and not fired and step - last_fire >= S.CLICK_GAP
                if not fire and self.hold_press is not None and h > self.hold_press and not held.any() \
                        and step - last_fire >= S.CLICK_GAP:
                    fire = True
                if fire:
                    last_fire = step
                fired = (fired or fire) and c > S.CLICK_TH
                prev = c
                act, last, clicked = S.keys_for(fire, h > self.hold_th or step - last_fire <= S.MIN_HOLD, held, last, clicked)
                held = act > 0
                buttons = (1 if held[0] else 0) | (2 if held[1] else 0)
                cur = np.clip(cur + m * MAX_CURSOR_SPEED * S.DT, -CURSOR_MARGIN, CURSOR_MAX)
                keys.send(*(cur + self.aim_offset), buttons)
                hist.append((time.perf_counter(), cur.copy()))
                cap.cursor = cur.copy()
                if self.want_view:  # copied only as often as the page shows it
                    self.want_view = False
                    self.view = (img[0, 0].mul(255).byte().cpu().numpy(), cur.copy(), held.copy(), bool(fire))
                if self.obs_view is not None and self.obs_view.want():
                    self.obs_view.put(img[0, 0].mul(255).byte().cpu().numpy(), cur, m, held, fire, game)
                log.append((now, game, *cur, *m, c, h, fire, buttons, lat_ms, newest))
                step += 1
                nxt += dt
                wait = nxt - time.perf_counter()
                if wait > 0.0015:
                    time.sleep(wait - 0.001)
                while time.perf_counter() < nxt:
                    pass
                if wait < -0.05:
                    nxt = time.perf_counter()  # fell behind: do not try to catch up
        finally:
            keys.release()
            self._cur = np.array(cur, float)
        return dict(log=np.array(log, dtype=np.float64).reshape(-1, len(COLS)), timed_out=timed_out, stopped=stopped)

    def save(self, result, out, md5, extra=None):
        """A play's step log (.npz)."""
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.savez_compressed(out, log=result["log"], cols=np.array(COLS), md5=str(md5), ckpt=self.ckpt,
                            click_th=self.click_th, min_hold=self.min_hold, **(extra or {}))

    def release_capture(self):
        """Stop the window capture (and wait for its thread) before the window goes away."""
        if self.cap:
            self.cap.close()
            self.cap = None
            self.box = None

    def close(self):
        self.release_capture()
