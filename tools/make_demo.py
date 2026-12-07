"""Draws the README's demo GIF: the RL teacher playing a map in the simulator (left), next to the student's view as
test mode shows it for OBS at the same moment (right: testmode/obs_view.py, the map drawn plain from the game state).

    python -m tools.make_demo maps/test/renatus_insane.osu --start 30 --seconds 8   # -> docs/demo-view.gif
"""
import argparse
import contextlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

import vision.render as R
from core.beatmap import parse_osu
from state.env import OsuEnv, k_from_obs
from state.play import run
from testmode.obs_view import NeuroRenderer

BIG = 0.9  # frame pixels per osu! pixel on the left (the student's frame is 0.25)
BG, FG, MUTED, CURSOR, KEY = (12, 12, 16), (235, 235, 240), (140, 140, 150), (255, 102, 170), (90, 170, 255)


@contextlib.contextmanager
def scale(px):
    """vision.render draws at its module's W, H, PX: switch them for one renderer."""
    old = R.W, R.H, R.PX
    R.PX, R.W, R.H = px, round(640 * px), round(480 * px)
    try:
        yield
    finally:
        R.W, R.H, R.PX = old


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"):
        with contextlib.suppress(OSError):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("--model", default="results/20261101-0021-pool120/best_model.zip")
    p.add_argument("--hz", type=int, default=120)
    p.add_argument("--start", type=float, default=30, help="seconds into the map")
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--out", default="docs/demo-view.gif")
    args = p.parse_args()

    bm = parse_osu(args.map)
    model = PPO.load(args.model, device="cpu")
    env = OsuEnv(bm, hz=args.hz, k=k_from_obs(model.observation_space.shape[0]))
    frames, _, acc = run(env, lambda o: model.predict(o, deterministic=True)[0])
    ft = np.array([f[0] for f in frames], float)
    judged = sorted(env.judgements, key=lambda j: j[1])

    with scale(BIG):
        big = R.Renderer(bm)
    small = NeuroRenderer(bm)  # test mode's view for OBS
    bw, bh = round(640 * BIG), round(480 * BIG)
    sw, sh = 160 * 2, 120 * 2
    width, height = bw + sw + 48, bh
    f_title, f_text, f_small = font(20), font(16), font(13)

    images = []
    t0 = args.start * 1000
    for n in range(round(args.seconds * args.fps)):
        t = t0 + n * 1000 / args.fps
        with scale(BIG):
            left = big.frame(t)
        a = small.view(t, None, (sw, sh)).astype(np.float32)[..., None] / 255  # brightness = opacity, as in OBS
        right = (255 * a + np.array(BG, np.float32) * (1 - a)).astype(np.uint8)
        img = Image.new("RGB", (width, height), BG)
        img.paste(Image.fromarray(left).convert("RGB"), (0, 0))
        img.paste(Image.fromarray(right), (bw + 24, 56))
        d = ImageDraw.Draw(img)

        def to_px(x, y):
            return (x - R.X0) * BIG, (y - R.Y0) * BIG

        i = max(0, int(np.searchsorted(ft, t, "right")) - 1)
        trail = [to_px(*frames[j][1:3]) for j in range(max(0, i - 10), i + 1)]
        if len(trail) > 1:
            d.line(trail, fill=(150, 60, 100), width=3)
        cx, cy = trail[-1]
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=CURSOR)

        x0 = bw + 24
        d.text((x0, 16), "the student's view (test mode, for OBS)", font=f_text, fill=FG)
        d.text((x0, 56 + sh + 8), "the student itself gets 160 x 120 grayscale", font=f_small, fill=MUTED)
        d.text((x0, 56 + sh + 22), "frames and never reads the map file", font=f_small, fill=MUTED)
        keys = frames[i][3]
        for k, on in enumerate(keys):
            bx = x0 + k * 56
            d.rounded_rectangle((bx, 56 + sh + 44, bx + 46, 56 + sh + 74), 6, fill=KEY if on else (40, 40, 48))
            d.text((bx + 13, 56 + sh + 49), f"K{k + 1}", font=f_text, fill=BG if on else MUTED)
        done = [s for _, jt, s in judged if jt <= t]
        so_far = sum(done) / (300 * len(done)) if done else 1.0
        miss = sum(1 for s in done if s == 0)
        d.text((x0, 56 + sh + 94), f"teacher accuracy  {so_far:.2%}", font=f_text, fill=FG)
        d.text((x0, 56 + sh + 115), f"misses  {miss}", font=f_text, fill=MUTED)
        d.text((12, 10), "RL teacher in the simulator (reads the map)", font=f_title, fill=FG)
        d.text((12, bh - 26), f"{bm.title}  ·  whole map {acc:.2%}", font=f_small, fill=MUTED)
        images.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    images[0].save(args.out, save_all=True, append_images=images[1:], duration=round(1000 / args.fps), loop=0,
                   optimize=True)
    print(f"{len(images)} frames -> {args.out}")


if __name__ == "__main__":
    main()
