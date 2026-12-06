"""Draws the README's banner: the title and a one-line pitch on the left, a moment of the RL teacher's play rendered by
the simulator on the right, with the frame the vision student gets at that moment.

    python -m tools.make_banner maps/test/801165.osu --at 71   # -> docs/banner.png
"""
import argparse
import contextlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from stable_baselines3 import PPO

import vision.render as R
from core.beatmap import parse_osu
from state.env import OsuEnv, k_from_obs
from state.play import run
from tools.make_demo import scale

W, H = 1600, 640
NAVY_TOP, NAVY_BOTTOM = (14, 22, 40), (20, 34, 62)
PINK, WHITE, SOFT, MUTED = (255, 102, 170), (244, 246, 252), (184, 196, 216), (120, 134, 160)
PLAY_PX = 0.95  # playfield pixels per osu! pixel


def font(names, size):
    for name in names:
        with contextlib.suppress(OSError):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


BOLD = ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
LIGHT = ("segoeuil.ttf", "segoeui.ttf", "DejaVuSans.ttf", "arial.ttf")
REGULAR = ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf")


def background():
    y = np.linspace(0, 1, H)[:, None, None]
    img = (1 - y) * np.array(NAVY_TOP) + y * np.array(NAVY_BOTTOM)
    img = Image.fromarray(np.repeat(img, W, 1).astype(np.uint8))
    # faint rings, like hit circles far behind
    rings = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(rings)
    rng = np.random.default_rng(7)
    for _ in range(26):
        x, yy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(30, 120)
        d.ellipse((x - r, yy - r, x + r, yy + r), outline=255, width=3)
    rings = rings.filter(ImageFilter.GaussianBlur(1.2)).point(lambda v: v * 0.045)
    img.paste(Image.new("RGB", (W, H), (120, 150, 210)), (0, 0), rings)
    return img


def rounded(img, radius):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *img.size), radius, fill=255)
    return mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("--model", default="results/20261101-0021-pool120/best_model.zip")
    p.add_argument("--hz", type=int, default=120)
    p.add_argument("--at", type=float, default=71, help="seconds into the map")
    p.add_argument("--out", default="docs/banner.png")
    args = p.parse_args()

    bm = parse_osu(args.map)
    model = PPO.load(args.model, device="cpu")
    env = OsuEnv(bm, hz=args.hz, k=k_from_obs(model.observation_space.shape[0]))
    frames, _, _ = run(env, lambda o: model.predict(o, deterministic=True)[0])
    t = args.at * 1000
    ft = np.array([f[0] for f in frames], float)
    i = max(0, int(np.searchsorted(ft, t, "right")) - 1)

    with scale(PLAY_PX):
        play = R.Renderer(bm).frame(t)
    student = R.Renderer(bm).frame(t)

    img = background()

    # the playfield card: the simulator's frame, tinted toward the navy, with the teacher's cursor and its trail
    g = play.astype(np.float32)[..., None] / 255
    card = (np.array((8, 12, 22)) * (1 - g) + np.array((236, 240, 255)) * g).astype(np.uint8)
    card = Image.fromarray(card)
    cd = ImageDraw.Draw(card)

    def to_px(x, y):
        return (x - R.X0) * PLAY_PX, (y - R.Y0) * PLAY_PX

    trail = [to_px(*frames[j][1:3]) for j in range(max(0, i - 14), i + 1)]
    for n in range(1, len(trail)):
        a = n / len(trail)
        col = tuple(int(c * a + 8 * (1 - a)) for c in PINK)
        cd.line([trail[n - 1], trail[n]], fill=col, width=5)
    cx, cy = trail[-1]
    glow = Image.new("L", card.size, 0)
    ImageDraw.Draw(glow).ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=150)
    card.paste(Image.new("RGB", card.size, PINK), (0, 0), glow.filter(ImageFilter.GaussianBlur(9)))
    cd.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=PINK, outline=WHITE, width=2)

    cw, ch = card.size
    x0, y0 = W - cw - 56, (H - ch) // 2
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((x0 + 6, y0 + 14, x0 + cw + 6, y0 + ch + 14), 22, fill=170)
    img.paste((4, 8, 16), (0, 0), shadow.filter(ImageFilter.GaussianBlur(18)))
    img.paste(card, (x0, y0), rounded(card, 22))
    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x0 + cw, y0 + ch), 22, outline=(60, 78, 112), width=2)

    # the student's frame, pixel for pixel, sticking out of the card's lower left corner
    s = Image.fromarray(student).convert("RGB").resize((160 * 2, 120 * 2), Image.NEAREST)
    sx, sy = x0 - 166, y0 + ch - 196
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((sx + 4, sy + 10, sx + 324, sy + 250), 12, fill=200)
    img.paste((4, 8, 16), (0, 0), shadow.filter(ImageFilter.GaussianBlur(14)))
    img.paste(s, (sx, sy), rounded(s, 10))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((sx, sy, sx + 320, sy + 240), 10, outline=PINK, width=3)
    tag = font(BOLD, 19)
    label = "what the student sees · 160×120"
    tw = d.textlength(label, font=tag)
    d.rounded_rectangle((sx, sy - 40, sx + tw + 24, sy - 8), 8, fill=PINK)
    d.text((sx + 12, sy - 37), label, font=tag, fill=(20, 10, 20))

    # the text on the left
    lx = 88
    d.text((lx, 92), "osu-rl", font=font(BOLD, 124), fill=WHITE)
    d.rounded_rectangle((lx + 6, 256, lx + 96, 264), 4, fill=PINK)
    body = font(LIGHT, 32)
    for n, line in enumerate(("An RL teacher reads the beatmap.", "A vision student learns to play",
                              "osu! from the screen alone.")):
        d.text((lx + 4, 290 + n * 44), line, font=body, fill=SOFT)
    big, small = font(BOLD, 34), font(REGULAR, 17)
    cx = lx + 4
    for value, label in (("99.0%", "teacher, unseen maps"), ("99.1%", "student, pixels only"),
                         ("99.95%", "judgements match lazer")):
        w = max(d.textlength(value, font=big), d.textlength(label, font=small)) + 36
        d.rounded_rectangle((cx, 460, cx + w, 548), 14, fill=(26, 40, 70), outline=(52, 70, 106), width=2)
        d.text((cx + 18, 468), value, font=big, fill=WHITE)
        d.text((cx + 18, 515), label, font=small, fill=MUTED)
        cx += w + 14

    img.save(args.out, optimize=True)
    print(f"{img.size} -> {args.out}")


if __name__ == "__main__":
    main()
