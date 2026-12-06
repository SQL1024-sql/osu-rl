"""Draws the README's banner: the title and the headline accuracy on the left; on the right, a moment of the RL
teacher's play as the simulator renders it, its left part swapped for the low-resolution frame the vision model gets.

    python -m tools.make_banner maps/test/801165.osu --at 71   # -> docs/banner.png
"""
import argparse
import contextlib

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from stable_baselines3 import PPO

import vision.render as R
from core.beatmap import parse_osu
from state.env import OsuEnv, k_from_obs
from state.play import run
from tools.make_demo import scale

W, H = 1600, 640
BG = (7, 9, 20)
PINK, VIOLET, CYAN = (255, 92, 168), (139, 92, 246), (110, 231, 249)
WHITE, SOFT, MUTED = (246, 247, 252), (190, 198, 220), (118, 128, 158)
PLAY_PX = 1.55  # playfield pixels per osu! pixel: taller than the banner, cropped to its middle

BOLD = ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
BLACK = ("seguibl.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
LIGHT = ("segoeuil.ttf", "segoeui.ttf", "DejaVuSans.ttf", "arial.ttf")
SYMBOL = ("seguisym.ttf", "DejaVuSans.ttf", "arial.ttf")


def font(names, size):
    for name in names:
        with contextlib.suppress(OSError):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def gradient(size, a, b, horizontal=True):
    w, h = size
    t = np.linspace(0, 1, w if horizontal else h)
    row = (1 - t)[:, None] * np.array(a) + t[:, None] * np.array(b)
    arr = np.broadcast_to(row[None], (h, w, 3)) if horizontal else np.broadcast_to(row[:, None], (h, w, 3))
    return Image.fromarray(arr.astype(np.uint8))


def glow_text(img, xy, text, fnt, fill_a, fill_b, glow=None):
    """Text filled with a left-to-right gradient, with an optional soft glow behind it."""
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).text(xy, text, font=fnt, fill=255)
    if glow:
        img.paste(glow, (0, 0), mask.filter(ImageFilter.GaussianBlur(22)).point(lambda v: v * 0.55))
    box = mask.getbbox()
    grad = Image.new("RGB", img.size)
    grad.paste(gradient((box[2] - box[0], box[3] - box[1]), fill_a, fill_b), box[:2])
    img.paste(grad, (0, 0), mask)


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
        sharp = R.Renderer(bm).frame(t)
    coarse = np.asarray(Image.fromarray(R.Renderer(bm).frame(t)).resize(sharp.shape[::-1], Image.NEAREST))
    top = (sharp.shape[0] - H) // 2
    sharp, coarse = sharp[top:top + H], coarse[top:top + H]
    pw, ph = sharp.shape[1], H
    play_x = W - pw

    # the right part is the sharp frame, the left part the 160x120 one, split on a slant
    yy, xx = np.mgrid[0:ph, 0:pw]
    split = 0.36 * pw + (yy - ph / 2) * 0.32
    g = np.where(xx > split, sharp, coarse).astype(np.float32) / 255

    # colour: dark stays background, mid greys go violet, bright lines go cyan-white; plus a pink-violet glow
    lum = g[..., None]
    col = (np.array(VIOLET) * (1 - lum) + np.array((235, 245, 255)) * lum) * lum
    col = np.clip(col * 1.2, 0, 255).astype(np.uint8)
    play = Image.fromarray(col)
    halo = Image.fromarray((g * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))
    play.paste(PINK, (0, 0), halo.point(lambda v: v * 0.55))
    play = ImageChops.lighter(play, Image.fromarray(col))

    d = ImageDraw.Draw(play)
    # the slant's edge: a thin line of pink light, fading out toward the top and bottom
    line = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(line).line([(0.36 * pw - ph / 2 * 0.32, 0), (0.36 * pw + ph / 2 * 0.32, ph)], fill=255, width=3)
    ends = Image.fromarray((np.sin(np.linspace(0, np.pi, ph)) ** 0.7 * 255).astype(np.uint8)[:, None].repeat(pw, 1))
    line = ImageChops.multiply(line, ends)
    play.paste(PINK, (0, 0), line.filter(ImageFilter.GaussianBlur(6)))
    play.paste(WHITE, (0, 0), line.filter(ImageFilter.GaussianBlur(0.8)).point(lambda v: v * 0.8))

    # the teacher's cursor and a long fading trail of light
    def to_px(x, y):
        return (x - R.X0) * PLAY_PX, (y - R.Y0) * PLAY_PX - top

    trail = [to_px(*frames[j][1:3]) for j in range(max(0, i - 26), i + 1)]
    tl = Image.new("L", (pw, ph), 0)
    td = ImageDraw.Draw(tl)
    for n in range(1, len(trail)):
        td.line([trail[n - 1], trail[n]], fill=int(255 * n / len(trail)), width=6)
    play.paste(PINK, (0, 0), tl.filter(ImageFilter.GaussianBlur(8)))
    play.paste(PINK, (0, 0), tl)
    cx, cy = trail[-1]
    dot = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(dot).ellipse((cx - 30, cy - 30, cx + 30, cy + 30), fill=255)
    play.paste(PINK, (0, 0), dot.filter(ImageFilter.GaussianBlur(16)))
    d = ImageDraw.Draw(play)
    d.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), fill=WHITE)
    d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=PINK)

    img = Image.new("RGB", (W, H), BG)
    # a violet bloom behind the playfield
    bloom = Image.new("L", (W, H), 0)
    ImageDraw.Draw(bloom).ellipse((play_x + 160, -160, W + 260, H + 200), fill=255)
    img.paste((44, 18, 86), (0, 0), bloom.filter(ImageFilter.GaussianBlur(150)))
    # the playfield, light on black, screened over the background and faded in from the left
    fade = np.clip(np.arange(pw) / 300, 0, 1) ** 1.4
    play = Image.fromarray((np.asarray(play, np.float32) * fade[None, :, None]).astype(np.uint8))
    region = img.crop((play_x, 0, W, H))
    img.paste(ImageChops.screen(region, play), (play_x, 0))

    d = ImageDraw.Draw(img)
    lx = 96
    title = font(BLACK, 150)
    d.text((lx, 96), "osu", font=title, fill=WHITE)
    glow_text(img, (lx + d.textlength("osu", font=title) + 4, 96), "-rl", title, PINK, VIOLET, glow=PINK)
    d = ImageDraw.Draw(img)
    d.text((lx + 6, 290), "A neural network that plays osu!", font=font(LIGHT, 34), fill=SOFT)

    d.rounded_rectangle((lx + 6, 372, lx + 70, 378), 3, fill=PINK)
    glow_text(img, (lx, 392), "99.10%", font(BLACK, 96), WHITE, (255, 190, 220), glow=VIOLET)
    d = ImageDraw.Draw(img)
    caption, small = "accuracy on 14 unseen maps  ·  6.5–8.9", font(LIGHT, 24)
    d.text((lx + 6, 516), caption, font=small, fill=MUTED)
    d.text((lx + 8 + d.textlength(caption, font=small), 515), "★", font=font(SYMBOL, 22), fill=MUTED)

    # a little noise against banding in the dark gradients
    noise = np.random.default_rng(0).uniform(-1.5, 1.5, (H, W, 1))
    img = Image.fromarray(np.clip(np.asarray(img, np.float32) + noise, 0, 255).astype(np.uint8))
    img.save(args.out, optimize=True)
    print(f"{img.size} -> {args.out}")


if __name__ == "__main__":
    main()
