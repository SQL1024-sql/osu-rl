"""The student's skin: an osu! skin that draws gameplay the way vision/render.py draws the student's training frames,
so lazer's screen looks like what the student learnt from. Grey filled circles with a white rim and small light combo
numbers, a grey approach circle, a dark slider body with a light border, a small dot for the cursor, a thin ring for a
spinner, and nothing else on the playfield (no judgements, hit lighting, follow points, reverse arrows, slider ticks,
follow circle, cursor trail). Every image is drawn here; menus, sounds and the results screen are lazer's own.

    python -m testmode.skin                  # -> runs/testmode/osu-rl student.osk
    python -m testmode.skin --out my.osk

Test mode builds it and plays with it by default. To use it yourself, open the .osk with lazer and pick
"osu-rl student" in the skin settings.

The study's real-game students were fine-tuned with a skin like this one whose digits came from another author's skin;
here the digits are drawn from lines and arcs (GLYPHS) at the same size, weight and brightness.
"""
import argparse
import io
import os
import zipfile

import cv2
import numpy as np

from vision.render import APPROACH, APPROACH_W, BODY, BORDER, FILL, NUMBER, RIM, RIM_W

NAME = "osu-rl student"
OUT = os.path.join("runs", "testmode", f"{NAME}.osk")
R = 128  # @2x pixels of a hit circle's radius (legacy skins: 128 px = the diameter at @1x)
SS = 4  # supersampling for smooth edges
CURSOR_R = 8.8 * 2  # @2x px: the student's cursor dot, 2.2 frame px = 8.8 osu! px
# elements drawn as nothing (a 1 x 1 transparent image)
BLANK = [
    "hit0", "hit50", "hit100", "hit100k", "hit300", "hit300g", "hit300k", "lighting", "particle50", "particle100",
    "particle300", "followpoint", "reversearrow", "sliderscorepoint", "sliderfollowcircle", "sliderendcircle",
    "sliderendcircleoverlay", "sliderb-nd", "sliderb-spec", "cursormiddle", "cursortrail", "cursor-smoke",
    "scorebar-bg", "scorebar-colour", "scorebar-ki", "scorebar-kidanger", "scorebar-kidanger2", "scorebar-marker",
    "comboburst", "count1", "count2", "count3", "go", "ready", "play-warningarrow", "section-pass", "section-fail",
    "sliderpoint10", "sliderpoint30", "spinner-glow", "spinner-middle", "spinner-middle2", "spinner-top",
    "spinner-clear", "spinner-spin", "star2", "play-unranked",
]  # no spinner-background / spinner-circle: with either, lazer draws the old-style spinner (4 spinner misses in a map)
# combo digits (default-0..9, @1x): a DIGIT_SIDE px square with the digit drawn in the middle from lines and arcs
# (GLYPHS), its centre line inside DIGIT_BOX (left, top, width, height in px), strokes DIGIT_STROKE px wide with soft
# edges, grey DIGIT_GREY: the size and weight of the digits the real-game students were fine-tuned with
DIGIT_SIDE, DIGIT_BOX, DIGIT_STROKE, DIGIT_SOFT, DIGIT_GREY, OVERLAP = 160, (68.5, 60.5, 22, 39), 8, 0.6, 0.88, 120
# each digit: ("l", (u, v), (u, v), ...) a polyline, ("e", cu, cv, ru, rv, from, to) an arc of an ellipse (degrees,
# clockwise from +u); u, v in 0..1 across DIGIT_BOX
GLYPHS = {
    0: [("e", .5, .5, .5, .5, 0, 360)],
    1: [("l", (.3, .16), (.64, 0), (.64, 1))],
    2: [("e", .5, .26, .5, .26, 180, 380), ("l", (.97, .35), (0, 1), (1, 1))],
    3: [("e", .5, .25, .46, .25, -160, 90), ("e", .5, .73, .5, .27, -90, 160)],
    4: [("l", (.72, 1), (.72, 0), (0, .7), (1, .7))],
    5: [("l", (.92, 0), (.12, 0), (.07, .5)), ("e", .5, .68, .5, .32, -150, 140)],
    6: [("e", .5, .68, .5, .32, 0, 360), ("l", (.75, 0), (.03, .62))],
    7: [("l", (0, 0), (1, 0), (.3, 1))],
    8: [("e", .5, .24, .42, .24, 0, 360), ("e", .5, .73, .5, .27, 0, 360)],
    9: [("e", .5, .32, .5, .32, 0, 360), ("l", (.97, .38), (.25, 1))],
}

SKIN_INI = f"""[General]
Name: {NAME}
Author: osu-rl
Version: 2.2
AnimationFramerate: 60
CursorCentre: 1
CursorExpand: 0
CursorRotate: 0
CursorTrailRotate: 0
SpinnerFadePlayfield: 1
AllowSliderBallTint: 0
HitCircleOverlayAboveNumber: 1

[Colours]
Combo1: 255,255,255
Combo2: 255,255,255
Combo3: 255,255,255
Combo4: 255,255,255
SliderBorder: {",".join([str(round(BORDER * 255))] * 3)}
SliderTrackOverride: {",".join([str(round(BODY * 255))] * 3)}

[Fonts]
HitCirclePrefix: default
HitCircleOverlap: {OVERLAP}
"""


def canvas(radius):
    side = int(np.ceil(2 * radius + 8))
    return np.zeros((side * SS, side * SS), np.float32), np.zeros((side * SS, side * SS), np.float32), side


def disk(layer, mask, side, r, value, alpha=1.0):
    c = side * SS // 2
    tmp = np.zeros_like(mask)
    cv2.circle(tmp, (c, c), int(r * SS), alpha, -1, cv2.LINE_AA)
    layer[:] = layer * (1 - tmp) + value * tmp
    mask[:] = np.maximum(mask, tmp)


def ring(layer, mask, side, r, width, value, alpha=1.0):
    c = side * SS // 2
    tmp = np.zeros_like(mask)
    cv2.circle(tmp, (c, c), int(r * SS), alpha, max(1, int(width * SS)), cv2.LINE_AA)
    layer[:] = layer * (1 - tmp) + value * tmp
    mask[:] = np.maximum(mask, tmp)


def png(layer, mask, side):
    """Grey layer + coverage -> RGBA png bytes; colour is the grey value, alpha the coverage."""
    g = cv2.resize(layer, (side, side), interpolation=cv2.INTER_AREA)
    a = cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA)
    grey = np.clip(g / np.maximum(a, 1e-6), 0, 1)  # un-premultiply: colour where covered
    img = np.dstack([grey, grey, grey, a])
    return cv2.imencode(".png", (np.clip(img, 0, 1) * 255).round().astype(np.uint8))[1].tobytes()


def blank_png():
    return cv2.imencode(".png", np.zeros((1, 1, 4), np.uint8))[1].tobytes()


def elements():
    """file name -> png bytes: the drawn gameplay elements (@2x)."""
    out = {}
    outer = R * (1 + RIM_W / 2)
    layer, mask, side = canvas(outer)
    disk(layer, mask, side, R, FILL)
    out["hitcircle@2x.png"] = png(layer, mask, side)
    layer, mask, side = canvas(outer)
    ring(layer, mask, side, R, RIM_W * R, RIM)
    out["hitcircleoverlay@2x.png"] = png(layer, mask, side)
    # the approach ring grows to 4x with its texture, so it is drawn thinner than render.py's (constant) width
    layer, mask, side = canvas(R * (1 + APPROACH_W))
    ring(layer, mask, side, R, APPROACH_W * R * 0.6, APPROACH)
    out["approachcircle@2x.png"] = png(layer, mask, side)
    layer, mask, side = canvas(outer)  # the slider ball, drawn like a hit circle (with render.py's dot) in render.py
    disk(layer, mask, side, R, FILL)
    disk(layer, mask, side, R / 4, NUMBER)
    ring(layer, mask, side, R, RIM_W * R, RIM)
    out["sliderb@2x.png"] = png(layer, mask, side)
    layer, mask, side = canvas(CURSOR_R + 2)
    disk(layer, mask, side, CURSOR_R, 1.0)
    out["cursor@2x.png"] = png(layer, mask, side)
    # a spinner: a thin white ring closing in, and a small ring with a faint middle at the centre
    layer, mask, side = canvas(188)
    ring(layer, mask, side, 182, 3.75, 1.0, 0.9)
    out["spinner-approachcircle.png"] = png(layer, mask, side)
    layer, mask, side = canvas(12)
    ring(layer, mask, side, 13, 6, 1.0, 0.9)
    disk(layer, mask, side, 9, 1.0, 0.3)
    out["spinner-bottom.png"] = png(layer, mask, side)
    out["spinner-rpm.png"] = rpm_icon()
    return out


def rpm_icon(side=56):
    """spinner-rpm.png: a small circular arrow beside the spin counter at the bottom of the screen. The student's frame
    reaches down there, and without it the real-game students barely spun (every spinner missed in two maps)."""
    big = side * SS
    mask = np.zeros((big, big), np.uint8)
    c, r, thick = (big // 2, big // 2 + 2 * SS), 15 * SS, int(4.5 * SS)
    cv2.ellipse(mask, c, (r, r), 0, -60, 230, 255, thick, cv2.LINE_AA)  # open at the top right
    tip = np.array([c[0] + r * np.cos(np.radians(-60)), c[1] + r * np.sin(np.radians(-60))])
    head = np.array([[tip[0] - 9 * SS, tip[1] - 6 * SS], [tip[0] + 6 * SS, tip[1] - 9 * SS], [tip[0] + 2 * SS, tip[1] + 7 * SS]])
    cv2.fillConvexPoly(mask, head.round().astype(np.int32), 255, cv2.LINE_AA)
    a = cv2.resize(mask.astype(np.float32) / 255, (side, side), interpolation=cv2.INTER_AREA)
    img = np.dstack([np.full_like(a, 0.9)] * 3 + [a])
    return cv2.imencode(".png", (img * 255).round().astype(np.uint8))[1].tobytes()


def digit_png(d):
    """default-<d>.png: a light digit (GLYPHS) in the middle of a DIGIT_SIDE square."""
    side, (bx, by, bw, bh) = DIGIT_SIDE * SS, DIGIT_BOX
    mask = np.zeros((side, side), np.uint8)
    thick = int(round(DIGIT_STROKE * SS))

    def pt(u, v):
        return int(round((bx + u * bw) * SS)), int(round((by + v * bh) * SS))

    for g in GLYPHS[d]:
        if g[0] == "l":
            for p, q in zip(g[1:], g[2:]):
                cv2.line(mask, pt(*p), pt(*q), 255, thick, cv2.LINE_AA)
        else:
            _, cu, cv, ru, rv, a0, a1 = g
            cv2.ellipse(mask, pt(cu, cv), (int(round(ru * bw * SS)), int(round(rv * bh * SS))), 0, a0, a1, 255, thick, cv2.LINE_AA)
    a = cv2.resize(mask.astype(np.float32) / 255, (DIGIT_SIDE, DIGIT_SIDE), interpolation=cv2.INTER_AREA)
    a = np.clip(cv2.GaussianBlur(a, (0, 0), DIGIT_SOFT), 0, 1)
    img = np.dstack([np.full_like(a, DIGIT_GREY)] * 3 + [a])
    return cv2.imencode(".png", (img * 255).round().astype(np.uint8))[1].tobytes()


def build(out=OUT):
    """Writes the skin's .osk to out. -> out"""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("skin.ini", SKIN_INI)
        for e in BLANK:
            z.writestr(f"{e}.png", blank_png())
        for d in range(10):
            z.writestr(f"default-{d}.png", digit_png(d))
        for n, data in elements().items():
            z.writestr(n, data)
    with open(out, "wb") as f:
        f.write(buf.getvalue())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT)
    print(f"{NAME} -> {build(p.parse_args().out)}")


if __name__ == "__main__":
    main()
