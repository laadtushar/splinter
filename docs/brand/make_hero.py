"""Generate docs/brand/hero.svg: a head as a point cloud, one shard breaking away.

Run: python3 docs/brand/make_hero.py  (standard library only; seeded, so output is stable)
"""

from __future__ import annotations

import math
import random
from pathlib import Path

W, H = 1600, 560
rng = random.Random(2026)

# Side profile facing right, in a 400x400 box.
PROFILE = [
    (175, 400), (168, 345), (140, 318), (118, 282), (107, 236), (110, 186), (125, 140), (152, 103),
    (190, 78), (235, 68), (278, 74), (314, 95), (338, 128), (350, 165), (352, 198), (357, 216),
    (350, 230), (360, 252), (381, 286), (366, 294), (365, 306), (371, 316), (361, 323), (367, 334),
    (358, 344), (361, 361), (345, 373), (300, 379), (276, 384), (282, 400),
]
SCALE, OX, OY = 1.32, 120, 18
SHARD_AT = (130, 150)  # back of the skull, where the piece cracks off
SHARD_R = 62


def inside(x: float, y: float, poly=PROFILE) -> bool:
    hit, j = False, len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def points() -> list[tuple[float, float, float, bool]]:
    """(x, y, radius, is_shard) in banner coordinates."""
    out = []
    for (x1, y1), (x2, y2) in zip(PROFILE, PROFILE[1:] + PROFILE[:1]):
        if y1 >= 399 and y2 >= 399:
            continue  # no outline along the cut at the bottom
        n = max(1, int(math.dist((x1, y1), (x2, y2)) / 3.2))
        for k in range(n):
            t = k / n
            out.append((x1 + (x2 - x1) * t + rng.gauss(0, 0.6), y1 + (y2 - y1) * t + rng.gauss(0, 0.6), 1.25))
    # Interior as scan rows, like a depth scan: denser and larger towards the face.
    for y in range(66, 400, 6):
        x = 104 + rng.uniform(0, 4)
        while x < 392:
            if inside(x, y):
                shade = 0.45 + 0.55 * (x - 100) / 290
                out.append((x, y + 1.6 * math.sin(x / 23 + y / 41), 0.45 + 0.75 * shade))
            x += 7.5 - 3.2 * (x - 100) / 290 + rng.uniform(-0.8, 0.8)
    res = []
    for x, y, r in out:
        d = math.dist((x, y), SHARD_AT)
        shard = d < SHARD_R and x < SHARD_AT[0] + 25
        if shard:  # drift up and away, more the further out
            f = 1 - d / SHARD_R
            x, y = x - 26 - 70 * f + rng.gauss(0, 3), y - 18 - 40 * f + rng.gauss(0, 3)
        res.append((OX + x * SCALE, OY + y * SCALE, r * (1.25 if shard else 1), shard))
    return res


def crack() -> str:
    """Hairline fractures radiating from the break, like struck glass."""
    cx, cy = OX + SHARD_AT[0] * SCALE, OY + SHARD_AT[1] * SCALE
    paths = []
    for ang in (-160, -115, -60, 15, 70, 140, 200):
        x, y, a = cx, cy, math.radians(ang)
        d = f"M{x:.1f},{y:.1f}"
        for _ in range(rng.randint(4, 7)):
            a += rng.uniform(-0.45, 0.45)
            step = rng.uniform(25, 70)
            x, y = x + math.cos(a) * step, y + math.sin(a) * step
            d += f" L{x:.1f},{y:.1f}"
        paths.append(f'<path d="{d}"/>')
    return "".join(paths)


def svg() -> str:
    dots, shard_dots = [], []
    for x, y, r, s in points():
        (shard_dots if s else dots).append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}"/>')
    sx, sy = OX + (SHARD_AT[0] - 70) * SCALE, OY + (SHARD_AT[1] - 45) * SCALE
    shard = (f"M{sx-14:.0f},{sy-44:.0f} L{sx+20:.0f},{sy-6:.0f} L{sx+12:.0f},{sy+8:.0f} "
             f"L{sx+2:.0f},{sy+52:.0f} L{sx-10:.0f},{sy+14:.0f} L{sx-24:.0f},{sy+2:.0f} Z")
    facet = f"M{sx-14:.0f},{sy-44:.0f} L{sx+2:.0f},{sy+52:.0f} M{sx+12:.0f},{sy+8:.0f} L{sx-10:.0f},{sy+14:.0f}"
    mono = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
    sans = "'Helvetica Neue',Inter,'Segoe UI',Arial,sans-serif"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Splinter. Not a consciousness upload. Yet. The first honest step towards one.">
<defs>
  <radialGradient id="bg" cx="30%" cy="45%" r="80%"><stop offset="0" stop-color="#0c1219"/><stop offset=".6" stop-color="#06090d"/><stop offset="1" stop-color="#020304"/></radialGradient>
  <linearGradient id="cloud" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#bff4ff"/><stop offset="1" stop-color="#3fa9c9"/></linearGradient>
  <linearGradient id="red" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff8a7a"/><stop offset="1" stop-color="#ff2d48"/></linearGradient>
  <pattern id="scan" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#ffffff" opacity=".035"/></pattern>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  <filter id="soft"><feGaussianBlur stdDeviation="1.2"/></filter>
  <filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" seed="7"/><feColorMatrix values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .05 0"/></filter>
  <style>
    .blink{{animation:b 1.1s steps(1) infinite}} @keyframes b{{50%{{opacity:0}}}}
    .pulse{{animation:p 3.2s ease-in-out infinite}} @keyframes p{{50%{{opacity:.55}}}}
    .sweep{{animation:s 6s linear infinite}} @keyframes s{{from{{transform:translateY(-40px)}}to{{transform:translateY({H}px)}}}}
  </style>
</defs>
<rect width="{W}" height="{H}" fill="url(#bg)"/>
<rect width="{W}" height="{H}" filter="url(#grain)"/>
<g stroke="#9fdcff" stroke-width=".7" fill="none" opacity=".22">{crack()}</g>
<g fill="url(#cloud)" opacity=".9">{''.join(dots)}</g>
<g class="pulse" filter="url(#glow)">
  <path d="{shard}" fill="url(#red)" opacity=".9"/>
  <path d="{facet}" stroke="#ffd9d2" stroke-width=".8" opacity=".7" fill="none"/>
  <g fill="#ff5a6a">{''.join(shard_dots)}</g>
</g>
<g font-family="{mono}" font-size="13" letter-spacing="3" fill="#5f7486">
  <text x="760" y="150">PROJECT SPLINTER  //  PERSONAL TWIN RESEARCH</text>
</g>
<line x1="760" y1="170" x2="1530" y2="170" stroke="#1d2a36"/>
<text x="752" y="275" font-family="{sans}" font-weight="200" font-size="112" letter-spacing="30" fill="#eef6fb">SPLINTER</text>
<text x="760" y="335" font-family="{sans}" font-weight="300" font-size="27" fill="#d9e6ee">Not a consciousness upload. <tspan fill="#ff3b4e">Yet.</tspan></text>
<text x="760" y="372" font-family="{sans}" font-weight="300" font-size="27" fill="#7f93a3">The first honest step towards one.<tspan class="blink" fill="#ff3b4e"> ▍</tspan></text>
<line x1="760" y1="410" x2="1530" y2="410" stroke="#1d2a36"/>
<g font-family="{mono}" font-size="12.5" letter-spacing="2.4" fill="#5f7486">
  <text x="760" y="438"><tspan fill="#ff3b4e">●</tspan> ONE PERSON   ·   OWN DATA ONLY   ·   ANSWERS AS OF ANY DATE   ·   ALWAYS DISCLOSED AS AI</text>
</g>
<rect class="sweep" x="0" y="0" width="{W}" height="40" fill="#7fe7ff" opacity=".025"/>
<rect width="{W}" height="{H}" fill="url(#scan)"/>
<rect x=".5" y=".5" width="{W-1}" height="{H-1}" fill="none" stroke="#16212b"/>
</svg>
"""


if __name__ == "__main__":
    out = Path(__file__).with_name("hero.svg")
    out.write_text(svg(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
