# Movie of the sliding dynamics from data/composite_pair.npz: the whole torus with
# fading trails on the left, and on the right a window that tracks the anyons.
# R = e1 (slides up), G = e2 (down-right), B = e3 (down-left), white = e1e2e3.
# Flux is drawn dim in the colour of its own type: type i is the edge where
# colour i is the odd one out, so a string matches the anyons it binds.

import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = "data/composite_pair.npz"
OUT = "img/composite_pair.mp4"
HEIGHT = 600          # pixels of both panels
ZOOM_SPAN = 96.0      # bond lengths shown in the tracking panel
DOT_FULL = 1          # anyon radius in pixels, left panel
DOT_ZOOM = 3          # anyon radius in pixels, right panel
TRAIL = 0.995         # per-frame decay of the trails in the left panel
TAIL = 20             # frames to keep rendering after the last anyon is gone
GAP = 8
FPS = 25
FLUXVAL = 150         # brightness of a flux edge, against 255 for an anyon
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)

def disk(r):
    return [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
            if dx * dx + dy * dy <= r * r]

d = np.load(SRC)
frames, fluxframes, xy, mid, counts = (d["frames"], d["fluxframes"], d["xy"],
                                       d["mid"], d["counts"])
LX, LY, NV, NE = int(d["LX"]), int(d["LY"]), int(d["NV"]), int(d["NE"])
WX, WY = float(d["WX"]), float(d["WY"])   # periods of the drawn torus in bond lengths

# left panel: the whole torus, fixed
sfull = HEIGHT / WY
WF = int(WX * sfull) // 2 * 2
fx = np.clip((xy[:, 0] * sfull).astype(int), 0, WF - 1)
fy = np.clip(HEIGHT - 1 - (xy[:, 1] * sfull).astype(int), 0, HEIGHT - 1)
mfx = np.clip((mid[:, 0] * sfull).astype(int), 0, WF - 1)
mfy = np.clip(HEIGHT - 1 - (mid[:, 1] * sfull).astype(int), 0, HEIGHT - 1)

# right panel: a ZOOM_SPAN box recentred each frame on the anyons
szoom, WZ = HEIGHT / ZOOM_SPAN, HEIGHT
def wrap(v, period):
    return (v + period / 2) % period - period / 2

def centre_of(pts):                      # circular mean, since the lattice is periodic
    out = []
    for k, period in ((0, WX), (1, WY)):
        a = 2 * np.pi * pts[:, k] / period
        out.append(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) * period / (2 * np.pi) % period)
    return out

def to_zoom(pts, cx, cy):
    dx, dy = wrap(pts[:, 0] - cx, WX), wrap(pts[:, 1] - cy, WY)
    keep = np.flatnonzero((np.abs(dx) < ZOOM_SPAN / 2) & (np.abs(dy) < ZOOM_SPAN / 2))
    return (keep, (dx[keep] * szoom + WZ / 2).astype(int),
            (HEIGHT / 2 - dy[keep] * szoom).astype(int))

W = WF + GAP + WZ
sten_f, sten_z, sten_flux = disk(DOT_FULL), disk(DOT_ZOOM), disk(2)

def stamp(img, ix, iy, sel, sten, x0, wmax, val, chan=None):
    for dx, dy in sten:
        yy = np.clip(iy[sel] + dy, 0, HEIGHT - 1)
        xx = np.clip(ix[sel] + dx, 0, wmax - 1) + x0
        if chan is None:
            img[yy, xx] = val
        else:
            img[yy, xx, chan] = val

alive = np.flatnonzero(counts[:, :3].sum(axis=1) > 0)
nframes = min(len(frames), (alive[-1] + 1 + TAIL) if len(alive) else len(frames))

ff = subprocess.Popen(
    ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, HEIGHT),
     "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
     OUT], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

img = np.zeros((HEIGHT, W, 3), dtype=np.uint8)
trail = np.zeros((HEIGHT, WF, 3), dtype=np.float32)
cx, cy = centre_of(d["seed_xy"])
for t in range(nframes):
    q = np.unpackbits(frames[t])[:3 * NV].reshape(NV, 3)
    ft = fluxframes[t]
    occ = q.any(axis=1)
    if occ.any():
        cx, cy = centre_of(xy[occ])
    vsub, zx, zy = to_zoom(xy, cx, cy)
    msub, mzx, mzy = to_zoom(mid, cx, cy)

    img[:] = 0
    img[:, WF:WF + GAP] = 24
    trail *= TRAIL
    for c in range(3):
        stamp(trail, fx, fy, q[:, c] == 1, sten_f, 0, WF, 255.0, c)
    img[:, :WF] = np.maximum(img[:, :WF], trail.astype(np.uint8))
    for c in range(3):
        isflux = ft == c + 1
        stamp(img, mfx, mfy, isflux, [(0, 0)], 0, WF, FLUXVAL, c)
        stamp(img, mzx, mzy, isflux[msub], sten_flux, WF + GAP, WZ, FLUXVAL, c)
    for c in range(3):
        stamp(img, zx, zy, (q[:, c] == 1)[vsub], sten_z, WF + GAP, WZ, 255, c)

    frame = Image.fromarray(img)
    dr = ImageDraw.Draw(frame)
    half = ZOOM_SPAN / 2 * sfull
    bx, by = cx * sfull, HEIGHT - 1 - cy * sfull
    dr.rectangle([bx - half, by - half, bx + half, by + half], outline=(130, 130, 130))
    for bd in ((0, 0, 300, 26), (0, HEIGHT - 26, 180, HEIGHT),
               (WF + GAP, 0, WF + GAP + 330, 26), (WF + GAP, HEIGHT - 98, WF + GAP + 130, HEIGHT)):
        dr.rectangle(bd, fill=(0, 0, 0))
    dr.text((8, 6), "t = %d   n = %d, %d, %d   flux = %d" % (t, *counts[t]),
            font=FONT, fill=(230, 230, 230))
    dr.text((8, HEIGHT - 24), "%d x %d cells, periodic" % (LX, LY), font=FONT, fill=(150, 150, 150))
    dr.text((WF + GAP + 8, 6), "%.0f x %.0f bond lengths, tracking the anyons" % (ZOOM_SPAN, ZOOM_SPAN),
            font=FONT, fill=(230, 230, 230))
    for k, (lab, col) in enumerate((("e1 up", (255, 80, 80)), ("e2 down-right", (80, 255, 80)),
                                    ("e3 down-left", (110, 110, 255)), ("e1e2e3", (255, 255, 255)),
                                    ("dim = its flux", (FLUXVAL, FLUXVAL, FLUXVAL)))):
        dr.text((WF + GAP + 8, HEIGHT - 24 - 18 * (4 - k)), lab, font=FONT, fill=col)
    ff.stdin.write(frame.tobytes())
ff.stdin.close()
ff.wait()
print("wrote %s  (%d of %d frames, %dx%d)" % (OUT, nframes, len(frames), W, HEIGHT))
