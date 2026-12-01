"""Worm's Garden Adventure 3D - step 5: lighting and Pillow textures.

What is new in this version
---------------------------
* Pillow generates two textures at start-up (stone for the walls, grass for the floor)
* every triangle corner gets a UV coordinate in world units, so textures tile at a
  fixed world size instead of stretching across a face
* the rasteriser interpolates u/z, v/z and 1/z, then divides - the standard
  perspective-correct texture interpolation
* shading = ambient + diffuse (already in step 4) now modulates the sampled texel
* C resets the camera, so you can always get back to the default view

Controls
--------
A / D or LEFT / RIGHT ....... orbit          W / S or UP / DOWN .. elevation
mouse wheel ................. zoom           P ... perspective / ortho
F5 .......................... render scale   C ... reset camera
R ........................... new maze       ESC . quit

Run:  python worm3d.py
"""

import math
import os
import random
import sys
import time

os.environ.setdefault("SDL_IME_SHOW_UI", "0")

import numpy as np
import pygame
from PIL import Image, ImageDraw

# -----------------------------------------------------------------------------
# Optional Numba fast path.
# The handbook allows Numba as an optional CPU optimisation. When it is installed
# the per-triangle fill runs as compiled machine code; when it is not, the exact
# same algorithm runs in NumPy and the program still works.
# -----------------------------------------------------------------------------
try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                    # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):                        # type: ignore
        def wrap(func):
            return func
        return wrap


@njit(cache=True, fastmath=True)
def raster_batch_numba(color, depth, screen, zs, uvs, shades, lut, persp, bilinear, ghost):
    """Fill many triangles: barycentric coverage, Z-buffer, pre-baked shaded texture.

    color   (H, W, 3) uint8      framebuffer
    depth   (H, W)    float32    Z-buffer
    screen  (T, 3, 2) float32    projected vertices
    zs      (T, 3)    float32    camera-space depth per vertex
    uvs     (T, 3, 2) float32    texture coordinates per vertex
    shades  (T,)      int32      which LUT row (lighting level) to use
    lut     (S, h, w, 3) uint8   texture pre-multiplied by S lighting levels
    """
    height = depth.shape[0]
    width = depth.shape[1]
    tex_h = lut.shape[1]
    tex_w = lut.shape[2]
    count = screen.shape[0]

    for t in range(count):
        ax = screen[t, 0, 0]
        ay = screen[t, 0, 1]
        bx = screen[t, 1, 0]
        by = screen[t, 1, 1]
        cx = screen[t, 2, 0]
        cy = screen[t, 2, 1]

        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        inv_area = 1.0 / area

        minx = ax
        if bx < minx:
            minx = bx
        if cx < minx:
            minx = cx
        maxx = ax
        if bx > maxx:
            maxx = bx
        if cx > maxx:
            maxx = cx
        miny = ay
        if by < miny:
            miny = by
        if cy < miny:
            miny = cy
        maxy = ay
        if by > maxy:
            maxy = by
        if cy > maxy:
            maxy = cy

        x0 = int(minx)
        x1 = int(maxx) + 1
        y0 = int(miny)
        y1 = int(maxy) + 1
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > width - 1:
            x1 = width - 1
        if y1 > height - 1:
            y1 = height - 1
        if x1 < x0 or y1 < y0:
            continue

        za = zs[t, 0]
        zb = zs[t, 1]
        zc = zs[t, 2]
        if za < 1e-6 or zb < 1e-6 or zc < 1e-6:
            continue
        i0 = 1.0 / za
        i1 = 1.0 / zb
        i2 = 1.0 / zc

        u0 = uvs[t, 0, 0]
        v0 = uvs[t, 0, 1]
        u1 = uvs[t, 1, 0]
        v1 = uvs[t, 1, 1]
        u2 = uvs[t, 2, 0]
        v2 = uvs[t, 2, 1]
        shade = shades[t]

        for y in range(y0, y1 + 1):
            py = y + 0.5
            for x in range(x0, x1 + 1):
                px = x + 0.5
                w0 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * inv_area
                if w0 < -1e-6:
                    continue
                w1 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * inv_area
                if w1 < -1e-6:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-6:
                    continue

                if persp:
                    invz = w0 * i0 + w1 * i1 + w2 * i2
                    if invz <= 1e-9:
                        continue
                    d = 1.0 / invz
                else:
                    d = w0 * za + w1 * zb + w2 * zc

                if d >= depth[y, x]:
                    continue
                depth[y, x] = d

                if persp:
                    iz = 1.0 / invz
                    u = (w0 * u0 * i0 + w1 * u1 * i1 + w2 * u2 * i2) * iz
                    v = (w0 * v0 * i0 + w1 * v1 * i1 + w2 * v2 * i2) * iz
                else:
                    u = w0 * u0 + w1 * u1 + w2 * u2
                    v = w0 * v0 + w1 * v1 + w2 * v2

                u = u - math.floor(u)
                v = v - math.floor(v)

                if bilinear == 1:
                    # 4-tap bilinear filter over the texture.
                    # NB: the tap indices must NOT reuse x0/y0/x1/y1 - those are the
                    # bounding-box limits of the pixel loop above.
                    fx = u * tex_w - 0.5
                    fy = v * tex_h - 0.5
                    tx0 = int(math.floor(fx))
                    ty0 = int(math.floor(fy))
                    ax2 = fx - tx0
                    ay2 = fy - ty0
                    tx1 = (tx0 + 1) % tex_w
                    ty1 = (ty0 + 1) % tex_h
                    tx0 = tx0 % tex_w
                    ty0 = ty0 % tex_h
                    for ch in range(3):
                        c00 = lut[shade, ty0, tx0, ch]
                        c10 = lut[shade, ty0, tx1, ch]
                        c01 = lut[shade, ty1, tx0, ch]
                        c11 = lut[shade, ty1, tx1, ch]
                        top = c00 + (c10 - c00) * ax2
                        bottom = c01 + (c11 - c01) * ax2
                        value = int(top + (bottom - top) * ay2 + 0.5)
                        if ghost == 1:
                            value = (int(color[y, x, ch]) + value) >> 1
                        color[y, x, ch] = value
                else:
                    tx = int(u * tex_w)
                    ty = int(v * tex_h)
                    if tx < 0:
                        tx = 0
                    elif tx >= tex_w:
                        tx = tex_w - 1
                    if ty < 0:
                        ty = 0
                    elif ty >= tex_h:
                        ty = tex_h - 1

                    if ghost == 1:
                        color[y, x, 0] = (int(color[y, x, 0]) + lut[shade, ty, tx, 0]) >> 1
                        color[y, x, 1] = (int(color[y, x, 1]) + lut[shade, ty, tx, 1]) >> 1
                        color[y, x, 2] = (int(color[y, x, 2]) + lut[shade, ty, tx, 2]) >> 1
                    else:
                        color[y, x, 0] = lut[shade, ty, tx, 0]
                        color[y, x, 1] = lut[shade, ty, tx, 1]
                        color[y, x, 2] = lut[shade, ty, tx, 2]

# =============================================================================
# SETTINGS
# =============================================================================
WIDTH, HEIGHT = 1100, 700
FOV_Y_DEG = 60.0
NEAR = 0.05

COLS, ROWS = 23, 15
CELL = 1.0
WALL_H = 1.20
WALL_T = 8.0 / 50.0

START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

RENDER_SCALES = [0.25, 0.35, 0.5, 0.7, 0.85, 1.0]
DEFAULT_SCALE = 2  # 0.5 by default: the software renderer is fill-rate bound

# Adaptive quality: on an unknown machine the renderer measures its own frame time
# and moves up and down this list so the demo stays smooth without anyone pressing F5.
AUTO_QUALITY = True
TARGET_MS = 28.0          # aim at ~35 fps of 3D rendering time
AUTO_WINDOW = 14          # frames averaged
AUTO_COOLDOWN = 1.2       # seconds between quality changes

LIGHT_DIR = np.array([0.42, 1.00, 0.35], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.44
DIFFUSE = 0.56

WATER_COUNT = 9
WATER_RADIUS = 0.30              # 13 px / 50, slightly enlarged so it reads
APPLE_VALUES = (50, 50, 50, 100)  # three silver + one gold, as in the 2D game
APPLE_RADIUS = 0.16
APPLE_HEIGHT = 0.34
BIRD_HEIGHT = 0.55
BIRD_SPEED = 1.5
BIRD_RADIUS = 0.20

FOG_LEVELS = [0.0, 0.020, 0.045, 0.080]
FOG_COLOUR = np.array([150.0, 182.0, 198.0], dtype=np.float32)
MAX_PARTICLES = 220
SPARK_INTERVAL = 0.035

STONE_TILE = 1.0      # one texture repeat per world unit on the walls
GRASS_TILE = 3.0      # one repeat every three units on the floor

# ---- the player: a segmented worm, scaled from the 2D game (CELL = 50 px) ----
WORM_RADIUS = 11.0 / 50.0        # 0.22 world units
WORM_SPEED = 230.0 / 50.0        # 4.6 units / second
GRAVITY = 9.5
JUMP_SPEED = 4.2                 # peak ~0.93 units, flight ~0.88 s
AIRBORNE_HEIGHT = 0.06           # above this the worm counts as being in the air
SEG_RADII = (0.22, 0.185, 0.150, 0.120, 0.095)
SEG_SPACING = 0.26

# ---- butterfly mode (Part B gameplay extension) ---------------------------
FLY_HEIGHT = 1.80        # above the 1.20 walls
DIVE_TIME = 0.60         # how long SPACE keeps it near the ground
FLY_SPEED = 6.2          # a bit faster than walking
NO_AUTO_KEYS = False

SKY_TOP = np.array([86, 140, 190], dtype=np.float32)
SKY_BOTTOM = np.array([176, 205, 214], dtype=np.float32)

TEX_SIZE = 64                  # power of two: the sampler can use a bit mask
TEX_MASK = TEX_SIZE - 1
SHADE_LEVELS = 16              # pre-baked lighting steps (see to_shade_lut)

# default camera
DEF_YAW = math.radians(35.0)
DEF_ELEV = math.radians(40.0)
DEF_DIST = max(COLS, ROWS) * 0.72

# =============================================================================
# TEXTURES  (Pillow, generated at start-up - no external image files needed)
# =============================================================================
def make_stone_texture(size=TEX_SIZE):
    rng = random.Random(7)
    img = Image.new("RGB", (size, size), (150, 154, 158))
    draw = ImageDraw.Draw(img)
    row_h = 16
    for row in range(size // row_h):
        offset = (row % 2) * 16
        y0 = row * row_h
        for bx in range(-16, size, 32):
            x0 = bx + offset
            shade = rng.randint(-12, 10)
            base = tuple(max(0, min(255, c + shade)) for c in (152, 156, 160))
            draw.rectangle((x0 + 2, y0 + 2, x0 + 29, y0 + row_h - 3), fill=base)
            draw.line((x0 + 2, y0 + 2, x0 + 29, y0 + 2), fill=(186, 189, 191))
            draw.line((x0 + 2, y0 + row_h - 3, x0 + 29, y0 + row_h - 3),
                      fill=(96, 100, 104))
    for _ in range(600):
        x, y = rng.randrange(size), rng.randrange(size)
        c = rng.randint(-14, 14)
        px = img.getpixel((x, y))
        img.putpixel((x, y), tuple(max(0, min(255, v + c)) for v in px))
    return np.asarray(img, dtype=np.uint8)


def make_grass_texture(size=TEX_SIZE):
    rng = random.Random(12)
    img = Image.new("RGB", (size, size), (74, 132, 78))
    draw = ImageDraw.Draw(img)
    for _ in range(420):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randint(3, 9)
        tone = rng.choice([(66, 118, 70), (80, 142, 84), (88, 150, 90), (60, 110, 66)])
        draw.ellipse((x - r, y - r, x + r, y + r), fill=tone)
    for _ in range(700):
        x, y = rng.randrange(size), rng.randrange(size)
        tone = rng.choice([(58, 104, 62), (90, 152, 92), (104, 166, 100)])
        draw.line((x, y, x + rng.randint(-2, 2), y - rng.randint(4, 9)), fill=tone)
    return np.asarray(img, dtype=np.uint8)


def _nearest_scale(value):
    """Closest entry of RENDER_SCALES to a requested scale."""
    best = 0
    for i, scale in enumerate(RENDER_SCALES):
        if abs(scale - value) < abs(RENDER_SCALES[best] - value):
            best = i
    return best


def to_shade_lut(pil_img, levels=SHADE_LEVELS):
    """Pre-bake the lighting into the texture.

    Instead of multiplying every texel by the surface intensity at run time (one
    float multiply plus a cast per pixel), the same texture is stored at `levels`
    brightness steps. A triangle then carries one small integer "shade index" and
    the per-pixel work is a single lookup: lut[shade, ty, tx].
    """
    base = np.asarray(pil_img, dtype=np.float32)
    lut = np.empty((levels, base.shape[0], base.shape[1], 3), dtype=np.uint8)
    for i in range(levels):
        shade = 0.28 + 0.72 * (i / max(1, levels - 1))
        lut[i] = np.clip(base * shade, 0, 255).astype(np.uint8)
    return lut


def shade_index(intensity):
    """Map a 0..1 intensity to a row of the LUT."""
    scaled = (np.asarray(intensity, dtype=np.float32) - 0.28) / 0.72
    return np.clip(scaled * (SHADE_LEVELS - 1), 0, SHADE_LEVELS - 1).astype(np.int32)


def make_water_texture(size=TEX_SIZE):
    """Concentric ripples; the disc is drawn flat on the floor."""
    img = Image.new("RGB", (size, size), (10, 92, 158))
    draw = ImageDraw.Draw(img)
    centre = size // 2
    for radius in range(centre, 0, -4):
        t = radius / centre
        colour = (int(10 + 44 * (1 - t)), int(92 + 86 * (1 - t)),
                  int(158 + 70 * (1 - t)))
        draw.ellipse((centre - radius, centre - radius,
                      centre + radius, centre + radius), fill=colour)
    return img


def solid_texture(color, size=TEX_SIZE):
    """A flat colour texture; the worm, its eyes and the fruit use these."""
    return Image.new("RGB", (size, size), color)


def orient_outward(tris, uvs):
    """Make every triangle normal point away from the object centre."""
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = np.einsum("ij,ij->i", normal, tris.mean(axis=1)) < 0.0
    if np.any(flip):
        tris = tris.copy()
        uvs = uvs.copy()
        tris[flip] = tris[flip][:, [0, 2, 1]]
        uvs[flip] = uvs[flip][:, [0, 2, 1]]
    return tris, uvs


def disc_triangles(radius=1.0, segments=10):
    """A flat disc on y = 0 (used for the worm's shadow)."""
    verts = [(0.0, 0.0, 0.0)]
    uvs = [(0.5, 0.5)]
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        verts.append((math.cos(angle) * radius, 0.0, math.sin(angle) * radius))
        uvs.append((0.5 + 0.5 * math.cos(angle), 0.5 + 0.5 * math.sin(angle)))
    tris, tri_uvs = [], []
    for i in range(1, segments + 1):
        tris.append((0, i + 1, i))
        tri_uvs.append((uvs[0], uvs[i + 1], uvs[i]))
    v = np.array(verts, dtype=np.float64)
    t = np.array(tris, dtype=np.int32)
    return v[t].reshape(-1, 3, 3), np.array(tri_uvs, dtype=np.float32)


def butterfly_wing(fore=(0.32, 0.22), aft=(0.21, 0.16), segments=12):
    """One half of the butterfly: a big fore wing and a smaller hind wing.

    Both lobes are built from x = 0 (the body centre line) outwards, so the wing
    touches the body along its whole root and the two lobes overlap at the waist -
    no gap, and it reads as one piece like a real butterfly.
    """
    tris = []

    def lobe(centre_z, rx, rz):
        centre = np.array([rx, 0.0, centre_z])          # root sits on the body
        rim = [np.array([rx + rx * math.cos(2.0 * math.pi * i / segments), 0.0,
                         centre_z + rz * math.sin(2.0 * math.pi * i / segments)])
               for i in range(segments)]
        for i in range(segments):
            tris.append((centre, rim[i], rim[(i + 1) % segments]))

    # fore lobe pushed forward, hind lobe overlapping it at the waist
    lobe(fore[1] * 0.80, fore[0], fore[1])     # spans z ~ [-0.04, 0.40]
    lobe(-aft[1] * 0.55, aft[0], aft[1])       # spans z ~ [-0.25, 0.07]
    out = np.array(tris, dtype=np.float64)
    normal = np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0])
    flip = normal[:, 1] < 0.0                        # keep every face pointing up
    if np.any(flip):
        out[flip] = out[flip][:, [0, 2, 1]]
    return out


def pointer_triangles(radius=0.40, height=0.80):
    """A small downward-pointing pyramid used as the player marker."""
    apex = np.array([0.0, -height * 0.5, 0.0])
    ring = []
    for i in range(4):
        angle = 2.0 * math.pi * i / 4 + math.pi / 4
        ring.append(np.array([math.cos(angle) * radius, height * 0.5,
                              math.sin(angle) * radius]))
    tris = [np.array([apex, ring[i], ring[(i + 1) % 4]]) for i in range(4)]
    tris.append(np.array([ring[0], ring[1], ring[2]]))
    tris.append(np.array([ring[0], ring[2], ring[3]]))
    return np.array(tris, dtype=np.float64)


def sphere_triangles(radius=1.0, stacks=4, slices=6):
    """A UV sphere as (T,3,3) triangles plus (T,3,2) texture coordinates."""
    verts, uvs = [], []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        y = math.cos(phi) * radius
        ring = math.sin(phi) * radius
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            verts.append((math.cos(theta) * ring, y, math.sin(theta) * ring))
            uvs.append((j / slices, i / stacks))
    stride = slices + 1
    tris, tri_uvs = [], []
    for i in range(stacks):
        for j in range(slices):
            p0 = i * stride + j
            p1 = p0 + 1
            p2 = (i + 1) * stride + j
            p3 = p2 + 1
            if i != 0:
                tris.append((p0, p2, p1))
                tri_uvs.append((uvs[p0], uvs[p2], uvs[p1]))
            if i != stacks - 1:
                tris.append((p1, p2, p3))
                tri_uvs.append((uvs[p1], uvs[p2], uvs[p3]))
    v = np.array(verts, dtype=np.float64)
    t = np.array(tris, dtype=np.int32)
    tris_out = v[t].reshape(-1, 3, 3)
    uvs_out = np.array(tri_uvs, dtype=np.float32)
    return orient_outward(tris_out, uvs_out)


# =============================================================================
# MAZE
# =============================================================================
DIRECTIONS = {"N": (0, -1, "S"), "E": (1, 0, "W"), "S": (0, 1, "N"), "W": (-1, 0, "E")}


class Maze:
    def __init__(self, cols, rows, seed=None):
        self.cols, self.rows = cols, rows
        self.walls = {d: [[True] * cols for _ in range(rows)] for d in DIRECTIONS}
        self.generate(random.Random(seed))

    def generate(self, rng):
        cols, rows = self.cols, self.rows
        visited = [[False] * cols for _ in range(rows)]
        stack = [START_CELL]
        visited[START_CELL[1]][START_CELL[0]] = True
        while stack:
            x, y = stack[-1]
            options = []
            for direction, (dx, dy, opposite) in DIRECTIONS.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < cols and 0 <= ny < rows and not visited[ny][nx]:
                    options.append((nx, ny, direction, opposite))
            if options:
                nx, ny, direction, opposite = rng.choice(options)
                self.walls[direction][y][x] = False
                self.walls[opposite][ny][nx] = False
                visited[ny][nx] = True
                stack.append((nx, ny))
            else:
                stack.pop()
        self.walls["W"][START_CELL[1]][START_CELL[0]] = False
        self.walls["E"][FINISH_CELL[1]][FINISH_CELL[0]] = False

    def has_wall(self, col, row, direction):
        return self.walls[direction][row][col]


def wall_runs(maze):
    runs = []
    cols, rows = maze.cols, maze.rows
    half_h = WALL_H / 2.0

    for row in range(rows):
        col = 0
        while col < cols:
            if not maze.has_wall(col, row, "N"):
                col += 1
                continue
            start = col
            while col + 1 < cols and maze.has_wall(col + 1, row, "N"):
                col += 1
            length = col - start + 1
            runs.append(((start + length / 2.0, half_h, row),
                         (length * CELL, WALL_H, WALL_T)))
            col += 1

    for col in range(cols):
        row = 0
        while row < rows:
            if not maze.has_wall(col, row, "W"):
                row += 1
                continue
            start = row
            while row + 1 < rows and maze.has_wall(col, row + 1, "W"):
                row += 1
            length = row - start + 1
            runs.append(((col, half_h, start + length / 2.0),
                         (WALL_T, WALL_H, length * CELL)))
            row += 1

    col = cols - 1
    row = 0
    while row < rows:
        if not maze.has_wall(col, row, "E"):
            row += 1
            continue
        start = row
        while row + 1 < rows and maze.has_wall(col, row + 1, "E"):
            row += 1
        length = row - start + 1
        runs.append(((cols, half_h, start + length / 2.0),
                     (WALL_T, WALL_H, length * CELL)))
        row += 1

    row = rows - 1
    col = 0
    while col < cols:
        if not maze.has_wall(col, row, "S"):
            col += 1
            continue
        start = col
        while col + 1 < cols and maze.has_wall(col + 1, row, "S"):
            col += 1
        length = col - start + 1
        runs.append(((start + length / 2.0, half_h, rows),
                     (length * CELL, WALL_H, WALL_T)))
        col += 1
    return runs


def box_triangles(centre, size):
    """12 triangles of an axis-aligned box with outward normals."""
    cx, cy, cz = centre
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    c = np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ], dtype=np.float64)
    quads = [(4, 5, 6, 7), (1, 0, 3, 2), (0, 4, 7, 3),
             (5, 1, 2, 6), (4, 0, 1, 5), (3, 7, 6, 2)]
    tris = []
    for a, b, cc, d in quads:
        tris.append((c[a], c[b], c[cc]))
        tris.append((c[a], c[cc], c[d]))
    tris = np.array(tris, dtype=np.float64)

    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    to_out = tris.mean(axis=1) - np.array(centre, dtype=np.float64)
    flip = np.einsum("ij,ij->i", normal, to_out) < 0.0
    if np.any(flip):
        tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def floor_triangles(x0, z0, width, depth):
    y = 0.0
    v = np.array([[x0, y, z0], [x0 + width, y, z0],
                  [x0 + width, y, z0 + depth], [x0, y, z0 + depth]], dtype=np.float64)
    return np.array([[v[0], v[3], v[2]], [v[0], v[2], v[1]]], dtype=np.float64)


def auto_uv(tris, tile):
    """UV per triangle corner, in world units divided by the tile size.

    The face is projected onto the plane it is most perpendicular to, so a wall
    never gets a stretched texture no matter how long the prism is.
    """
    tris = np.asarray(tris, dtype=np.float64)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    dominant = np.argmax(np.abs(n), axis=1)
    uvs = np.zeros((tris.shape[0], 3, 2), dtype=np.float32)
    for axis in (0, 1, 2):
        sel = dominant == axis
        if not np.any(sel):
            continue
        if axis == 0:                       # normal along X: use (Z, Y)
            uvs[sel, :, 0] = tris[sel, :, 2]
            uvs[sel, :, 1] = -tris[sel, :, 1]
        elif axis == 1:                     # normal along Y: use (X, Z)
            uvs[sel, :, 0] = tris[sel, :, 0]
            uvs[sel, :, 1] = tris[sel, :, 2]
        else:                               # normal along Z: use (X, Y)
            uvs[sel, :, 0] = tris[sel, :, 0]
            uvs[sel, :, 1] = -tris[sel, :, 1]
    return (uvs / float(tile)).astype(np.float32)


# =============================================================================
# 3D MATH
# =============================================================================
def normalize(v, fallback=(0.0, 0.0, 1.0)):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-9:
        return fallback
    return (v[0] / n, v[1] / n, v[2] / n)


def view_matrix(eye, target):
    fx, fy, fz = normalize((target[0] - eye[0], target[1] - eye[1],
                            target[2] - eye[2]))
    rx, ry, rz = normalize((fz, 0.0, -fx))
    ux = fy * rz - fz * ry
    uy = fz * rx - fx * rz
    uz = fx * ry - fy * rx
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = (rx, ry, rz)
    m[1, :3] = (ux, uy, uz)
    m[2, :3] = (fx, fy, fz)
    m[0, 3] = -(rx * eye[0] + ry * eye[1] + rz * eye[2])
    m[1, 3] = -(ux * eye[0] + uy * eye[1] + uz * eye[2])
    m[2, 3] = -(fx * eye[0] + fy * eye[1] + fz * eye[2])
    return m


def transform_points(m, pts):
    pts = np.asarray(pts, dtype=np.float64)
    hom = np.ones((pts.shape[0], 4), dtype=np.float64)
    hom[:, :3] = pts.reshape(-1, 3)
    return (hom @ m.T)[:, :3]


# =============================================================================
# SOFTWARE RENDERER
# =============================================================================
class Renderer:
    def __init__(self, width, height):
        self.width = self.height = 0
        self.color = None
        self.depth = None
        self.sky = None
        self.use_numba = HAVE_NUMBA
        self.bilinear = False
        self.ghost = False
        self.collect_edges = False
        self.edges = []
        self.resize(width, height)

    def resize(self, width, height):
        width, height = max(1, int(width)), max(1, int(height))
        if width == self.width and height == self.height:
            return
        self.width, self.height = width, height
        self.color = np.zeros((height, width, 3), dtype=np.uint8)
        self.depth = np.full((height, width), np.inf, dtype=np.float32)
        t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        row = SKY_TOP[None, :] * (1.0 - t) + SKY_BOTTOM[None, :] * t
        self.sky = np.repeat(row[:, None, :], width, axis=1).astype(np.uint8)

    def begin(self, view, mode, focal, ppu, eye):
        self.view = view
        self.mode = mode
        self.focal = focal
        self.ppu = ppu
        self.eye = np.asarray(eye, dtype=np.float64)
        self.color[:] = self.sky
        self.depth.fill(np.inf)
        self.submitted = self.drawn = self.pixels = 0

    # ------------------------------------------------------------------ draw
    def draw(self, tris, uvs, lut, shades):
        """tris (T,3,3) world, uvs (T,3,2), lut (S,h,w,3) uint8, shades (T,) int32."""
        tris = np.asarray(tris, dtype=np.float64)
        if len(tris) == 0:
            return
        self.submitted += len(tris)

        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        to_eye = self.eye[None, :] - tris.mean(axis=1)
        facing = np.einsum("ij,ij->i", normal, to_eye) > 0.0

        cam = transform_points(self.view, tris.reshape(-1, 3)).reshape(-1, 3, 3)
        z = cam[:, :, 2]
        keep = facing & (z.max(axis=1) > NEAR)
        idx = np.nonzero(keep)[0]
        if idx.size == 0:
            return

        cam, z = cam[idx], z[idx]
        uv = np.asarray(uvs, dtype=np.float32)[idx]
        shade_ids = np.asarray(shades, dtype=np.int32)[idx]

        zc = np.maximum(z, 1e-5)
        if self.mode == "persp":
            sx = self.width / 2.0 + self.focal * cam[:, :, 0] / zc
            sy = self.height / 2.0 - self.focal * cam[:, :, 1] / zc
        else:
            sx = self.width / 2.0 + self.ppu * cam[:, :, 0]
            sy = self.height / 2.0 - self.ppu * cam[:, :, 1]
        screen = np.stack([sx, sy], axis=2)

        on_screen = ((screen[:, :, 0].max(axis=1) >= 0) &
                     (screen[:, :, 0].min(axis=1) < self.width) &
                     (screen[:, :, 1].max(axis=1) >= 0) &
                     (screen[:, :, 1].min(axis=1) < self.height))

        crossing = z.min(axis=1) < NEAR
        plain = np.nonzero(on_screen & ~crossing)[0]
        if plain.size:
            self._render_batch(screen[plain], z[plain], uv[plain], shade_ids[plain],
                               lut)
        for k in np.nonzero(on_screen & crossing)[0]:
            for clipped, clipped_uv in self._clip_near(cam[k], uv[k]):
                sc = self._project(clipped)
                self._render_batch(sc[None], clipped[:, 2][None],
                                   clipped_uv[None], shade_ids[k:k + 1], lut)

    # ------------------------------------------------------------------ batch
    def _render_batch(self, screen, z, uv, shades, lut):
        if len(screen) == 0:
            return
        if self.collect_edges:
            for tri in screen:
                self.edges.append((tri[0][0], tri[0][1], tri[1][0], tri[1][1]))
                self.edges.append((tri[1][0], tri[1][1], tri[2][0], tri[2][1]))
                self.edges.append((tri[2][0], tri[2][1], tri[0][0], tri[0][1]))
        # The bilinear filter is implemented in the NumPy rasteriser: keeping one
        # sampling path means the toggle always produces the same, tested result.
        if self.use_numba and not self.bilinear:
            raster_batch_numba(
                self.color, self.depth,
                np.ascontiguousarray(screen, dtype=np.float32),
                np.ascontiguousarray(z, dtype=np.float32),
                np.ascontiguousarray(uv, dtype=np.float32),
                np.ascontiguousarray(shades, dtype=np.int32),
                np.ascontiguousarray(lut, dtype=np.uint8),
                self.mode == "persp",
                1 if self.bilinear else 0,
                1 if self.ghost else 0,
            )
            self.drawn += int(len(screen))
        else:
            # front-to-back order: nearer triangles fill the Z-buffer first and
            # the far ones are rejected almost immediately
            order = np.argsort(z.mean(axis=1))
            for i in order:
                self._raster(screen[i], z[i], uv[i], lut, shades[i])

    def warmup_numba(self):
        """Compile the kernel once, on a triangle that covers a few pixels."""
        raster_batch_numba(
            self.color, self.depth,
            np.array([[[10.0, 10.0], [40.0, 12.0], [20.0, 40.0]]], dtype=np.float32),
            np.array([[5.0, 5.0, 5.0]], dtype=np.float32),
            np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=np.float32),
            np.array([SHADE_LEVELS - 1], dtype=np.int32),
            to_shade_lut(make_stone_texture()),
            True,
            0,
            0,
        )

    def _project(self, tri_cam):
        z = np.maximum(tri_cam[:, 2], 1e-5)
        if self.mode == "persp":
            sx = self.width / 2.0 + self.focal * tri_cam[:, 0] / z
            sy = self.height / 2.0 - self.focal * tri_cam[:, 1] / z
        else:
            sx = self.width / 2.0 + self.ppu * tri_cam[:, 0]
            sy = self.height / 2.0 - self.ppu * tri_cam[:, 1]
        return np.stack([sx, sy], axis=1)

    @staticmethod
    def _clip_near(tri_cam, tri_uv):
        poly, poly_uv = [], []
        for i in range(3):
            a, b = tri_cam[i], tri_cam[(i + 1) % 3]
            ua, ub = tri_uv[i], tri_uv[(i + 1) % 3]
            a_in, b_in = a[2] >= NEAR, b[2] >= NEAR
            if a_in:
                poly.append(a)
                poly_uv.append(ua)
            if a_in != b_in:
                t = (NEAR - a[2]) / (b[2] - a[2])
                poly.append(a + t * (b - a))
                poly_uv.append(ua + t * (ub - ua))
        out = []
        for i in range(1, len(poly) - 1):
            out.append((np.array([poly[0], poly[i], poly[i + 1]]),
                        np.array([poly_uv[0], poly_uv[i], poly_uv[i + 1]],
                                 dtype=np.float32)))
        return out

    # ----------------------------------------------------------------- raster
    def _raster(self, screen, z, uv, lut, shade):
        """Fill one triangle.

        The barycentric test runs over the screen bounding box, but everything
        after it (depth, texture coordinates, sampling) runs only on the pixels
        that actually passed - that keeps the big temporary arrays small.
        The colour is read from the pre-baked lighting LUT: one lookup per pixel.
        """
        width, height = self.width, self.height
        x0 = max(0, int(math.floor(float(screen[:, 0].min()))))
        x1 = min(width - 1, int(math.ceil(float(screen[:, 0].max()))))
        y0 = max(0, int(math.floor(float(screen[:, 1].min()))))
        y1 = min(height - 1, int(math.ceil(float(screen[:, 1].max()))))
        if x1 < x0 or y1 < y0:
            return
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= 2:
            return

        ax, ay = float(screen[0][0]), float(screen[0][1])
        bx, by = float(screen[1][0]), float(screen[1][1])
        cx, cy = float(screen[2][0]), float(screen[2][1])
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            return
        inv_area = np.float32(1.0 / area)

        a0c = np.float32((by - cy) * inv_area)
        b0c = np.float32((cx - bx) * inv_area)
        g0c = np.float32(-bx * a0c - by * b0c)
        a1c = np.float32((cy - ay) * inv_area)
        b1c = np.float32((ax - cx) * inv_area)
        g1c = np.float32(-cx * a1c - cy * b1c)

        px = np.arange(x0, x1 + 1, dtype=np.float32) + np.float32(0.5)
        py = (np.arange(y0, y1 + 1, dtype=np.float32) + np.float32(0.5))[:, None]
        w0 = px[None, :] * a0c + (py * b0c + g0c)
        w1 = px[None, :] * a1c + (py * b1c + g1c)
        eps = np.float32(-1e-6)
        inside = (w0 >= eps) & (w1 >= eps) & ((w0 + w1) <= np.float32(1.0 - 1e-6))
        rows, cols = np.nonzero(inside)
        if rows.size == 0:
            return
        if self.ghost:
            # nothing to discard: the ghost pass blends instead (see the write below)
            pass

        a0 = w0[rows, cols]
        a1 = w1[rows, cols]
        del w0, w1, inside, px, py

        za, zb, zc = float(z[0]), float(z[1]), float(z[2])
        if self.mode == "persp":
            i0, i1, i2 = (np.float32(1.0 / za), np.float32(1.0 / zb),
                          np.float32(1.0 / zc))
            invz = a0 * (i0 - i2) + a1 * (i1 - i2) + i2
            depth = np.float32(1.0) / np.maximum(invz, np.float32(1e-9))
        else:
            i0, i1, i2 = np.float32(za), np.float32(zb), np.float32(zc)
            invz = None
            depth = a0 * (i0 - i2) + a1 * (i1 - i2) + i2

        flat = (rows + y0) * width + (cols + x0)
        depth_flat = self.depth.reshape(-1)
        keep = depth < depth_flat[flat]
        if not keep.any():
            return
        if not keep.all():
            flat = flat[keep]
            a0 = a0[keep]
            a1 = a1[keep]
            depth = depth[keep]
            invz = invz[keep] if invz is not None else None

        u0, v0 = float(uv[0][0]), float(uv[0][1])
        u1, v1 = float(uv[1][0]), float(uv[1][1])
        u2, v2 = float(uv[2][0]), float(uv[2][1])
        if self.mode == "persp":
            iz = np.float32(1.0) / np.maximum(invz, np.float32(1e-9))
            uu0, uu1, uu2 = (np.float32(u0 / za), np.float32(u1 / zb),
                             np.float32(u2 / zc))
            vv0, vv1, vv2 = (np.float32(v0 / za), np.float32(v1 / zb),
                             np.float32(v2 / zc))
            u = (a0 * (uu0 - uu2) + a1 * (uu1 - uu2) + uu2) * iz
            v = (a0 * (vv0 - vv2) + a1 * (vv1 - vv2) + vv2) * iz
        else:
            u = a0 * np.float32(u0 - u2) + a1 * np.float32(u1 - u2) + np.float32(u2)
            v = a0 * np.float32(v0 - v2) + a1 * np.float32(v1 - v2) + np.float32(v2)

        if self.bilinear:
            # sample the four surrounding texels and blend them
            fx = u * TEX_SIZE - 0.5
            fy = v * TEX_SIZE - 0.5
            x0 = np.floor(fx).astype(np.int32)
            y0 = np.floor(fy).astype(np.int32)
            tx = (fx - x0)[:, None]
            ty = (fy - y0)[:, None]
            x0m, x1m = x0 & TEX_MASK, (x0 + 1) & TEX_MASK
            y0m, y1m = y0 & TEX_MASK, (y0 + 1) & TEX_MASK
            c00 = lut[shade, y0m, x0m].astype(np.float32)
            c10 = lut[shade, y0m, x1m].astype(np.float32)
            c01 = lut[shade, y1m, x0m].astype(np.float32)
            c11 = lut[shade, y1m, x1m].astype(np.float32)
            top = c00 * (1.0 - tx) + c10 * tx
            bottom = c01 * (1.0 - tx) + c11 * tx
            texel = (top * (1.0 - ty) + bottom * ty).astype(np.uint8)
        else:
            tx = (u * TEX_SIZE).astype(np.int32) & TEX_MASK
            ty = (v * TEX_SIZE).astype(np.int32) & TEX_MASK
            texel = lut[shade, ty, tx]

        if self.ghost:
            # 50 % alpha: average the new texel with what is already in the buffer
            old_pixels = self.color.reshape(-1, 3)[flat].astype(np.uint16)
            blended = ((old_pixels + texel.astype(np.uint16)) >> 1).astype(np.uint8)
            self.color.reshape(-1, 3)[flat] = blended
        else:
            self.color.reshape(-1, 3)[flat] = texel
        depth_flat[flat] = depth
        self.drawn += 1
        self.pixels += int(flat.size)


# =============================================================================
# APP
# =============================================================================
class App:
    def __init__(self, safe=False, window=None, scale=None):
        pygame.init()
        try:
            pygame.key.stop_text_input()
        except AttributeError:
            pass
        pygame.display.set_caption("Worm's Garden Adventure 3D")

        # keep the window inside the desktop, whatever machine this runs on
        if window is None:
            info = pygame.display.Info()
            win_w = min(WIDTH, int(info.current_w * 0.86))
            win_h = min(HEIGHT, int(info.current_h * 0.82))
            window = (max(640, win_w), max(420, win_h))
        self.screen = pygame.display.set_mode(tuple(window), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 19)
        self.small = pygame.font.SysFont("consolas", 15)
        self.big = pygame.font.SysFont("consolas", 34, bold=True)
        self.name_font = pygame.font.SysFont("consolas", 26, bold=True)

        self.stone_lut = to_shade_lut(make_stone_texture())
        self.grass_lut = to_shade_lut(make_grass_texture())
        self.worm_lut = to_shade_lut(solid_texture((96, 200, 84)))
        self.eye_lut = to_shade_lut(solid_texture((250, 250, 250)))
        self.pupil_lut = to_shade_lut(solid_texture((24, 24, 30)))
        self.shadow_lut = to_shade_lut(solid_texture((26, 46, 30)))
        self.beacon_lut = to_shade_lut(solid_texture((255, 226, 90)))
        self.apple_red_lut = to_shade_lut(solid_texture((212, 46, 52)))
        self.apple_gold_lut = to_shade_lut(solid_texture((255, 196, 34)))
        self.bird_lut = to_shade_lut(solid_texture((30, 30, 40)))
        self.wing_lut = to_shade_lut(solid_texture((56, 56, 74)))
        self.beak_lut = to_shade_lut(solid_texture((255, 175, 40)))
        self.water_lut = to_shade_lut(make_water_texture())
        self.start_lut = to_shade_lut(solid_texture((242, 244, 240)))
        self.start_edge_lut = to_shade_lut(solid_texture((120, 190, 160)))
        self.flag_light_lut = to_shade_lut(solid_texture((250, 250, 250)))
        self.flag_dark_lut = to_shade_lut(solid_texture((30, 32, 36)))
        self.pole_lut = to_shade_lut(solid_texture((70, 72, 78)))
        # 24K gold set: deep gold, bright gold and a white-hot highlight, used to
        # make the flag shimmer once every apple has been collected
        self.gold_luts = [to_shade_lut(solid_texture(c)) for c in
                          ((255, 198, 40), (255, 236, 140), (206, 148, 24))]
        self.gold_pole_lut = to_shade_lut(solid_texture((214, 168, 60)))
        self.spirit_wing_lut = to_shade_lut(solid_texture((176, 224, 255)))
        self.spirit_core_lut = to_shade_lut(solid_texture((96, 156, 240)))
        self.spirit_body_lut = to_shade_lut(solid_texture((226, 244, 255)))
        self.bfly_body_lut = to_shade_lut(solid_texture((48, 34, 28)))
        self.bfly_wing_lut = to_shade_lut(solid_texture((252, 252, 255)))
        self.bfly_edge_lut = to_shade_lut(solid_texture((214, 214, 226)))
        self.wing_tris = butterfly_wing()
        self.pointer_tris = pointer_triangles()
        print(f"[step6] LUTs: stone {self.stone_lut.shape[1:]}, "
              f"grass {self.grass_lut.shape[1:]}")

        body_tris, body_uvs = sphere_triangles(1.0, 4, 6)
        self.sphere_tris = body_tris
        self.sphere_uvs = body_uvs
        small_tris, small_uvs = sphere_triangles(1.0, 3, 5)
        self.small_tris = small_tris
        self.small_uvs = small_uvs
        self.disc_tris, self.disc_uvs = disc_triangles(1.0, 10)

        self.mode = "persp"
        self.preset = "follow"
        self.yaw = DEF_YAW
        self.elevation = DEF_ELEV
        self.distance = DEF_DIST
        self.target = np.array([COLS / 2.0, 0.0, ROWS / 2.0])
        self.scale_index = DEFAULT_SCALE if scale is None else _nearest_scale(scale)
        self.auto_quality = AUTO_QUALITY and scale is None
        self._recent_ms = []
        self._last_change = 0.0
        self._last_downgrade = -99.0
        self.renderer = Renderer(1, 1)
        self.resize_buffers()
        if HAVE_NUMBA and not safe:
            print("[step5] numba found - compiling the rasteriser "
                  "(a few seconds, cached afterwards)...")
            try:
                self.renderer.warmup_numba()
                print("[step5] numba kernel ready")
            except Exception as exc:                    # pragma: no cover
                print("[step5] numba disabled, using NumPy:", exc)
                self.renderer.use_numba = False
        elif safe:
            self.renderer.use_numba = False
            print("[step5] safe mode: NumPy rasteriser, fixed low resolution")
            self.scale_index = 0
            self.auto_quality = False
            self.resize_buffers()

        self.key_events = 0
        self.frame_ms = 0.0
        self.level = 1
        self.score = 0
        self.collected = 0
        self.message = ""
        self.message_age = 99.0
        self.invuln = 0.0
        self.fly = False
        self.dive = 0.0
        self.particles = []
        self.fog_index = 0
        self.show_pointer = True
        self.sparkle_clock = 0.0
        self.spirit = False
        self.spirit_clock = 0.0
        self.debug_view = None          # None | "wire" | "depth"
        self.modal = None
        self.frozen = False
        self.finish_locked = False
        self.spirit = False
        self.bilinear = False
        self.spark_clock = 0.0
        self.ground_point = None
        self.dragging = False
        self.drag_distance = 0.0
        self.drag_last = (0, 0)
        self.last_click = None
        self.new_maze(seed=1)

    def set_preset(self, name):
        """1 = elevated, 2 = side, 3 = third-person follow (handbook 7.5)."""
        self.preset = name
        span = max(COLS, ROWS)
        if name == "elevated":
            # high chase view: the player is always in frame and enough of the
            # surrounding corridors is visible to plan a route
            self.yaw = math.pi
            self.elevation = math.radians(58.0)
            self.distance = 15.0
            # the whole maze stays in frame; the yellow beacon marks the worm
            self.target = np.array([COLS / 2.0, 0.0, ROWS / 2.0])
        elif name == "side":
            # low side view: the worm is seen in profile against the walls
            self.yaw = math.pi
            self.elevation = math.radians(20.0)
            self.distance = 10.0
            self.target = self.follow_target()
        else:
            self.preset = "follow"
            # the worm often walks right next to a wall, so the chase camera has to
            # look down over it: below ~50 degrees the wall behind hides the worm
            self.distance = 5.2
            self.elevation = math.radians(68.0)
            # the eye sits *behind* the worm: look direction = worm facing
            self.yaw = self.worm_yaw + math.pi
            self.target = self.follow_target()

    def reset_camera(self):
        self.set_preset(self.preset)

    # ---------------------------------------------------------------- worm
    def reset_worm(self):
        self.worm_pos = np.array([START_CELL[0] + 0.5, START_CELL[1] + 0.5])
        self.worm_y = 0.0
        self.worm_vy = 0.0
        self.worm_phase = 0.0
        self.worm_yaw = 0.0
        self.fly = False
        self.dive = 0.0
        # The worm starts in the west entrance cell, so face EAST first: the head
        # points into the maze and the body trails back out of the entrance, exactly
        # like the 2D game. Other directions are fallbacks for a different start.
        col, row = START_CELL
        for direction, (dc, dr) in (("E", (1, 0)), ("N", (0, -1)),
                                    ("S", (0, 1)), ("W", (-1, 0))):
            nc, nr = col + dc, row + dr
            if (0 <= nc < COLS and 0 <= nr < ROWS
                    and not self.maze.has_wall(col, row, direction)):
                self.worm_yaw = math.atan2(nc - col, nr - row)
                break

        # step a little into the corridor: the body then has room behind the head
        forward = np.array([math.sin(self.worm_yaw), math.cos(self.worm_yaw)])
        inside = self.worm_pos + forward * 0.30
        if not self.circle_blocked(inside[0], inside[1]):
            self.worm_pos = inside

        # Lay the body backwards along the corridor, but stop at the first wall so
        # no segment ever starts inside (or beyond) a wall.
        points = []
        probe = self.worm_pos.copy()
        for _ in range(12):
            probe = probe - forward * 0.09
            if self.circle_blocked(probe[0], probe[1]):
                break
            points.append(probe.copy())
        self.worm_trail = list(reversed(points)) + [self.worm_pos.copy()]

    def worm_segments(self):
        """Head-to-tail centres and radii, following the recorded path."""
        head = (float(self.worm_pos[0]), float(self.worm_pos[1]))
        path = [head] + [(float(p[0]), float(p[1])) for p in reversed(self.worm_trail)]
        cum = [0.0]
        for i in range(1, len(path)):
            cum.append(cum[-1] + math.hypot(path[i][0] - path[i - 1][0],
                                            path[i][1] - path[i - 1][1]))
        total = cum[-1]
        forward = (math.sin(self.worm_yaw), math.cos(self.worm_yaw))
        # if there is not enough free space behind the head, squeeze the body into
        # what is available instead of stacking the last segments on top of each other
        spacing = SEG_SPACING
        if total > 0.08:
            spacing = min(SEG_SPACING, total / (len(SEG_RADII) - 1))
        out = []
        for index, radius in enumerate(SEG_RADII):
            wanted = index * spacing
            if total > 1e-6 and wanted <= total:
                k = 0
                while k + 2 < len(path) and cum[k + 1] < wanted:
                    k += 1
                span = cum[k + 1] - cum[k]
                t = 0.0 if span <= 1e-9 else (wanted - cum[k]) / span
                px = path[k][0] + (path[k + 1][0] - path[k][0]) * t
                pz = path[k][1] + (path[k + 1][1] - path[k][1]) * t
            else:
                # the body is longer than the free space behind the head: keep the
                # remaining segments at the last reachable point instead of pushing
                # them through the wall
                px, pz = path[-1][0], path[-1][1]
            bob = 0.045 * math.sin(self.worm_phase * 7.0 - index * 1.1) if index else 0.0
            out.append((px, self.worm_y + radius + bob, pz, radius))
        return out

    def circle_blocked(self, x, z):
        boxes = self.colliders
        if boxes is None or len(boxes) == 0:
            return False
        nx = np.clip(x, boxes[:, 0], boxes[:, 1])
        nz = np.clip(z, boxes[:, 2], boxes[:, 3])
        dx = x - nx
        dz = z - nz
        return bool(np.any(dx * dx + dz * dz < WORM_RADIUS * WORM_RADIUS))

    def move_worm(self, dx, dz):
        if self.circle_blocked(self.worm_pos[0], self.worm_pos[1]):
            # already overlapping a wall: let it slide out instead of freezing
            self.worm_pos[0] = min(max(self.worm_pos[0] + dx, WORM_RADIUS),
                                   COLS - WORM_RADIUS)
            self.worm_pos[1] = min(max(self.worm_pos[1] + dz, WORM_RADIUS),
                                   ROWS - WORM_RADIUS)
            return
        distance = max(abs(dx), abs(dz))
        steps = max(1, int(math.ceil(distance / (WALL_T * 0.5))))
        sx, sz = dx / steps, dz / steps
        for _ in range(steps):
            if sx and not self.circle_blocked(self.worm_pos[0] + sx, self.worm_pos[1]):
                self.worm_pos[0] += sx
            if sz and not self.circle_blocked(self.worm_pos[0], self.worm_pos[1] + sz):
                self.worm_pos[1] += sz
        # never leave the maze, so the player stays findable in every preset
        self.worm_pos[0] = min(max(self.worm_pos[0], WORM_RADIUS), COLS - WORM_RADIUS)
        self.worm_pos[1] = min(max(self.worm_pos[1], WORM_RADIUS), ROWS - WORM_RADIUS)

    def update_worm(self, dt, direction):
        self.worm_phase += dt

        if self.spirit:
            # ---- spirit butterfly: floats low, ignores walls and hazards
            self.worm_y += (0.85 - self.worm_y) * min(1.0, 6.0 * dt)
            if direction is not None:
                length = math.hypot(direction[0], direction[1])
                if length > 1e-6:
                    self.worm_yaw = math.atan2(direction[0], direction[1])
                    self.worm_pos[0] += direction[0] / length * FLY_SPEED * dt
                    self.worm_pos[1] += direction[1] / length * FLY_SPEED * dt
                    self.worm_pos[0] = min(max(self.worm_pos[0], 0.1), COLS - 0.1)
                    self.worm_pos[1] = min(max(self.worm_pos[1], 0.1), ROWS - 0.1)
            self.spirit_clock += dt
            while self.spirit_clock >= 0.075:
                self.spirit_clock -= 0.075
                # flames rise from the whole body and both wings, not one spot
                right_x, right_z = math.cos(self.worm_yaw), -math.sin(self.worm_yaw)
                forward_x, forward_z = math.sin(self.worm_yaw), math.cos(self.worm_yaw)
                spread = random.uniform(-0.42, 0.42)
                fwd = random.uniform(-0.18, 0.28)
                self.add_particle(
                    np.array([self.worm_pos[0] + right_x * spread + forward_x * fwd,
                              self.worm_y + random.uniform(-0.06, 0.06),
                              self.worm_pos[1] + right_z * spread + forward_z * fwd]),
                    np.array([random.uniform(-0.10, 0.10),
                              random.uniform(0.5, 1.0),
                              random.uniform(-0.10, 0.10)]),
                    random.choice(((70, 140, 255), (120, 185, 255), (200, 232, 255))),
                    0.040)
            return

        if self.fly:
            # ---- butterfly: glides above the maze, walls do not block it
            self.dive = max(0.0, self.dive - dt)
            # a dive cannot end inside a wall: over a wall the butterfly hovers
            # just above its top instead, so it never gets trapped
            lowest = 0.32
            if self.circle_blocked(self.worm_pos[0], self.worm_pos[1]):
                lowest = WALL_H + 0.15
            target = lowest if self.dive > 0.0 else FLY_HEIGHT
            self.worm_y += (target - self.worm_y) * min(1.0, 7.0 * dt)
            if direction is not None:
                length = math.hypot(direction[0], direction[1])
                if length > 1e-6:
                    self.worm_yaw = math.atan2(direction[0], direction[1])
                    step_x = direction[0] / length * FLY_SPEED * dt
                    step_z = direction[1] / length * FLY_SPEED * dt
                    already_inside = self.circle_blocked(self.worm_pos[0],
                                                         self.worm_pos[1])
                    if self.worm_y >= WALL_H + 0.05 or already_inside:
                        # high enough to clear the walls - or currently overlapping
                        # one (a dive that landed on a wall), in which case it must be
                        # able to move out instead of being locked in place
                        self.worm_pos[0] += step_x
                        self.worm_pos[1] += step_z
                        self.worm_pos[0] = min(max(self.worm_pos[0], 0.1), COLS - 0.1)
                        self.worm_pos[1] = min(max(self.worm_pos[1], 0.1), ROWS - 0.1)
                    else:
                        # diving low: behaves like walking, walls block it
                        self.move_worm(step_x, step_z)
                    self.worm_trail.append(self.worm_pos.copy())
                    if len(self.worm_trail) > 80:
                        del self.worm_trail[:len(self.worm_trail) - 80]
            return

        if direction is not None:
            length = math.hypot(direction[0], direction[1])
            if length > 1e-6:
                self.worm_yaw = math.atan2(direction[0], direction[1])
                self.move_worm(direction[0] / length * WORM_SPEED * dt,
                               direction[1] / length * WORM_SPEED * dt)
                self.worm_trail.append(self.worm_pos.copy())
                if len(self.worm_trail) > 80:
                    del self.worm_trail[:len(self.worm_trail) - 80]
        if self.worm_y > 0.0 or self.worm_vy > 0.0:
            self.worm_vy -= GRAVITY * dt
            self.worm_y += self.worm_vy * dt
            if self.worm_y <= 0.0:
                self.worm_y = 0.0
                self.worm_vy = 0.0

    def jump(self):
        if self.worm_y <= 1e-6 and self.worm_vy <= 0.0:
            self.worm_vy = JUMP_SPEED

    def movement_direction(self):
        """WASD -> world direction, relative to where the camera looks."""
        keys = pygame.key.get_pressed()
        forward = float(keys[pygame.K_w] or keys[pygame.K_UP]) - float(
            keys[pygame.K_s] or keys[pygame.K_DOWN])
        side = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(
            keys[pygame.K_a] or keys[pygame.K_LEFT])
        if forward == 0.0 and side == 0.0:
            return None
        eye = self.eye_position()
        look_x, look_z = self.target[0] - eye[0], self.target[2] - eye[2]
        length = math.hypot(look_x, look_z)
        if length < 1e-6:
            look_x, look_z, length = 0.0, 1.0, 1.0
        look_x, look_z = look_x / length, look_z / length
        right_x, right_z = look_z, -look_x
        dx = look_x * forward + right_x * side
        dz = look_z * forward + right_z * side
        length = math.hypot(dx, dz)
        return (dx / length, dz / length) if length > 1e-9 else None

    def follow_target(self):
        """Aim a little ahead of the worm so its body sits in the lower third.

        While the butterfly flies the target rises with it, otherwise it would
        leave the frame; during a jump the target stays put so the jump is visible.
        """
        ahead = 0.35 if self.preset == "follow" else 0.0
        height = 0.45 + (self.worm_y * 0.85 if self.fly else 0.0)
        return np.array([self.worm_pos[0] + math.sin(self.worm_yaw) * ahead,
                         height,
                         self.worm_pos[1] + math.cos(self.worm_yaw) * ahead])

    def eye_position(self):
        return (self.target[0] + self.distance * math.cos(self.elevation) * math.sin(self.yaw),
                self.target[1] + self.distance * math.sin(self.elevation),
                self.target[2] + self.distance * math.cos(self.elevation) * math.cos(self.yaw))

    def draw_markers(self):
        """Start tile and finish flag (the brief asks for both markers)."""
        paint = lambda tris, lut: self.renderer.draw(
            tris, np.zeros((len(tris), 3, 2), dtype=np.float32), lut,
            np.full(len(tris), SHADE_LEVELS - 1, dtype=np.int32))

        # ---- start: a white tile with a green rim, sitting on the floor
        start_x, start_z = self.cell_centre(START_CELL)
        rim = box_triangles((start_x, 0.015, start_z), (0.90, 0.03, 0.90))
        paint(rim, self.start_edge_lut)
        tile = box_triangles((start_x, 0.035, start_z), (0.76, 0.03, 0.76))
        paint(tile, self.start_lut)

        # ---- finish: pole + waving flag (chequered, turns 24K gold when unlocked)
        unlocked = self.collected >= 4 and not self.finish_locked
        finish_x, finish_z = self.cell_centre(FINISH_CELL)
        pad = self.disc_tris * 0.46 + np.array([finish_x, 0.018, finish_z])
        paint(pad, self.gold_luts[0] if unlocked else self.pole_lut)
        pole = box_triangles((finish_x, 0.85, finish_z), (0.06, 1.70, 0.06))
        paint(pole, self.gold_pole_lut if unlocked else self.pole_lut)

        columns, rows = 5, 3
        span, depth = 0.72, 0.44
        top = 1.66
        verts = []
        for i in range(columns + 1):
            u = i / columns
            for j in range(rows + 1):
                v = j / rows
                wave = math.sin(self.worm_phase * 5.0 - u * 3.4) * 0.07 * u
                verts.append((finish_x + 0.04 + span * u,
                              top - depth * v,
                              finish_z + wave))
        for i in range(columns):
            for j in range(rows):
                a = verts[i * (rows + 1) + j]
                b = verts[(i + 1) * (rows + 1) + j]
                c = verts[(i + 1) * (rows + 1) + j + 1]
                d = verts[i * (rows + 1) + j + 1]
                cloth = np.array([[a, b, c], [a, c, d]], dtype=np.float64)
                if unlocked:
                    # the highlight travels across the cloth, which reads as sparkle
                    lut = self.gold_luts[(i * 3 + j * 5 + int(self.worm_phase * 9)) % 3]
                else:
                    lut = (self.flag_light_lut if (i + j) % 2 == 0
                           else self.flag_dark_lut)
                # the cloth has no back face, so draw both windings
                paint(cloth, lut)
                paint(cloth[:, [0, 2, 1]], lut)

    def draw_items(self):
        t = self.worm_phase
        paint = lambda tris, lut: self.renderer.draw(
            tris, np.zeros((len(tris), 3, 2), dtype=np.float32), lut,
            np.full(len(tris), SHADE_LEVELS - 1, dtype=np.int32))

        for hole in self.water:
            hx, hz = self.cell_centre(hole["cell"])
            ripple = 1.0 + math.sin(t * 3.2 + hole["phase"]) * 0.07
            disc = self.disc_tris * (WATER_RADIUS * ripple)
            disc += np.array([hx, 0.015, hz])
            paint(disc, self.water_lut)

        for apple in self.apples:
            if apple["taken"]:
                continue
            ax, az = self.cell_centre(apple["cell"])
            ay = APPLE_HEIGHT + math.sin(t * 3.0 + apple["phase"]) * 0.05
            body = self.sphere_tris * APPLE_RADIUS + np.array([ax, ay, az])
            lut = self.apple_gold_lut if apple["value"] > 50 else self.apple_red_lut
            paint(body, lut)

        for bird in self.birds:
            # shadow on the floor: without it a bird looks like it floats
            shadow = self.disc_tris * (BIRD_RADIUS * 1.5)
            shadow = shadow + np.array([bird["x"], 0.02, bird["z"]])
            paint(shadow, self.shadow_lut)

            base = np.array([bird["x"], BIRD_HEIGHT, bird["z"]])
            yaw = bird["yaw"]
            c, s = math.cos(yaw), math.sin(yaw)
            body = self.small_tris * np.array([0.15, 0.11, 0.20])
            body = body @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
            paint(body + base, self.bird_lut)

            head = self.small_tris * np.array([0.09, 0.09, 0.09]) + base \
                + np.array([s * 0.16, 0.07, c * 0.16])
            paint(head, self.bird_lut)

            flap = math.sin(t * 11.0 + bird["phase"]) * 0.10
            for side in (-1.0, 1.0):
                wing = self.small_tris * np.array([0.17, 0.02, 0.09])
                wing = wing @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
                offset = np.array([c * side * 0.13, 0.04 + side * flap, -s * side * 0.13])
                paint(wing + base + offset, self.wing_lut)

    def draw_butterfly(self):
        base = np.array([self.worm_pos[0], self.worm_y, self.worm_pos[1]])
        yaw = self.worm_yaw
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        flap = math.sin(self.worm_phase * 15.0) * 0.75

        paint = lambda tris, lut: self.renderer.draw(
            tris, np.zeros((len(tris), 3, 2), dtype=np.float32), lut,
            np.full(len(tris), SHADE_LEVELS - 1, dtype=np.int32))

        # two white figure-8 wings, mirrored, flapping about the body axis
        for side in (-1.0, 1.0):
            wing = self.wing_tris.copy()
            wing[:, :, 0] *= side                    # mirror; the root is already x = 0
            if side < 0:
                # mirroring reverses the winding, so the normals would point down
                # and the back-face cull would drop the whole wing
                normal = np.cross(wing[:, 1] - wing[:, 0], wing[:, 2] - wing[:, 0])
                down = normal[:, 1] < 0.0
                wing[down] = wing[down][:, [0, 2, 1]]
            ca, sa = math.cos(flap * side), math.sin(flap * side)
            x = wing[:, :, 0].copy()
            y = wing[:, :, 1].copy()
            wing[:, :, 0] = x * ca - y * sa
            wing[:, :, 1] = x * sa + y * ca
            wing = wing @ rot.T
            paint(wing + base, self.bfly_wing_lut)

        # the body is drawn last so it reads as the centre of the four wings
        body = (self.small_tris * np.array([0.045, 0.040, 0.155])) @ rot.T
        paint(body + base, self.bfly_body_lut)

        # ---- head with two antennae, always at the leading (+Z) edge
        head_offset = np.array([s * 0.155, 0.015, c * 0.155])
        head = (self.small_tris * np.array([0.050, 0.045, 0.050])) @ rot.T
        paint(head + base + head_offset, self.bfly_body_lut)

        for sign in (-1.0, 1.0):
            antenna = self.small_tris * np.array([0.007, 0.007, 0.075])
            # shear outward so the antennae spread like a real butterfly's
            antenna[:, :, 0] += antenna[:, :, 2] * (0.55 * sign)
            antenna = antenna @ rot.T
            root = base + head_offset + np.array([s * 0.0, 0.02, c * 0.0])
            paint(antenna + root, self.bfly_edge_lut)

    def draw_spirit(self):
        """Translucent blue spirit butterfly (drawn with a checkerboard discard)."""
        base = np.array([self.worm_pos[0], self.worm_y, self.worm_pos[1]])
        yaw = self.worm_yaw
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        flap = math.sin(self.worm_phase * 5.0) * 0.65      # slow, heavy wing beat

        paint = lambda tris, lut: self.renderer.draw(
            tris, np.zeros((len(tris), 3, 2), dtype=np.float32), lut,
            np.full(len(tris), SHADE_LEVELS - 1, dtype=np.int32))

        self.renderer.ghost = True
        try:
            for side in (-1.0, 1.0):
                wing = self.wing_tris.copy()
                wing[:, :, 0] *= side
                if side < 0:
                    normal = np.cross(wing[:, 1] - wing[:, 0], wing[:, 2] - wing[:, 0])
                    down = normal[:, 1] < 0.0
                    wing[down] = wing[down][:, [0, 2, 1]]
                ca, sa = math.cos(flap * side), math.sin(flap * side)
                wx = wing[:, :, 0].copy()
                wy = wing[:, :, 1].copy()
                wing[:, :, 0] = wx * ca - wy * sa
                wing[:, :, 1] = wx * sa + wy * ca
                wing = wing @ rot.T
                paint(wing + base, self.spirit_wing_lut)

            body = (self.small_tris * np.array([0.030, 0.030, 0.13])) @ rot.T
            paint(body + base, self.spirit_core_lut)

            head_offset = np.array([s * 0.155, 0.015, c * 0.155])
            head = (self.small_tris * np.array([0.050, 0.045, 0.050])) @ rot.T
            paint(head + base + head_offset, self.spirit_body_lut)
            for sign in (-1.0, 1.0):
                antenna = self.small_tris * np.array([0.007, 0.007, 0.075])
                antenna[:, :, 0] += antenna[:, :, 2] * (0.55 * sign)
                antenna = antenna @ rot.T
                paint(antenna + base + head_offset, self.spirit_body_lut)
        finally:
            self.renderer.ghost = False

    def draw_worm(self):
        if self.spirit:
            self.draw_spirit()
            return
        if self.fly:
            shrink = max(0.35, 1.0 - (self.worm_y - 0.3) * 0.45)
            shadow = self.disc_tris * (WORM_RADIUS * 1.2 * shrink)
            shadow = shadow + np.array([self.worm_pos[0], 0.02, self.worm_pos[1]])
            self.renderer.draw(shadow, self.disc_uvs, self.shadow_lut,
                               np.full(len(shadow), SHADE_LEVELS - 1, dtype=np.int32))
            self.draw_butterfly()
            return

        segments = self.worm_segments()

        # soft shadow on the floor: the strongest depth cue for a jump
        shrink = max(0.35, 1.0 - self.worm_y * 0.55)
        shadow = self.disc_tris * (WORM_RADIUS * 1.6 * shrink)
        shadow = shadow + np.array([self.worm_pos[0], 0.02, self.worm_pos[1]])
        self.renderer.draw(shadow, self.disc_uvs, self.shadow_lut,
                           np.full(len(shadow), SHADE_LEVELS - 1, dtype=np.int32))

        if self.preset == "elevated" and self.show_pointer:
            # spinning pyramid bobbing above the worm: a marker for the wide view
            angle = self.worm_phase * 2.2
            ca, sa = math.cos(angle), math.sin(angle)
            spin = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
            marker = self.pointer_tris @ spin.T
            marker = marker + np.array([self.worm_pos[0],
                                        2.70 + self.worm_y
                                        + math.sin(self.worm_phase * 3.0) * 0.12,
                                        self.worm_pos[1]])
            self.renderer.draw(marker,
                               np.zeros((len(marker), 3, 2), dtype=np.float32),
                               self.beacon_lut,
                               np.full(len(marker), SHADE_LEVELS - 1, dtype=np.int32))

        body = np.vstack([self.sphere_tris * r + np.array([x, y, z])
                          for x, y, z, r in segments])
        uvs = np.tile(self.sphere_uvs, (len(segments), 1, 1))
        self.renderer.draw(body, uvs, self.worm_lut,
                           shade_index(self.shade(body)))

        hx, hy, hz, hr = segments[0]
        foot = (math.sin(self.worm_yaw), math.cos(self.worm_yaw))
        side = (math.cos(self.worm_yaw), -math.sin(self.worm_yaw))
        white, pupils = [], []
        for sign in (-1.0, 1.0):
            ex = hx + foot[0] * hr * 0.55 + side[0] * hr * 0.45 * sign
            ez = hz + foot[1] * hr * 0.55 + side[1] * hr * 0.45 * sign
            ey = hy + hr * 0.45
            white.append(self.small_tris * (hr * 0.30) + np.array([ex, ey, ez]))
            pupils.append(self.small_tris * (hr * 0.16)
                          + np.array([ex + foot[0] * hr * 0.20,
                                      ey,
                                      ez + foot[1] * hr * 0.20]))
        white_tris = np.vstack(white)
        pupil_tris = np.vstack(pupils)
        white_uvs = np.tile(self.small_uvs, (2, 1, 1))
        self.renderer.draw(white_tris, white_uvs, self.eye_lut,
                           shade_index(self.shade(white_tris)))
        self.renderer.draw(pupil_tris, white_uvs, self.pupil_lut,
                           shade_index(self.shade(pupil_tris)))

    def resize_buffers(self):
        scale = RENDER_SCALES[self.scale_index]
        w, h = self.screen.get_size()
        self.renderer.resize(int(w * scale), int(h * scale))

    def adapt_quality(self, now):
        if self.bilinear and len(self._recent_ms) >= 12:
            if sum(self._recent_ms[-12:]) / 12.0 > 45.0:
                # the filtered path is much heavier: drop it before the game crawls
                self.bilinear = False
                self.renderer.bilinear = False
                self.message = "bilinear off - too slow on this machine"
                self.message_age = 0.0
        """Automatic resolution: keep the 3D frame under TARGET_MS.

        On an unknown computer this is what guarantees the demo stays smooth: the
        renderer measures itself and drops resolution instead of stuttering. It only
        climbs back up if there is a lot of headroom and nothing was downgraded
        recently, so it never oscillates visibly.
        """
        if not self.auto_quality:
            return
        self._recent_ms.append(self.frame_ms)
        if len(self._recent_ms) > AUTO_WINDOW:
            del self._recent_ms[0]
        if len(self._recent_ms) < AUTO_WINDOW:
            return
        if now - self._last_change < AUTO_COOLDOWN:
            return
        average = sum(self._recent_ms) / len(self._recent_ms)
        index = self.scale_index
        if average > TARGET_MS * 1.15 and index > 0:
            self.scale_index = index - 1
            self._last_change = now
            self._last_downgrade = now
            self._recent_ms.clear()
            self.resize_buffers()
            print(f"[auto] {average:5.1f} ms/frame -> render scale "
                  f"{RENDER_SCALES[self.scale_index]:.2f}")
        elif (average < TARGET_MS * 0.40 and index < len(RENDER_SCALES) - 1
              and now - self._last_downgrade > 12.0):
            self.scale_index = index + 1
            self._last_change = now
            self._recent_ms.clear()
            self.resize_buffers()
            print(f"[auto] {average:5.1f} ms/frame -> render scale "
                  f"{RENDER_SCALES[self.scale_index]:.2f}")

    # ------------------------------------------------------------------ world
    def new_maze(self, seed=None):
        self.maze = Maze(COLS, ROWS, seed)
        runs = wall_runs(self.maze)
        self.runs = len(runs)
        tris = [box_triangles(c, s) for c, s in runs]
        self.wall_tris = np.vstack(tris) if tris else np.zeros((0, 3, 3))
        self.wall_uvs = auto_uv(self.wall_tris, STONE_TILE)

        self.floor_tris = floor_triangles(-100.0, -100.0,
                                          COLS + 200.0, ROWS + 200.0)
        self.floor_uvs = auto_uv(self.floor_tris, GRASS_TILE)

        boxes = []
        for centre, size in runs:
            boxes.append((centre[0] - size[0] / 2.0, centre[0] + size[0] / 2.0,
                          centre[2] - size[2] / 2.0, centre[2] + size[2] / 2.0))
        self.colliders = np.array(boxes, dtype=np.float64)
        self.generate_items()
        self.reset_worm()
        self.set_preset(self.preset)
        print(f"[step6] {COLS}x{ROWS} maze: {self.runs} prisms, "
              f"{len(self.wall_tris)} wall triangles, "
              f"{len(self.colliders)} colliders")

    # ------------------------------------------------------------- items
    def open_neighbours(self, cell):
        col, row = cell
        out = []
        for direction, (dc, dr) in (("N", (0, -1)), ("E", (1, 0)),
                                    ("S", (0, 1)), ("W", (-1, 0))):
            nc, nr = col + dc, row + dr
            if (0 <= nc < COLS and 0 <= nr < ROWS
                    and not self.maze.has_wall(col, row, direction)):
                out.append((nc, nr))
        return out

    def cell_centre(self, cell):
        return (cell[0] + 0.5, cell[1] + 0.5)

    def generate_items(self):
        """Hazards, apples and birds - same placement rules as the 2D game."""
        rng = random.Random(self.level * 977 + 13)
        cells = [(c, r) for r in range(ROWS) for c in range(COLS)
                 if (c, r) not in (START_CELL, FINISH_CELL)]
        rng.shuffle(cells)

        self.water = [{"cell": cell, "phase": rng.uniform(0.0, 6.283)}
                      for cell in cells[:WATER_COUNT]]
        water_cells = {item["cell"] for item in self.water}
        free = [cell for cell in cells if cell not in water_cells]

        self.apples = []
        for cell, value in zip(free[:4], APPLE_VALUES):
            self.apples.append({"cell": cell, "value": value, "taken": False,
                                "phase": rng.uniform(0.0, 6.283)})

        self.birds = []
        for cell in free[4:4 + min(2 + self.level, 8)]:
            options = self.open_neighbours(cell)
            if not options:
                continue
            x, z = self.cell_centre(cell)
            self.birds.append({"cell": cell, "target": rng.choice(options),
                               "previous": cell, "x": x, "z": z,
                               "speed": BIRD_SPEED * rng.uniform(0.85, 1.15),
                               "yaw": 0.0, "phase": rng.uniform(0.0, 6.283),
                               "wait": rng.uniform(0.2, 0.6), "run": 0})

        self.collected = 0
        self.level_start = time.time()
        self.message = ""
        self.message_age = 0.0
        print(f"[step7] level {self.level}: {len(self.apples)} apples, "
              f"{len(self.water)} water holes, {len(self.birds)} birds")

    # ------------------------------------------------------------- modal
    def open_modal(self, kind, title, lines, buttons):
        """Show a modal panel; the game freezes until a button is pressed."""
        self.modal = {"kind": kind, "title": title, "lines": lines,
                      "name": "Developer: Jiao Zichen",
                      "buttons": buttons, "rects": [], "xrect": None}
        self.message = ""
        self.message_age = 99.0

    def modal_action(self, action):
        if action == "close":
            # dismissed: free roam. The world keeps running (birds, particles) but
            # the finish is disabled, so this level can no longer be completed;
            # R is the only way to start a fresh run.
            self.modal = None
            self.frozen = False
            self.finish_locked = True
            self.spirit = True
            self.fly = False
            self.dive = 0.0
            self.message = "finish disabled - press R for a new run"
            self.message_age = 0.0
            return
        self.frozen = False
        self.finish_locked = False
        if action == "next":
            self.level += 1
            self.modal = None
            self.new_maze()
        elif action == "retry":
            self.modal = None
            self.reset_worm()
            self.invuln = 1.2
        elif action == "newmap":
            self.modal = None
            self.new_maze()
        elif action == "restart":
            self.level = 1
            self.score = 0
            self.modal = None
            self.new_maze()
        self.particles = []

    def blur_buffer(self):
        """Cheap box blur of the low resolution framebuffer (the upscale smooths it)."""
        colour = self.renderer.color.astype(np.float32)
        for _ in range(2):
            colour = (colour
                      + np.roll(colour, 1, axis=0) + np.roll(colour, -1, axis=0)
                      + np.roll(colour, 1, axis=1) + np.roll(colour, -1, axis=1)) / 5.0
        self.renderer.color[:] = colour.astype(np.uint8)

    def respawn(self, message):
        self.reset_worm()
        self.invuln = 1.2
        self.message = message
        self.message_age = 0.0
        self.particles_reset()

    def particles_reset(self):
        pass

    def update_items(self, dt):
        if self.invuln > 0.0:
            self.invuln = max(0.0, self.invuln - dt)

        # ---- birds walk the corridors cell by cell, exactly like the 2D game
        for bird in self.birds:
            if bird["wait"] > 0.0:
                # perch at the cell centre for a moment: the player gets a window to
                # slip past, and the movement reads as "hop - look - hop"
                bird["wait"] -= dt
                continue
            tx, tz = self.cell_centre(bird["target"])
            dx, dz = tx - bird["x"], tz - bird["z"]
            distance = math.hypot(dx, dz)
            if distance <= 0.03:
                bird["x"], bird["z"] = tx, tz
                bird["previous"] = bird["cell"]
                bird["cell"] = bird["target"]
                options = [c for c in self.open_neighbours(bird["cell"])
                           if c != bird["previous"]]
                if not options:
                    options = self.open_neighbours(bird["cell"])
                if options:
                    bird["target"] = random.choice(options)

                # Pause only after three cells of straight travel, and never on a
                # corner: the bird keeps moving through turns, which looks natural
                # and stops it from camping a junction.
                came = (bird["cell"][0] - bird["previous"][0],
                        bird["cell"][1] - bird["previous"][1])
                going = (bird["target"][0] - bird["cell"][0],
                         bird["target"][1] - bird["cell"][1])
                bird["run"] += 1
                if bird["run"] >= 3 and came == going:
                    bird["wait"] = random.uniform(0.8, 1.6)
                    bird["run"] = 0
                else:
                    bird["wait"] = 0.0
            else:
                step = min(bird["speed"] * dt, distance)
                bird["x"] += dx / distance * step
                bird["z"] += dz / distance * step
                bird["yaw"] = math.atan2(dx, dz)

        # ---- collisions
        worm = (self.worm_pos[0], 0.22 + self.worm_y, self.worm_pos[1])

        # Hazard rule, stated once and used everywhere:
        #   * the worm is safe as soon as it leaves the ground (a jump clears the
        #     water and the birds until it lands again)
        #   * the butterfly is safe while it flies, and exposed during a dive
        airborne = (not self.fly) and self.worm_y > AIRBORNE_HEIGHT
        exposed = (not self.spirit) and \
            (((self.dive > 0.0) if self.fly else (not airborne))
             and self.invuln <= 0.0)
        at_risk = exposed
        if exposed:                                 # water only hurts on the ground
            for hole in self.water:
                hx, hz = self.cell_centre(hole["cell"])
                if math.hypot(worm[0] - hx, worm[2] - hz) < WATER_RADIUS + 0.12 and not self.modal:
                    self.open_modal(
                        "fail", "GAME OVER",
                        ["You fell into a water hole.",
                         "Apples: %d / 4   Score: %d" % (self.collected, self.score)],
                        [("New map, same level", "newmap"),
                         ("Try again here", "retry")])
                    return

        for bird in (self.birds if at_risk else []):
            if (math.hypot(worm[0] - bird["x"], worm[2] - bird["z"]) < BIRD_RADIUS + 0.22
                    and abs(worm[1] - BIRD_HEIGHT) < 0.45 and not self.modal):
                self.open_modal(
                    "fail", "GAME OVER",
                    ["A bird knocked you back.",
                     "Apples: %d / 4   Score: %d" % (self.collected, self.score)],
                    [("New map, same level", "newmap"),
                     ("Try again here", "retry")])
                return

        for apple in self.apples:
            if apple["taken"]:
                continue
            ax, az = self.cell_centre(apple["cell"])
            ay = APPLE_HEIGHT + math.sin(self.worm_phase * 3.0 + apple["phase"]) * 0.05
            if (math.hypot(worm[0] - ax, worm[2] - az) < APPLE_RADIUS + 0.22
                    and abs(worm[1] - ay) < 0.55):
                apple["taken"] = True
                self.collected += 1
                self.score += apple["value"]
                self.message = f"+{apple['value']}   apples {self.collected}/4"
                self.message_age = 0.0

        # ---- golden flag sparkles
        if self.collected >= 4 and not self.finish_locked:
            fx, fz = self.cell_centre(FINISH_CELL)
            self.sparkle_clock += dt
            while self.sparkle_clock >= 0.05:
                self.sparkle_clock -= 0.05
                u = random.random()
                v = random.random()
                self.add_particle(
                    np.array([fx + 0.04 + 0.72 * u, 1.66 - 0.44 * v,
                              fz + random.uniform(-0.03, 0.03)]),
                    np.array([random.uniform(-0.15, 0.15),
                              random.uniform(0.35, 0.9),
                              random.uniform(-0.15, 0.15)]),
                    (255, 244, 170), 0.035)

        # ---- finish
        fx, fz = self.cell_centre(FINISH_CELL)
        if (math.hypot(worm[0] - fx, worm[2] - fz) < 0.5 and not self.modal
                and not self.finish_locked):
            if self.collected >= 4:
                self.open_modal(
                    "win", "VICTORY!",
                    ["Level %d cleared.  Score: %d" % (self.level, self.score),
                     "The next level adds one more bird."],
                    [("Next level", "next"),
                     ("Play again from level 1", "restart")])
            elif self.message_age > 2.5:
                self.message = "The exit is locked - collect all 4 apples."
                self.message_age = 0.0

    # ------------------------------------------------------------------ input
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                self.key_events += 1
                if self.key_events <= 6:
                    print("[step5] key:", pygame.key.name(event.key))
                if event.key == pygame.K_ESCAPE and self.modal:
                    self.modal_action("close")
                elif event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_p:
                    self.mode = "ortho" if self.mode == "persp" else "persp"
                elif event.key == pygame.K_1:
                    self.set_preset("elevated")
                elif event.key == pygame.K_2:
                    self.set_preset("side")
                elif event.key == pygame.K_3:
                    self.set_preset("follow")
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.modal:
                    self.modal_action(self.modal["buttons"][0][1])
                elif event.key == pygame.K_SPACE and not self.modal and not self.frozen:
                    if self.fly:
                        self.dive = DIVE_TIME
                    else:
                        self.jump()
                elif event.key == pygame.K_g:
                    # debug / demo helper: grant every remaining apple at once
                    for apple in self.apples:
                        if not apple["taken"]:
                            apple["taken"] = True
                            self.collected += 1
                            self.score += apple["value"]
                    self.message = "debug: all apples collected"
                    self.message_age = 0.0
                elif event.key == pygame.K_n:
                    self.show_pointer = not self.show_pointer
                    self.message = ("marker on" if self.show_pointer else "marker off")
                    self.message_age = 0.0
                elif event.key == pygame.K_f:
                    self.fog_index = (self.fog_index + 1) % len(FOG_LEVELS)
                    self.message = f"fog {FOG_LEVELS[self.fog_index]:.3f}"
                    self.message_age = 0.0
                elif event.key == pygame.K_t:
                    self.bilinear = not self.bilinear
                    self.renderer.bilinear = self.bilinear
                    if self.bilinear:
                        # the filter runs on the NumPy path, so buy the cost back
                        # with a smaller internal resolution
                        self.saved_scale = self.scale_index
                        self.scale_index = max(0, self.scale_index - 2)
                        self.auto_quality = False
                        self.resize_buffers()
                        self.message = "bilinear on (resolution lowered)"
                    else:
                        saved = getattr(self, "saved_scale", None)
                        if saved is not None:
                            self.scale_index = min(len(RENDER_SCALES) - 1, saved)
                            self.resize_buffers()
                        self.auto_quality = True
                        self.message = "nearest-neighbour filtering"
                    self.message_age = 0.0
                elif event.key == pygame.K_v:
                    self.fly = not self.fly
                    self.dive = 0.0
                    self.message = ("Butterfly! SPACE dives to reach the apples."
                                    if self.fly else "Back to the worm.")
                    self.message_age = 0.0
                elif event.key == pygame.K_c:
                    self.reset_camera()
                elif event.key == pygame.K_r:
                    self.level = 1
                    self.score = 0
                    self.modal = None
                    self.frozen = False
                    self.spirit = False
                    self.finish_locked = False
                    self.new_maze()
                elif event.key == pygame.K_F1:
                    self.debug_view = None if self.debug_view == "wire" else "wire"
                    self.message = ("wireframe view" if self.debug_view == "wire"
                                    else "solid view")
                    self.message_age = 0.0
                elif event.key == pygame.K_F3:
                    self.debug_view = None if self.debug_view == "depth" else "depth"
                    self.message = ("depth-buffer view" if self.debug_view == "depth"
                                    else "solid view")
                    self.message_age = 0.0
                elif event.key == pygame.K_F5:
                    self.auto_quality = False
                    self.scale_index = (self.scale_index + 1) % len(RENDER_SCALES)
                    self.resize_buffers()
                elif event.key == pygame.K_F6:
                    self.auto_quality = False
                    self.scale_index = max(0, self.scale_index - 1)
                    self.resize_buffers()
                elif event.key == pygame.K_F7:
                    self.auto_quality = not self.auto_quality
                    self._recent_ms.clear()
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode((max(400, event.w),
                                                       max(300, event.h)),
                                                      pygame.RESIZABLE)
                self.resize_buffers()
            elif event.type == pygame.MOUSEBUTTONDOWN and self.modal is not None:
                if event.button == 1:
                    if self.modal.get("xrect") and self.modal["xrect"].collidepoint(event.pos):
                        self.modal_action("close")
                    else:
                        for rect, action in self.modal.get("rects", []):
                            if rect.collidepoint(event.pos):
                                self.modal_action(action)
                                break
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    # left button starts an orbit drag
                    self.dragging = True
                    self.drag_distance = 0.0
                    self.drag_last = event.pos
                elif event.button == 4:
                    self.distance = max(2.2, self.distance * 0.9)
                elif event.button == 5:
                    self.distance = min(80.0, self.distance * 1.1)
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                dx = event.pos[0] - self.drag_last[0]
                dy = event.pos[1] - self.drag_last[1]
                self.drag_last = event.pos
                self.drag_distance += abs(dx) + abs(dy)
                self.yaw += dx * 0.0055   # drag right -> orbit right
                self.elevation = max(math.radians(5.0),
                                     min(math.radians(88.0),
                                         self.elevation + dy * 0.0045))
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.dragging and self.drag_distance < 6.0:
                    # a click without dragging: 3D firework where the ray hits the floor
                    self.click_firework(event.pos)
                self.dragging = False
        return True

    def click_firework(self, pos):
        """Left click (without dragging): a 3D firework where the ray hits the floor.

        The screen point is turned back into a world ray with the inverse of the
        camera basis - that is the 2D-to-3D control the brief asks for.
        """
        hit = self.unproject_ground(pos)
        if hit is None:
            return
        for _ in range(46):
            theta = random.uniform(0.0, 2.0 * math.pi)
            phi = random.uniform(0.15, 1.2)
            speed = random.uniform(1.4, 4.2)
            self.add_particle(
                hit + np.array([0.0, 0.25, 0.0]),
                np.array([math.cos(theta) * math.sin(phi) * speed,
                          math.cos(phi) * speed * 1.2,
                          math.sin(theta) * math.sin(phi) * speed]),
                random.choice(((255, 90, 120), (90, 190, 255), (255, 220, 90))),
                0.35,
                depth_test=False,          # the burst is an overlay effect
            )

    def unproject_ground(self, screen_pos):
        """Screen pixel -> world point on the floor plane (y = 0)."""
        width, height = self.renderer.width, self.renderer.height
        # the mouse position is in window pixels; the renderer works at a lower
        # internal resolution, so the click has to be scaled into buffer pixels
        screen_w = max(1, self.screen.get_width())
        screen_h = max(1, self.screen.get_height())
        pos = (screen_pos[0] * width / screen_w, screen_pos[1] * height / screen_h)
        eye = np.array(self.eye_position(), dtype=np.float64)
        forward = np.array(self.target, dtype=np.float64) - eye
        forward /= max(1e-9, np.linalg.norm(forward))
        right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
        right /= max(1e-9, np.linalg.norm(right))
        up = np.cross(forward, right)
        focal = (height / 2.0) / math.tan(math.radians(FOV_Y_DEG) / 2.0)
        dx = pos[0] - width / 2.0
        dy = height / 2.0 - pos[1]
        if self.mode == "persp":
            direction = right * (dx / focal) + up * (dy / focal) + forward
            origin = eye
        else:
            ppu = focal / max(1e-3, self.distance)
            origin = eye + right * (dx / ppu) + up * (dy / ppu)
            direction = forward
        direction = direction / max(1e-9, np.linalg.norm(direction))
        if abs(direction[1]) < 1e-6:
            return None
        t = -origin[1] / direction[1]
        if t <= 0.0:
            return None
        return origin + direction * t

    def add_particle(self, pos, vel, colour, size, depth_test=True):
        self.particles.append({"pos": np.asarray(pos, dtype=np.float64),
                               "vel": np.asarray(vel, dtype=np.float64),
                               "life": 0.9, "max_life": 0.9,
                               "colour": np.array(colour, dtype=np.float32),
                               "size": size, "depth_test": depth_test})
        if len(self.particles) > MAX_PARTICLES:
            del self.particles[:len(self.particles) - MAX_PARTICLES]

    def update_particles(self, dt):
        alive = []
        for p in self.particles:
            p["vel"][1] -= 4.5 * dt
            p["pos"] += p["vel"] * dt
            p["life"] -= dt
            if p["life"] > 0.0 and p["pos"][1] > -0.2:
                alive.append(p)
        self.particles[:] = alive

    def spawn_trail_sparks(self, dt, moving):
        if self.spirit:
            # the spirit has its own blue flame stream (emitted in update_worm)
            return
        if not moving:
            self.spark_clock = 0.0
            return
        self.spark_clock += dt
        while self.spark_clock >= SPARK_INTERVAL:
            self.spark_clock -= SPARK_INTERVAL
            back = -np.array([math.sin(self.worm_yaw), 0.0, math.cos(self.worm_yaw)])
            self.add_particle(self.worm_pos[1] * np.array([0, 0, 0])
                              + np.array([self.worm_pos[0], self.worm_y + 0.12,
                                          self.worm_pos[1]]) + back * 0.3,
                              back * 0.35 + np.array([random.uniform(-0.3, 0.3), 0.6,
                                                      random.uniform(-0.3, 0.3)]),
                              (255, 190, 60), 0.03)

    def update_camera(self, dt):
        keys = pygame.key.get_pressed()
        turn = float(keys[pygame.K_e]) - float(keys[pygame.K_q])
        tilt = float(keys[pygame.K_x]) - float(keys[pygame.K_z])
        self.yaw += turn * 1.8 * dt
        self.elevation = max(math.radians(5.0), min(math.radians(85.0),
                                                    self.elevation + tilt * 1.0 * dt))
        # presets 2 and 3 follow the worm horizontally; the jump must not move the
        # camera, otherwise the worm looks glued to the screen while jumping
        if self.preset == "elevated":
            return
        wanted = self.follow_target()
        rate = 10.0 if self.preset == "follow" else 4.0
        self.target = self.target + (wanted - self.target) * min(1.0, rate * dt)



    # ----------------------------------------------------------------- render
    def draw(self):
        import time
        start = time.perf_counter()
        width, height = self.renderer.width, self.renderer.height
        eye = (self.target[0] + self.distance * math.cos(self.elevation) * math.sin(self.yaw),
               self.target[1] + self.distance * math.sin(self.elevation),
               self.target[2] + self.distance * math.cos(self.elevation) * math.cos(self.yaw))
        view = view_matrix(eye, self.target)
        focal = (height / 2.0) / math.tan(math.radians(FOV_Y_DEG) / 2.0)
        ppu = focal / max(1e-3, self.distance)

        self.renderer.begin(view, self.mode, focal, ppu, eye)
        # the wireframe view needs the projected edges of everything that follows
        if self.debug_view == "wire":
            self.renderer.collect_edges = True
            self.renderer.edges = []
        else:
            self.renderer.collect_edges = False
        self.renderer.draw(self.floor_tris, self.floor_uvs, self.grass_lut,
                           shade_index(self.shade(self.floor_tris)))
        self.renderer.draw(self.wall_tris, self.wall_uvs, self.stone_lut,
                           shade_index(self.shade(self.wall_tris)))
        self.draw_markers()
        self.draw_items()
        self.draw_worm()
        self.draw_particles()
        self.apply_fog()

        if self.debug_view == "depth":
            self.shade_depth_buffer()
        elif self.debug_view == "wire":
            # flat dark background: only the projected edges are drawn afterwards
            self.renderer.color[:] = (16, 18, 24)
        if self.modal is not None:
            self.blur_buffer()

        self.present()
        self.frame_ms = (time.perf_counter() - start) * 1000.0
        self.adapt_quality(time.time())
        if self.debug_view == "wire" and self.renderer.edges:
            scale_x = self.screen.get_width() / float(self.renderer.width)
            scale_y = self.screen.get_height() / float(self.renderer.height)
            colour = (90, 220, 140)
            for x0, y0, x1, y1 in self.renderer.edges:
                pygame.draw.line(self.screen, colour,
                                 (x0 * scale_x, y0 * scale_y),
                                 (x1 * scale_x, y1 * scale_y), 1)

        self.draw_hud(eye)
        if self.modal is not None:
            self.draw_modal()
        pygame.display.flip()

    @staticmethod
    def shade(tris):
        """Ambient + Lambert diffuse, one value per triangle."""
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        length = np.linalg.norm(n, axis=1)
        length[length < 1e-12] = 1.0
        n = n / length[:, None]
        ndotl = np.clip(n @ LIGHT_DIR, 0.0, 1.0)
        return (AMBIENT + DIFFUSE * ndotl).astype(np.float32)

    def draw_particles(self):
        """Splat every particle into the framebuffer with a depth test."""
        if not self.particles:
            return
        renderer = self.renderer
        width, height = renderer.width, renderer.height
        eye = np.array(self.eye_position(), dtype=np.float64)
        forward = np.array(self.target, dtype=np.float64) - eye
        forward /= max(1e-9, np.linalg.norm(forward))
        right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
        right /= max(1e-9, np.linalg.norm(right))
        up = np.cross(forward, right)
        focal = (height / 2.0) / math.tan(math.radians(FOV_Y_DEG) / 2.0)
        ppu = focal / max(1e-3, self.distance)

        for p in self.particles:
            d = p["pos"] - eye
            cam = np.array([d @ right, d @ up, d @ forward])
            if cam[2] <= 0.12:
                continue
            if self.mode == "persp":
                sx = width / 2.0 + focal * cam[0] / cam[2]
                sy = height / 2.0 - focal * cam[1] / cam[2]
            else:
                sx = width / 2.0 + ppu * cam[0]
                sy = height / 2.0 - ppu * cam[1]
            if not (0 <= sx < width and 0 <= sy < height):
                continue
            ix, iy = int(sx), int(sy)
            if p.get("depth_test", True) and cam[2] >= renderer.depth[iy, ix]:
                continue                       # hidden behind a wall (spark trail)
            fade = max(0.0, min(1.0, p["life"] / p["max_life"]))
            colour = np.clip(p["colour"] * (0.4 + 0.6 * fade), 0, 255).astype(np.uint8)
            radius = 1 if cam[2] > 4.0 else 2
            y0, y1 = max(0, iy - radius), min(height, iy + radius + 1)
            x0, x1 = max(0, ix - radius), min(width, ix + radius + 1)
            renderer.color[y0:y1, x0:x1] = colour

    def apply_fog(self):
        """Part B extension 1: distance fog from the depth buffer.

        fog = 1 - exp(-density * depth) is the standard exponential extinction and
        only costs one pass over the finished frame, so it works for both
        rasterisers.
        """
        density = FOG_LEVELS[self.fog_index]
        if density <= 0.0:
            return
        depth = self.renderer.depth
        fog = np.ones_like(depth)
        finite = np.isfinite(depth)
        fog[finite] = 1.0 - np.exp(-density * depth[finite])
        fog = fog[:, :, None]
        colour = self.renderer.color.astype(np.float32)
        blended = colour * (1.0 - fog) + FOG_COLOUR[None, None, :] * fog
        self.renderer.color[:] = blended.astype(np.uint8)

    def draw_modal(self):
        m = self.modal
        screen = self.screen
        width, height = screen.get_size()

        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((6, 14, 10, 135))
        screen.blit(overlay, (0, 0))

        panel_w = int(width * 0.60)
        panel_h = int(height * 0.54)
        panel_x = (width - panel_w) // 2
        panel_y = (height - panel_h) // 2
        pygame.draw.rect(screen, (20, 36, 26), (panel_x, panel_y, panel_w, panel_h),
                         border_radius=20)
        pygame.draw.rect(screen, (110, 214, 140), (panel_x, panel_y, panel_w, panel_h),
                         3, border_radius=20)

        # ---- big title
        title = self.big.render(m["title"], True, (255, 255, 255))
        screen.blit(title, (panel_x + (panel_w - title.get_width()) // 2, panel_y + 26))

        # ---- signature line, deliberately large and gold
        name = self.name_font.render(m.get("name", ""), True, (255, 214, 90))
        screen.blit(name, (panel_x + (panel_w - name.get_width()) // 2,
                           panel_y + 26 + title.get_height() + 10))

        line_y = panel_y + 26 + title.get_height() + 10 + name.get_height() + 26
        for line in m["lines"]:
            surface = self.font.render(line, True, (210, 234, 216))
            screen.blit(surface, (panel_x + (panel_w - surface.get_width()) // 2, line_y))
            line_y += surface.get_height() + 8

        m["rects"] = []
        button_w = int(panel_w * 0.68)
        button_h = 44
        gap = 12
        total = len(m["buttons"]) * button_h + (len(m["buttons"]) - 1) * gap
        button_x = panel_x + (panel_w - button_w) // 2
        button_y = panel_y + panel_h - 30 - total
        for label, action in m["buttons"]:
            rect = pygame.Rect(button_x, button_y, button_w, button_h)
            primary = (action == m["buttons"][0][1])
            pygame.draw.rect(screen, (64, 156, 88) if primary else (54, 64, 58),
                             rect, border_radius=10)
            if primary:
                pygame.draw.rect(screen, (160, 240, 180), rect, 2, border_radius=10)
            text = self.font.render(label, True, (255, 255, 255))
            screen.blit(text, (rect.x + (rect.width - text.get_width()) // 2,
                               rect.y + (rect.height - text.get_height()) // 2))
            m["rects"].append((rect, action))
            button_y += button_h + gap

        close_rect = pygame.Rect(panel_x + panel_w - 42, panel_y + 14, 30, 30)
        pygame.draw.rect(screen, (204, 60, 60), close_rect, border_radius=8)
        mark = self.font.render("X", True, (255, 255, 255))
        screen.blit(mark, (close_rect.x + (close_rect.width - mark.get_width()) // 2,
                           close_rect.y + (close_rect.height - mark.get_height()) // 2))
        m["xrect"] = close_rect

    def shade_depth_buffer(self):
        """F3: colour the frame by distance so the nearest surfaces are obvious."""
        depth = self.renderer.depth
        finite = np.isfinite(depth)
        if not finite.any():
            return
        near_value = float(depth[finite].min())
        far_value = float(depth[finite].max())
        span = max(1e-6, far_value - near_value)
        t = np.clip((depth - near_value) / span, 0.0, 1.0)
        t = np.where(finite, t, 1.0)
        # near = warm orange, far = cold blue
        r = 255.0 * (1.0 - t) + 20.0 * t
        g = 120.0 * (1.0 - t) + 60.0 * t
        b = 40.0 * (1.0 - t) + 220.0 * t
        self.renderer.color[:] = np.stack([r, g, b], axis=-1).astype(np.uint8)

    def present(self):
        rgb = self.renderer.color
        h, w = rgb.shape[0], rgb.shape[1]
        self._bytes = np.ascontiguousarray(rgb).tobytes()
        surface = pygame.image.frombuffer(self._bytes, (w, h), "RGB")
        if surface.get_size() != self.screen.get_size():
            surface = pygame.transform.smoothscale(surface, self.screen.get_size())
        self.screen.blit(surface, (0, 0))

    def draw_hud(self, eye):
        screen = self.screen

        # ---- score bar (screen space, never rotates with the camera)
        pygame.draw.rect(screen, (18, 58, 30), (0, 0, screen.get_width(), 34))
        pygame.draw.line(screen, (80, 150, 75), (0, 34),
                         (screen.get_width(), 34), 2)
        seconds = int(time.time() - self.level_start)
        bar = [f"LEVEL {self.level}", f"SCORE {self.score}",
               f"APPLES {self.collected}/4",
               f"TIME {seconds // 60:02d}:{seconds % 60:02d}"]
        colours = [(240, 240, 240), (255, 214, 90), (255, 140, 140), (235, 235, 235)]
        x = 16
        for text, colour in zip(bar, colours):
            surface = self.font.render(text, True, colour)
            screen.blit(surface, (x, 6))
            x += surface.get_width() + 28
        if self.message and self.message_age < 3.0:
            tip = self.small.render(self.message, True, (255, 236, 150))
            screen.blit(tip, (screen.get_width() // 2 - tip.get_width() // 2, 40))

        info = [
            "step 6 : worm, movement, collision, jump",
            f"projection : {'PERSPECTIVE' if self.mode == 'persp' else 'ORTHOGRAPHIC'}"
            "   (P toggles)",
            f"render     : {self.renderer.width}x{self.renderer.height}"
            f"  scale {RENDER_SCALES[self.scale_index]:.2f}"
            f"  ({'auto' if self.auto_quality else 'fixed'}, F5/F6, F7 auto)",
            f"triangles  : {self.renderer.drawn} drawn / {self.renderer.submitted}"
            f" submitted   pixels {self.renderer.pixels}",
            f"frame      : {self.frame_ms:5.1f} ms    fps {self.clock.get_fps():5.1f}",
            f"rasteriser : {'numba JIT' if self.renderer.use_numba else 'NumPy'}",
            f"camera     : {self.preset.upper()}  yaw {math.degrees(self.yaw):6.1f}"
            f"  elev {math.degrees(self.elevation):5.1f}  dist {self.distance:5.2f}",
            f"worm       : x {self.worm_pos[0]:5.2f}  z {self.worm_pos[1]:5.2f}"
            f"  y {self.worm_y:4.2f}  yaw {math.degrees(self.worm_yaw):4.0f}",
            f"form       : {'SPIRIT' if self.spirit else ('BUTTERFLY (V)' if self.fly else 'WORM (V)')}"
            + ("   diving" if self.fly and self.dive > 0 else ""),
            f"debug      : {self.debug_view or 'solid'}  (F1 wire / F3 depth)",
            f"fog {FOG_LEVELS[self.fog_index]:.3f} (F)   "
            f"filter {'bilinear' if self.bilinear else 'nearest'} (T)   "
            f"particles {len(self.particles)}",
        ]
        for i, text in enumerate(info):
            screen.blit(self.font.render(text, True, (225, 240, 230)),
                        (16, 46 + i * 22))

        hint = ("WASD move   SPACE jump   1/2/3 views   Q/E orbit   Z/X tilt   "
                "LEFT-DRAG orbit   wheel zoom   P projection   V butterfly   R new maze")
        screen.blit(self.small.render(hint, True, (205, 235, 215)),
                    (16, screen.get_height() - 56))

        keys = pygame.key.get_pressed()
        strip = [("W", (pygame.K_w, pygame.K_UP)), ("A", (pygame.K_a, pygame.K_LEFT)),
                 ("S", (pygame.K_s, pygame.K_DOWN)), ("D", (pygame.K_d, pygame.K_RIGHT))]
        x = 16
        for name, codes in strip:
            active = any(bool(keys[c]) for c in codes)
            text = self.small.render(name, True,
                                     (10, 30, 18) if active else (175, 200, 190))
            w = text.get_width() + 14
            box = pygame.Surface((w, 22), pygame.SRCALPHA)
            box.fill((120, 235, 155, 240) if active else (12, 26, 19, 160))
            screen.blit(box, (x, screen.get_height() - 30))
            pygame.draw.rect(screen, (90, 150, 120),
                             (x, screen.get_height() - 30, w, 22), 1)
            screen.blit(text, (x + 7, screen.get_height() - 28))
            x += w + 6

    # ------------------------------------------------------------------- loop
    def run(self):
        print("[step6] WASD move, SPACE jump, 1/2/3 camera presets, Q/E orbit,"
              " Z/X tilt, P projection, C reset, F5/F6 scale, R new maze, ESC quit")
        running = True
        while running:
            dt = min(self.clock.tick(60) / 1000.0, 0.05)
            running = self.handle_events()
            direction = (None if self.modal is not None
                         else self.movement_direction())
            self.update_worm(dt, direction)
            if self.modal is None:
                self.spawn_trail_sparks(dt, direction is not None)
                self.update_particles(dt)
                self.update_items(dt)
            self.update_camera(dt)
            self.draw()
        pygame.quit()


def selftest():
    """Numeric checks quoted in the report: python worm_garden_3d.py --selftest"""
    passed = 0
    failed = 0

    def check(name, condition, detail=""):
        nonlocal passed, failed
        if condition:
            passed += 1
            print(f"  PASS  {name} {detail}")
        else:
            failed += 1
            print(f"  FAIL  {name} {detail}")

    print("[selftest] camera and projection")
    eye = np.array([1.0, 2.0, 3.0])
    target = np.array([4.0, 0.5, 7.0])
    view = view_matrix(eye, target)
    basis = view[:3, :3]
    check("view basis orthonormal",
          bool(np.allclose(basis @ basis.T, np.eye(3), atol=1e-9)))
    centre = eye + (target - eye) * 2.0
    p = view @ np.array([centre[0], centre[1], centre[2], 1.0])
    check("point on the view axis is centred",
          bool(abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9))
    check("camera-space depth is positive", bool(p[2] > 0.0), f"z={p[2]:.2f}")

    print("[selftest] clipping and z-buffer")
    tri = np.array([[[0.0, 0.0, 2.0], [0.0, 0.0, -2.0], [1.0, 0.0, 2.0]]])
    uv0 = np.zeros((3, 2), dtype=np.float32)
    out = list(Renderer._clip_near(tri[0], uv0))
    check("near clip splits a crossing triangle", len(out) == 2, f"{len(out)} tris")
    check("near clip keeps positive depth",
          bool(all(t[0].reshape(-1, 3)[:, 2].min() >= 0.0 for t in out)))

    renderer = Renderer(16, 16)
    focal = (16.0 / 2.0) / math.tan(math.radians(FOV_Y_DEG) / 2.0)
    renderer.begin(np.eye(4), "persp", focal, focal, np.array([0.0, 0.0, 0.0]))

    def quad(z):
        return np.array([[[-1.0, -1.0, z], [1.0, 1.0, z], [1.0, -1.0, z]],
                         [[-1.0, -1.0, z], [-1.0, 1.0, z], [1.0, 1.0, z]]])

    uvs = np.zeros((2, 3, 2), dtype=np.float32)
    renderer.draw(quad(1.0), uvs, to_shade_lut(solid_texture((200, 30, 30))),
                  np.zeros(2, dtype=np.int32))
    renderer.draw(quad(6.0), uvs, to_shade_lut(solid_texture((30, 30, 200))),
                  np.zeros(2, dtype=np.int32))
    pixel = renderer.color[8, 8]
    check("z-buffer keeps the nearer surface", bool(pixel[0] > pixel[2] + 10),
          f"centre={tuple(int(c) for c in pixel)}")

    print("[selftest] game state")
    app = App()
    box = app.colliders[0]
    check("circle collides with a wall box",
          bool(app.circle_blocked((box[0] + box[1]) / 2.0, (box[2] + box[3]) / 2.0)))
    start_x = START_CELL[0] + 0.5
    start_z = START_CELL[1] + 0.5
    check("corridor centre is walkable",
          bool(not app.circle_blocked(start_x, start_z)),
          f"({start_x:.1f}, {start_z:.1f})")

    seen = {START_CELL}
    queue = [START_CELL]
    while queue:
        cell = queue.pop(0)
        for neighbour in app.open_neighbours(cell):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    check("start reaches the finish", FINISH_CELL in seen, f"{len(seen)} cells")
    check("four apples with 50/50/50/100",
          [a["value"] for a in app.apples] == [50, 50, 50, 100])
    check("nine water holes", len(app.water) == WATER_COUNT)
    check("at least one bird", len(app.birds) >= 1, f"{len(app.birds)} birds")

    print("[selftest] jump and butterfly")
    app.worm_y = 0.0
    app.worm_vy = JUMP_SPEED
    app.fly = False
    peak = 0.0
    elapsed = 0.0
    while app.worm_y >= 0.0 and elapsed < 3.0:
        app.worm_y += app.worm_vy * (1.0 / 240.0)
        app.worm_vy -= GRAVITY * (1.0 / 240.0)
        elapsed += 1.0 / 240.0
        peak = max(peak, app.worm_y)
    check("jump peak stays under the walls", bool(0.8 < peak < WALL_H), f"peak={peak:.2f}")
    check("jump hang time 0.7-1.1 s", bool(0.7 < elapsed < 1.1), f"{elapsed:.2f} s")

    app.fly = True
    app.worm_y = FLY_HEIGHT
    app.worm_pos = np.array([START_CELL[0] + 0.5, START_CELL[1] + 0.5])
    before = app.worm_pos.copy()
    for _ in range(30):
        app.update_worm(1.0 / 60.0, (1.0, 0.0))
    check("butterfly flies over walls",
          bool(np.hypot(*(app.worm_pos - before)) > 1.0),
          f"moved {np.hypot(*(app.worm_pos - before)):.2f}")

    print(f"[selftest] {passed} passed, {failed} failed")
    return failed == 0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Worm's Garden Adventure 3D (single file, software renderer)")
    parser.add_argument("--safe", action="store_true",
                        help="no numba, fixed low resolution: use on an unknown PC")
    parser.add_argument("--scale", type=float, default=None,
                        help="fixed render scale 0.35 .. 1.0 (disables auto quality)")
    parser.add_argument("--window", default=None,
                        help="window size, for example 1024x640")
    parser.add_argument("--selftest", action="store_true",
                        help="run the numeric self-tests and exit")
    args = parser.parse_args()

    if args.selftest:
        return 0 if selftest() else 1

    window = None
    if args.window:
        parts = args.window.lower().split("x")
        if len(parts) == 2:
            window = (int(parts[0]), int(parts[1]))
    App(safe=args.safe, window=window, scale=args.scale).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
