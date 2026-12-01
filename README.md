# Worm's Garden Adventure 3D

**GEIAL31L-B2a Computer Graphics Programming — final project**
Author: Jiao Zichen (VR0PCL) · Institute of Informatics, University of Miskolc
Instructor: Dr. Jawad Alshboul

A 2D Pygame maze game converted into a fully three-dimensional game that is drawn by a **software
renderer written from scratch** in Python, NumPy and Pillow. Pygame is used only for the window, input,
timing, the on-screen text overlay and presenting the finished framebuffer — there is no game engine,
no OpenGL and no hidden 3D library. Every vertex transform, projection, clip, triangle fill, depth test
and texture lookup is visible in one readable file.

---

## 1. Requirements

Tested on Windows 11 (x64) with:

| Package | Version tested | Required? |
|---|---|---|
| Python | 3.12.7 | yes |
| pygame | 2.6.1 | yes |
| numpy | 2.3.5 | yes |
| pillow | 11.3.0 | yes |
| numba | 0.68.1 | optional — the game falls back to NumPy if it is missing |

```bat
pip install pygame numpy pillow
pip install numba        :: optional, makes the rasteriser 3-5x faster
```

## 2. Running the game

```bat
cd worm_garden_3d
python worm_garden_3d.py
```

or double-click `run.bat`, which checks the dependencies and installs anything missing.

Optional arguments:

```bat
python worm_garden_3d.py --safe             :: no numba, fixed low resolution (use on an unknown PC)
python worm_garden_3d.py --scale 0.5        :: fixed render scale 0.35-1.0 (disables adaptive quality)
python worm_garden_3d.py --window 1280x800  :: fixed window size
python worm_garden_3d.py --selftest         :: run the 15 numerical tests and exit
```

## 3. Controls

| Key | Action |
|---|---|
| `W A S D` / arrow keys | move (camera-relative, diagonals normalised) |
| `SPACE` | jump; as a butterfly: a short dive to the ground |
| `V` | transform into a butterfly / back into the worm |
| `1` / `2` / `3` | elevated / side / third-person follow camera |
| left mouse drag | orbit the camera |
| mouse wheel | zoom (2.2 – 80 world units) |
| `Q` / `E` | keyboard orbit |
| `Z` / `X` | tilt the camera down / up |
| `P` | toggle perspective / orthographic projection |
| `F` | distance fog — four densities (off, 0.020, 0.045, 0.080) |
| `T` | bilinear / nearest-neighbour texture filtering |
| `F1` / `F3` | wireframe view / depth-buffer debug view |
| `F5` / `F6` / `F7` | render scale up / down / adaptive quality on-off |
| `N` | show / hide the player marker in the elevated view |
| `G` | debug / demo helper: collect all four apples at once |
| `R` | restart the run (level 1, score 0, new maze) |
| `ESC` | quit |
| `ENTER` / `ESC` in a popup | primary button / dismiss |

A left click **without dragging** spawns a 3D firework at the point where the mouse ray hits the floor.

## 4. Gameplay

The rules of the original 2D game are preserved:

- the maze is generated with a depth-first search on a 23 × 15 grid, start on the left, finish on the right;
- four apples per level — three worth 50 points and one gold worth 100;
- **the finish only opens when all four apples have been collected**;
- nine water holes; three birds that patrol the corridors (+1 per level, maximum 8);
- scoring, a level timer and multiple levels; `R` resets everything.

### Height rules

| State | Walls | Water holes | Birds | Apples |
|---|---|---|---|---|
| Worm on the ground | blocked | resets to start | resets to start | collectible |
| Worm airborne (0.89 s) | blocked | **ignored** | **ignored** | too high |
| Butterfly flying (y = 1.80) | **flown over** | ignored | ignored | too high |
| Butterfly diving (y = 0.32) | blocked | resets to start | resets to start | collectible |
| Butterfly diving over a wall | hovers at 1.34 | — | — | — |
| Spirit form (y = 0.85) | flown over | ignored | ignored | collectible |

In short: a jump escapes water and birds but **cannot** clear a wall (peak 0.94 < wall height 1.20);
only the butterfly can pass above the walls.

## 5. Performance (measured, 1600 × 900 window, level 1 at rest)

| Scene | Internal buffer | Triangles drawn | Frame time | FPS |
|---|---|---|---|---|
| Follow view | 935 × 595 (scale 0.85) | 245 | 13.8 ms | 60 |
| Follow view | 550 × 350 (scale 0.50) | 215 | 12.3 ms | 61 |
| Elevated view | 770 × 489 (scale 0.70) | 1 448 | 15.1 ms | 61 |
| Elevated view, NumPy fallback | 770 × 489 (scale 0.70) | ~900 | 76 ms | 13 |
| Bilinear filtering on | 385 × 244 (scale 0.35) | 303 | 55.6 ms | 17.8 |

The rasteriser runs as a numba JIT kernel by default. Without numba the game automatically uses the
vectorised NumPy path and lowers the internal resolution. Six render scales (0.25 – 1.00) can be cycled
with `F5`/`F6`, or left on `F7` adaptive mode, which measures the frame time and adjusts itself.

## 6. Extensions (Part B)

1. **Distance fog** (`F`) — `fog(d) = 1 − exp(−ρ·d)`, applied as one post pass over the finished frame
   using the existing depth buffer. Four densities. Costs under 2 ms.
2. **Bilinear texture filtering** (`T`) — four-tap bilinear sampling instead of nearest-neighbour.
   It runs on the NumPy reference rasteriser for correctness, costs about 6× the sampling time, and the
   game lowers the resolution (and disables the filter if frames stay above 45 ms) to stay playable.
3. **Butterfly and spirit forms** (`V`, and the red X of any popup) — a gameplay extension: flying above
   the walls, immunity to hazards, a dive to collect apples, and a translucent blue spirit with a real
   50 % alpha blend in the rasteriser.

## 7. Tests

```bat
python worm_garden_3d.py --selftest
python tests\test_renderer.py
```
Both run the same 15 numerical checks without opening a window: camera basis orthonormality, projection
of an axis point, near-plane clipping, Z-buffer ordering, circle-versus-wall collision, maze
connectivity, apple values and counts, jump peak and hang time, and butterfly wall clearance. Current
result: **15 passed, 0 failed**.

## 8. Repository contents

```
worm_garden_3d/
├── worm_garden_3d.py              single-file game (renderer + gameplay + tests)
├── run.bat                        dependency check + launcher
├── README.md                      this file
├── Report_Worm_Garden_3D.docx     technical report (6-10 pages)
├── demo/Demo_Worm_Garden_3D.mp4   2-4 minute screen recording
├── demo/Debug_views.mp4           short clip of the F1 / F3 debug views
├── screenshots/                   figures used in the report
├── tests/test_renderer.py         automated test entry point
└── original/Start2Dto3D.py        the provided 2D game, UNMODIFIED, for reference
```

The `original/` folder only contains the course's starting file, unchanged; no code from it is executed
by the 3D game.

### Demonstration video

The recording walks through the elevated view, both projections, camera orbiting, corridor movement, a
vertical jump, apple collection, level completion, birds and particles, both extensions, the butterfly
form and the spirit form.

- Local file: `demo/Demo_Worm_Garden_3D.mp4` (H.264, 1080p, about 50 MB).

## 9. External assets

- **No external images, audio, models or code are used.** Every texture (stone, grass, water, butterfly
  wings) is generated procedurally at run time with Pillow, and every mesh is built from formulas in the
  source file.
- The idea of pre-baking the lighting into a lookup table and of using power-of-two textures so wrapping
  is a bitwise AND was inspired by a public demonstration by another student. The implementation here is
  original and additionally keeps perspective-correct UV interpolation, a textured floor and a layered
  renderer structure.
- Libraries used: Python, pygame, numpy, Pillow, and optionally numba (see the version table above).
