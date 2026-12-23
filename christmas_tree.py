import argparse
import os
import re
import time

import numpy as np
import pygame

TAU = 2 * np.pi

T_SNOW = (0.0, 0.8)
T_TRUNK = (0.3, 0.9)
T_NEEDLE = (0.56, 4.5)
T_GARLAND = (4.5, 6.74)
T_BALLS = (6.74, 8.99)
T_LIGHTS = (8.99, 10.23)
T_GIFTS = (10.23, 12.08)
T_STAR = 12.99
T_MSG = 13.99
T_PULSE = 15.74
LOOP = 20.0
MESSAGE = "MERRY CHRISTMAS 2026"

W, H = 720, 1280
CW, CH = 6, 10
COLS, ROWS = W // CW, H // CH
CX, GROUND_Y, SCALE = 360, 636, 340
TILT, CAM_D, PIVOT = np.radians(10), 5.0, 0.5
PIV_Y = GROUND_Y - PIVOT * np.cos(TILT) * SCALE
ROT_SPEED = np.radians(22)
MSG_ROW, HUD_Y = 68, 710
PANEL = (35, 730, 685, 960)
WIN_BG = (7, 10, 13)
HUD_X0, HUD_X1 = 35, 685
DENSITY = 0.82

Y0, Y1, R0, TIERS, Y_STAR = 0.10, 1.0, 0.46, 5, 1.04

# ----------------------------------------------------------------------------
# Lines 1-37 above are the constants shown in the video (reference values).
# Everything from here on is the v1.1 engine; configure() overrides the layout values.
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# v1.1 - reference constants above come from the video; the live layout below is
# derived from the window size (see configure()), so the tree always fits.
# ----------------------------------------------------------------------------
QUALITY = {"low": (6, 10), "medium": (7, 12), "high": (8, 14)}   # glyph cell size in px
GRID_COLS, GRID_ROWS = 120, 74
R_SCALE = 1.22                  # fuller, wider tree than the video's R0
LIGHT_COUNT = 170
FONTS_MONO = "cascadiamono,consolas,dejavusansmono,menlo,couriernew"
FONTS_UI = "segoeui,inter,helveticaneue,dejavusans,arial"

NEEDLE_RAMP = "\u00b7.:+*#%@"
EXTRA_CH = "oO|'`"
ATLAS_CH = "".join(dict.fromkeys(NEEDLE_RAMP + EXTRA_CH))
GI = {c: i for i, c in enumerate(ATLAS_CH)}
NR = len(NEEDLE_RAMP)

MINT = np.array([104, 240, 156], np.float32)
DEEP = np.array([22, 104, 92], np.float32)
GOLD = np.array([255, 208, 104], np.float32)
LIGHT_COLORS = np.array([(255, 226, 120), (255, 255, 255), (120, 190, 255),
                         (255, 125, 125), (150, 255, 160)], dtype=np.float32)
LDIR = np.array([-0.45, 0.55, 0.70], dtype=np.float32)
LDIR /= np.linalg.norm(LDIR)
HDIR = LDIR + np.array([0, 0, 1], dtype=np.float32)
HDIR /= np.linalg.norm(HDIR)
PHASES = [(0.0, "SNOWFALL"), (T_NEEDLE[0], "TREE GROWING"), (T_GARLAND[0], "GARLAND"),
          (T_BALLS[0], "ORNAMENTS"), (T_LIGHTS[0], "LIGHTS"), (T_GIFTS[0], "GIFTS"),
          (T_GIFTS[1], "STARLIGHT"), (T_MSG, "MERRY CHRISTMAS"), (T_PULSE, "HOLIDAY GLOW")]


def configure(quality="medium"):
    """Derive the whole layout from the chosen glyph size (low / medium / high)."""
    global W, H, CW, CH, COLS, ROWS, CX, GROUND_Y, SCALE, PIV_Y, MSG_ROW, HUD_Y, HUD_X0, HUD_X1
    CW, CH = QUALITY[quality]
    COLS, ROWS = GRID_COLS, GRID_ROWS
    W, H = COLS * CW, ROWS * CH
    CX = W / 2
    GROUND_Y = 0.80 * H
    SCALE = 0.575 * H
    PIV_Y = GROUND_Y - PIVOT * np.cos(TILT) * SCALE
    MSG_ROW = int(0.085 * H)
    HUD_Y = int(0.955 * H)
    HUD_X0 = int(0.05 * W)
    HUD_X1 = W - HUD_X0


configure("medium")


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def prog(t, span):
    return float(clamp01((t - span[0]) / (span[1] - span[0])))


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def pop(x):
    x = clamp01(x)
    c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def lerp3(a, b, t):
    t = np.asarray(t, np.float32)[..., None]
    return a * (1 - t) + b * t


def tree_radius(u):
    """Tiered cone: every tier flares out at its base and tucks in at its top."""
    k = np.clip(np.floor(u * TIERS), 0, TIERS - 1)
    f = u * TIERS - k
    return R0 * R_SCALE * (1 - 0.93 * u) * (1 - 0.26 * f) + 0.012


def rot_dirs(v, rot):
    c, s = np.cos(rot), np.sin(rot)
    xr = v[:, 0] * c + v[:, 2] * s
    zr = -v[:, 0] * s + v[:, 2] * c
    ct, st = np.cos(TILT), np.sin(TILT)
    return xr, v[:, 1] * ct - zr * st, v[:, 1] * st + zr * ct


def project(p, rot):
    q = p.copy()
    q[:, 1] -= PIVOT
    xr, yt, zt = rot_dirs(q, rot)
    k = CAM_D / (CAM_D - zt)
    return CX + SCALE * xr * k, PIV_Y - SCALE * yt * k, zt


def lambert(n, rot):
    xr, yt, zt = rot_dirs(n, rot)
    return clamp01(xr * LDIR[0] + yt * LDIR[1] + zt * LDIR[2])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def jitter(n, rng):
    return rng.uniform(-0.6, 0.6, n).astype(np.float32)


# ----------------------------------------------------------------------------
# Scene geometry (static, built once)
# ----------------------------------------------------------------------------
class Scene:
    def __init__(self, seed, density):
        rng = np.random.default_rng(seed)
        self.rng = rng

        # ground disc
        n = int(1900 * density)
        rho = 0.14 + 0.56 * np.sqrt(rng.random(n))
        a = rng.random(n) * TAU
        self.g_pos = np.stack([rho * np.cos(a), np.zeros(n), rho * np.sin(a)], 1).astype(np.float32)
        self.g_rho = (rho / 0.70).astype(np.float32)
        self.g_j = jitter(n, rng)

        # trunk
        n = int(220 * density)
        y = rng.random(n) * (Y0 + 0.06)
        a = rng.random(n) * TAU
        self.t_pos = np.stack([0.05 * np.cos(a), y, 0.05 * np.sin(a)], 1).astype(np.float32)
        self.t_n = unit(np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1)).astype(np.float32)
        self.t_y = (y / (Y0 + 0.06)).astype(np.float32)
        self.t_j = jitter(n, rng)

        # needles, with the "born" parameters (every glyph falls in as code and locks into place)
        n = int(27000 * density)
        u = np.clip(1 - np.sqrt(rng.random(n)), 0, 0.999)
        a = rng.random(n) * TAU
        k = np.clip(np.floor(u * TIERS), 0, TIERS - 1)
        f = u * TIERS - k
        scallop = 1 + 0.075 * np.sin(9 * a + 2.1 * k) * (0.25 + 0.75 * f)
        shell = 1 - 0.55 * rng.random(n) ** 1.6
        r = tree_radius(u) * scallop * shell
        y = Y0 + u * (Y1 - Y0) + rng.normal(0, 0.006, n)
        self.n_pos = np.stack([r * np.cos(a), y, r * np.sin(a)], 1).astype(np.float32)
        self.n_n = unit(np.stack([np.cos(a), 0.55 * np.ones(n), np.sin(a)], 1)).astype(np.float32)
        self.n_u = u.astype(np.float32)
        self.n_shell = shell.astype(np.float32)
        self.n_flake = rng.random(n) < 0.08
        self.n_tone = rng.uniform(0.80, 1.15, n).astype(np.float32)
        self.n_j = jitter(n, rng)
        span = T_NEEDLE[1] - T_NEEDLE[0]
        delay = u * 0.85 + rng.random(n) * 0.15                 # bottom first
        self.n_t0 = (T_NEEDLE[0] + delay * (span - 1.5)).astype(np.float32)
        self.n_dt = (0.9 + 0.6 * rng.random(n)).astype(np.float32)
        phi = rng.random(n) * TAU
        rho_s = 0.08 + 0.55 * rng.random(n)
        dy = (1.58 - y) + rng.random(n) * 0.6                    # start just above the window
        self.n_off = np.stack([rho_s * np.cos(phi), dy, rho_s * np.sin(phi)], 1).astype(np.float32)
        self.n_trail = rng.random(n) < 0.20
        self.n_showfly = rng.random(n) < 0.55

        # garland: two helical strands
        strands = []
        m = int(900 * density)
        for ph in (0.0, np.pi):
            s_ = np.sort(rng.random(m))
            uu = 0.06 + 0.84 * s_
            ang = s_ * TAU * 4.0 + ph
            rr = tree_radius(uu) * 1.07
            yy = Y0 + uu * (Y1 - Y0) + rng.normal(0, 0.004, m)
            strands.append(np.stack([rr * np.cos(ang), yy, rr * np.sin(ang), s_, ang], 1))
        g = np.concatenate(strands)
        self.ga_pos = g[:, :3].astype(np.float32)
        self.ga_s = g[:, 3].astype(np.float32)
        ang = g[:, 4]
        self.ga_n = unit(np.stack([np.cos(ang), 0.5 * np.ones(len(g)), np.sin(ang)], 1)).astype(np.float32)
        self.ga_j = jitter(len(g), rng)

        # baubles
        nb = 26
        pts = 150
        idx = np.arange(pts) + 0.5
        phi_ = np.arccos(1 - 2 * idx / pts)
        th = np.pi * (1 + 5 ** 0.5) * idx
        fib = np.stack([np.cos(th) * np.sin(phi_), np.cos(phi_), np.sin(th) * np.sin(phi_)], 1)
        pal = [(214, 48, 66), (60, 104, 236), (240, 190, 76), (206, 212, 226)]
        order = rng.permutation(nb)
        self.b_center, self.b_rad, self.b_col, self.b_t = [], [], [], []
        for i in range(nb):
            uu = 0.10 + 0.72 * (i + rng.random() * 0.8) / nb
            ang_ = i * 2.39996 + rng.random() * 0.3
            rr = tree_radius(np.array([uu]))[0]
            self.b_center.append([rr * np.cos(ang_), Y0 + uu * (Y1 - Y0), rr * np.sin(ang_)])
            self.b_rad.append(0.050 * (1 - 0.45 * uu) + 0.012)
            self.b_col.append(pal[i % 4])
            self.b_t.append(order[i] / nb)
        self.b_center = np.array(self.b_center, np.float32)
        self.b_rad = np.array(self.b_rad, np.float32)
        self.b_col = np.array(self.b_col, np.float32)
        self.b_t = np.array(self.b_t, np.float32)
        self.b_fib = fib.astype(np.float32)

        # lights
        n = LIGHT_COUNT
        u = 0.12 + 0.85 * rng.random(n)
        a = rng.random(n) * TAU
        r = tree_radius(u) * 1.05
        self.l_pos = np.stack([r * np.cos(a), Y0 + u * (Y1 - Y0), r * np.sin(a)], 1).astype(np.float32)
        self.l_col = LIGHT_COLORS[rng.integers(0, len(LIGHT_COLORS), n)]
        self.l_ph = (rng.random(n) * TAU).astype(np.float32)
        self.l_sp = rng.uniform(1.6, 3.4, n).astype(np.float32)

        # gifts
        specs = [
            (20, 0.60, 0.17, 0.17, 0.14, 15, (200, 44, 60), (240, 214, 130)),
            (78, 0.57, 0.14, 0.16, 0.12, -20, (196, 202, 214), (214, 70, 84)),
            (140, 0.63, 0.19, 0.15, 0.16, 35, (60, 96, 214), (240, 214, 130)),
            (200, 0.58, 0.15, 0.15, 0.13, 10, (232, 184, 72), (190, 50, 62)),
            (255, 0.63, 0.16, 0.18, 0.15, -30, (200, 44, 60), (240, 240, 236)),
            (318, 0.59, 0.18, 0.14, 0.12, 50, (66, 148, 98), (240, 214, 130)),
        ]
        self.gifts = []
        for kk, (ang, rho_, w, d, h, yaw, col, rib) in enumerate(specs):
            m = int(340 * density)
            areas = np.array([w * d, h * d, h * d, h * w, h * w], np.float64)
            face = rng.choice(5, m, p=areas / areas.sum())
            a1, a2 = rng.random(m), rng.random(m)
            loc = np.zeros((m, 3), np.float32)
            nrm = np.zeros((m, 3), np.float32)
            rb = np.zeros(m, bool)
            rw = 0.17
            for ff in range(5):
                sm = face == ff
                if ff == 0:
                    loc[sm] = np.stack([(a1[sm] - .5) * w, np.full(sm.sum(), h), (a2[sm] - .5) * d], 1)
                    nrm[sm] = (0, 1, 0)
                    rb[sm] = (abs(a1[sm] - .5) < rw / 2) | (abs(a2[sm] - .5) < rw / 2)
                elif ff in (1, 2):
                    sg = 1 if ff == 1 else -1
                    loc[sm] = np.stack([np.full(sm.sum(), sg * w / 2), a1[sm] * h, (a2[sm] - .5) * d], 1)
                    nrm[sm] = (sg, 0, 0)
                    rb[sm] = abs(a2[sm] - .5) < rw / 2
                else:
                    sg = 1 if ff == 3 else -1
                    loc[sm] = np.stack([(a2[sm] - .5) * w, a1[sm] * h, np.full(sm.sum(), sg * d / 2)], 1)
                    nrm[sm] = (0, 0, sg)
                    rb[sm] = abs(a2[sm] - .5) < rw / 2
            cy, sy_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            Rm = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]], np.float32)
            loc, nrm = loc @ Rm.T, nrm @ Rm.T
            c = np.array([rho_ * np.cos(np.radians(ang)), 0, rho_ * np.sin(np.radians(ang))], np.float32)
            self.gifts.append(dict(loc=loc, n=nrm, c=c, rb=rb, col=np.array(col, np.float32),
                                   rib=np.array(rib, np.float32), j=jitter(m, rng), t=kk / len(specs)))

        # falling snow (screen space)
        ns = 150
        self.s_x = rng.random(ns) * W
        self.s_y = rng.random(ns) * H
        self.s_v = rng.uniform(6, 26, ns) * (H / 888)
        self.s_ph = rng.random(ns) * TAU
        self.s_b = rng.uniform(0.22, 0.55, ns)
        self.s_ch = rng.choice([GI["."], GI["."], GI["\u00b7"] if "\u00b7" in GI else GI["."], GI["*"], GI["'"]], ns)

        # background stars
        nst = 80
        self.st_x = rng.random(nst) * W
        self.st_y = rng.random(nst) * (GROUND_Y - 0.14 * H)
        self.st_ph = rng.random(nst) * TAU
        self.st_sp = rng.uniform(0.8, 2.4, nst)

        # star glow sprite
        R = int(0.34 * SCALE)
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        gl = np.exp(-(xx ** 2 + yy ** 2) / (2 * (R / 2.7) ** 2))
        glow = np.zeros((2 * R + 1, 2 * R + 1, 3), np.uint8)
        glow[..., 0], glow[..., 1], glow[..., 2] = 255 * gl, 205 * gl, 72 * gl
        self.glow = pygame.surfarray.make_surface(np.ascontiguousarray(glow.transpose(1, 0, 2)))

    # needle position while it is falling in: swirl + converge on the final spot
    def needle_pos(self, idx, x):
        e = x * x * (3 - 2 * x)
        rem = 1 - e
        ang = rem * 2.4
        c, s = np.cos(ang), np.sin(ang)
        off = self.n_off[idx]
        ox = off[:, 0] * c + off[:, 2] * s
        oz = -off[:, 0] * s + off[:, 2] * c
        k = rem ** 1.25
        return self.n_pos[idx] + np.stack([ox * k, off[:, 1] * k, oz * k], 1)


# ----------------------------------------------------------------------------
# 3D background and foreground effects
# ----------------------------------------------------------------------------
def glow_sprite(r, color):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.clip(1 - np.hypot(xx, yy) / r, 0, 1) ** 2
    rgb = (g[..., None] * np.array(color, np.float32)).astype(np.uint8)
    return pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))


def add_at(screen, sprite, x, y):
    screen.blit(sprite, (float(x) - sprite.get_width() / 2, float(y) - sprite.get_height() / 2),
                special_flags=pygame.BLEND_RGB_ADD)


def draw_sleigh(step):
    """One animation frame of Santa, sleigh and reindeer, facing right."""
    k = 3                                   # draw large, then shrink for smooth edges
    big = pygame.Surface((520 * k, 170 * k), pygame.SRCALPHA)
    P = lambda pts: [(x * k, y * k) for x, y in pts]
    def line(col, a, b, w):
        pygame.draw.line(big, col, (a[0] * k, a[1] * k), (b[0] * k, b[1] * k), w * k)
    def oval(col, x, y, w, h):
        pygame.draw.ellipse(big, col, (x * k, y * k, w * k, h * k))
    def circ(col, x, y, r):
        pygame.draw.circle(big, col, (x * k, y * k), r * k)
    brown, dark, tan = (166, 108, 66), (112, 70, 46), (226, 190, 146)
    red, white, gold = (214, 40, 52), (244, 244, 248), (255, 204, 80)

    line(gold, (108, 92), (452, 76), 2)                      # reins
    for n, x in enumerate((210, 300, 390)):
        ph = step / 12 * TAU + n * 1.6
        y = 82 + 6 * np.sin(ph)
        for hip, off, col in ((8, 0, dark), (48, np.pi, dark), (16, 0.7, brown), (56, np.pi + 0.7, brown)):
            a = 0.75 * np.sin(ph + off)
            knee = (x + hip + 17 * np.sin(a), y + 14 + 17 * np.cos(a))
            hoof = (knee[0] + 16 * np.sin(a - 0.6), knee[1] + 16 * np.cos(a - 0.6))
            line(col, (x + hip, y + 12), knee, 6)
            line(col, knee, hoof, 4)
        oval(brown, x, y, 64, 28)
        line(brown, (x + 54, y + 8), (x + 70, y - 16), 13)   # neck
        oval(brown, x + 60, y - 27, 28, 17)                  # head
        line(brown, (x + 66, y - 24), (x + 58, y - 34), 5)   # ear
        for a, b in (((70, -25), (60, -52)), ((63, -42), (51, -47)), ((61, -48), (68, -60)),
                     ((77, -25), (82, -50)), ((80, -38), (92, -46))):
            line(tan, (x + a[0], y + a[1]), (x + b[0], y + b[1]), 3)
        line(red, (x + 56, y + 6), (x + 66, y - 2), 5)       # collar
        circ(gold, x + 61, y + 4, 3)
        circ((40, 20, 20), x + 77, y - 21, 2)
        circ(tan, x + 3, y + 5, 6)                           # tail
        if n == 2:
            circ((255, 70, 60), x + 88, y - 18, 5)           # red nose

    oval((120, 80, 50), 26, 36, 54, 58)                      # toy sack
    line(gold, (44, 44), (62, 40), 4)
    pygame.draw.rect(big, (60, 150, 110), (30 * k, 34 * k, 20 * k, 20 * k))
    oval(red, 78, 48, 40, 48)                                # Santa
    line(white, (98, 52), (99, 92), 6)
    circ((240, 190, 160), 101, 42, 11)
    oval(white, 93, 44, 22, 22)                              # beard
    pygame.draw.polygon(big, red, P([(89, 36), (112, 34), (80, 14)]))
    line(white, (89, 36), (113, 34), 6)
    circ(white, 80, 14, 6)
    wave = 6 * np.sin(step / 12 * TAU)
    line(red, (108, 60), (130, 40 + wave), 10)               # waving arm
    circ(white, 131, 38 + wave, 6)
    body = [(18, 62), (50, 84), (116, 84), (138, 66), (156, 72), (146, 108), (116, 122), (50, 122), (24, 104)]
    pygame.draw.polygon(big, red, P(body))
    pygame.draw.lines(big, gold, True, P(body), 4 * k)
    for a, b in (((55, 122), (48, 140)), ((115, 122), (122, 140))):
        line(gold, a, b, 4)
    pygame.draw.lines(big, gold, False, P([(20, 134), (40, 142), (140, 142), (164, 130), (170, 114), (158, 108)]), 5 * k)
    return pygame.transform.smoothscale(big, (520, 170))


class Sleigh:
    def __init__(self):
        self.frames = [draw_sleigh(i) for i in range(12)]
        self.dust = [glow_sprite(r, c) for c in ((255, 220, 120), (170, 220, 255)) for r in (3, 5, 8)]

    @staticmethod
    def path(t):
        """Two passes per loop: a distant one going right, a closer one coming back."""
        near = t >= 10.0
        a = (t % 10.0) / 10.0
        direction = -1 if near else 1
        x = W * (-0.4 + 1.8 * a) if not near else W * (1.4 - 1.8 * a)
        y = H * ((0.34 if near else 0.24) - 0.11 * np.sin(np.pi * a) + 0.012 * np.sin(a * TAU * 3))
        width = W * ((0.40 + 0.18 * np.sin(np.pi * a)) if near else (0.24 + 0.08 * a))
        tilt = direction * 11 * np.cos(np.pi * a)
        return float(x), float(y), float(width), float(tilt), direction

    def draw(self, screen, t):
        # stardust trail follows where the sleigh has just been
        for i in range(1, 46):
            t2 = t - i * 0.045
            if t2 < 0 or int(t2 / 10) != int(t / 10):
                break
            x, y, w, _, d = self.path(t2)
            spr = self.dust[(i % 2) * 3 + (2 if i < 10 else 1 if i < 24 else 0)]
            spr.set_alpha(int(255 * (1 - i / 46)))
            add_at(screen, spr, x - d * w * 0.34 + 7 * np.sin(i * 9.1 + t * 5),
                   y + w * 0.07 + i * 0.5 + 9 * np.sin(i * 4.7 + t * 7))
        x, y, w, tilt, d = self.path(t)
        img = self.frames[int(t * 16) % 12]
        if d < 0:
            img = pygame.transform.flip(img, True, False)
        img = pygame.transform.rotozoom(img, tilt, w / 520)
        screen.blit(img, (x - img.get_width() / 2, y - img.get_height() / 2))


def ground_rings(screen, t):
    """Neon rings lying on the floor in true perspective, spinning at different speeds."""
    if t < T_SNOW[1]:
        return
    a = np.linspace(0, TAU, 121)
    for n, (r, col, sp) in enumerate(((0.72, (40, 200, 150), 0.5), (0.86, (190, 140, 50), -0.35),
                                      (1.00, (60, 120, 220), 0.25))):
        pos = np.stack([r * np.cos(a + t * sp), np.full(len(a), 0.0), r * np.sin(a + t * sp)], 1).astype(np.float32)
        x, y, _ = project(pos, 0.0)
        for i in range(120):
            if i % 10 < 7:
                pygame.draw.aaline(screen, col, (float(x[i]), float(y[i])), (float(x[i + 1]), float(y[i + 1])))


def glints(screen, t, rot, pos, n_on):
    """Sharp four-point flashes on the tree lights."""
    if n_on <= 0:
        return
    x, y, z = project(pos[:n_on], rot)
    for i in range(0, n_on, 4):
        f = max(0.0, np.sin(t * 3.1 + i * 1.7)) ** 8
        if f > 0.15 and z[i] > 0:
            px, py, L = float(x[i]), float(y[i]), 4 + 15 * f
            col = (int(255 * f), int(245 * f), int(210 * f))
            for dx, dy in ((L, 0), (0, L), (L * .35, L * .35), (L * .35, -L * .35)):
                pygame.draw.aaline(screen, col, (px - dx, py - dy), (px + dx, py + dy))
            pygame.draw.circle(screen, (255, 255, 255), (px, py), 2)


def searchlights(screen, t):
    layer = pygame.Surface((W, H))
    for side, col in ((0.08, (10, 28, 36)), (0.92, (32, 16, 34))):
        a = -np.pi / 2 + (0.5 - side) * 0.7 + 0.28 * np.sin(t * TAU / 10 + side * 5)
        base = (W * side, H * 0.80)
        for spread, k in ((0.10, 0.5), (0.045, 1.0)):
            ends = [(base[0] + H * np.cos(a + d), base[1] + H * np.sin(a + d)) for d in (-spread, spread)]
            pygame.draw.polygon(layer, [int(c * k) for c in col], [base, *ends])
        screen.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        layer.fill((0, 0, 0))


class Effects:
    def __init__(self, seed):
        rng = np.random.default_rng(seed + 1)
        self.cache = {}
        self.sleigh = Sleigh()
        # aurora is computed small and stretched, so it stays fast and soft
        self.ax = np.linspace(0, 1, 120, dtype=np.float32)[:, None]
        self.ay = np.linspace(0, 1, 90, dtype=np.float32)[None, :]
        self.aurora_small = pygame.Surface((120, 90))
        self.aurora_big = pygame.Surface((W, int(H * 0.62)))
        self.moon_halo = glow_sprite(int(W * 0.14), (60, 80, 120))
        # three mountain / forest layers, wider than the window for parallax
        self.layers = []
        for base, amp, col, trees in ((0.66, 0.11, (18, 34, 52), 0), (0.72, 0.07, (11, 24, 36), 40),
                                      (0.77, 0.035, (6, 15, 22), 26)):
            surf = pygame.Surface((W + 120, H), pygame.SRCALPHA)
            xs = np.linspace(0, W + 120, 24)
            ys = H * base - rng.random(24) * H * amp
            pygame.draw.polygon(surf, col, [(0, H * 0.82), *zip(xs, ys), (W + 120, H * 0.82)])
            for _ in range(trees):
                x = rng.random() * (W + 120)
                y = float(np.interp(x, xs, ys)) + 8
                h = H * (0.025 + 0.04 * rng.random())
                for k in range(3):
                    top = y - h + k * h * 0.22
                    half = h * (0.16 + 0.07 * k)
                    pygame.draw.polygon(surf, col, [(x, top), (x - half, top + h * 0.5), (x + half, top + h * 0.5)])
            self.layers.append(surf)
        # snow with real depth: near flakes are bigger, faster and brighter
        n = 190
        self.depth = rng.random(n) ** 2
        self.sx, self.sy, self.ph = rng.random(n) * W, rng.random(n) * H, rng.random(n) * TAU
        self.flakes = [glow_sprite(r, (170, 195, 225)) for r in (2, 3, 4, 6, 9)]
        # orbiting fairy-light ribbons
        self.orbs = [glow_sprite(r, c) for c in ((255, 200, 90), (90, 210, 255)) for r in (3, 5, 8, 11)]
        # fireworks
        d = rng.normal(0, 1, (90, 3))
        self.burst = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
        self.sparks = [glow_sprite(5, c) for c in ((255, 90, 110), (255, 210, 90), (100, 190, 255), (150, 255, 160))]

    def background(self, screen, t, sway):
        # aurora curtains
        x, y = self.ax, self.ay
        img = np.zeros((120, 90, 3), np.float32)
        for k, col in enumerate(((30, 190, 120), (40, 110, 200), (130, 60, 170))):
            mid = 0.28 + 0.12 * k + 0.09 * np.sin(x * (5 + 2 * k) + t * (0.6 + 0.2 * k) + k * 2)
            d = y - mid
            curtain = np.exp(-(d / np.where(d < 0, 0.19, 0.045)) ** 2)
            folds = 0.65 + 0.35 * np.sin(x * 34 + 3 * np.sin(x * 9 - t) + t * 1.4 + k)
            img += (curtain * folds)[..., None] * np.array(col, np.float32) * 0.42
        pygame.surfarray.blit_array(self.aurora_small, np.clip(img, 0, 255).astype(np.uint8))
        pygame.transform.smoothscale(self.aurora_small, self.aurora_big.get_size(), self.aurora_big)
        screen.blit(self.aurora_big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        # moon
        mx, my, r = W * 0.82, H * 0.21, int(W * 0.045)
        add_at(screen, self.moon_halo, mx, my)
        pygame.draw.circle(screen, (226, 232, 244), (mx, my), r)
        for dx, dy, cr in ((-.3, -.2, .22), (.25, .15, .28), (-.1, .45, .14)):
            pygame.draw.circle(screen, (196, 204, 222), (mx + dx * r, my + dy * r), cr * r)
        # shooting stars
        for start, x0, y0 in ((1.6, .05, .10), (6.2, .45, .05), (11.4, .15, .24), (17.0, .55, .14)):
            a = (t - start) / 1.1
            if 0 < a < 1:
                hx, hy = W * (x0 + 0.42 * a), H * (y0 + 0.17 * a)
                for i in range(14):
                    f = (1 - i / 14) * np.sin(np.pi * a)
                    pygame.draw.line(screen, (int(220 * f), int(235 * f), int(255 * f)),
                                     (hx - i * 7, hy - i * 2.8), (hx - (i + 1) * 7, hy - (i + 1) * 2.8), 2)
        searchlights(screen, t)
        self.sleigh.draw(screen, t)
        for i, layer in enumerate(self.layers):
            screen.blit(layer, (-60 + sway * (10 + 20 * i), 0))

    def ribbons(self, screen, t, front):
        """Two spirals of light circling the tree; split into back and front for depth."""
        if t < T_GARLAND[0]:
            return
        grow = float(smooth((t - T_GARLAND[0]) / 2.5))
        for s in range(2):
            i = np.arange(70)
            u = (i / 70 * 0.9 + t * 0.07) % 1.0
            a = u * TAU * 2.5 + t * 1.3 + s * np.pi
            r = 0.62 * (1 - 0.72 * u)
            pos = np.stack([r * np.cos(a), 0.08 + u * 0.98, r * np.sin(a)], 1).astype(np.float32)
            px, py, z = project(pos, 0.0)
            for k in np.nonzero(((z > 0) == front) & (u < grow))[0]:
                size = int(np.clip((z[k] + 0.7) * 2.6, 0, 3))
                add_at(screen, self.orbs[s * 4 + size], px[k], py[k])

    def fireworks(self, screen, t):
        for n, (start, x, y) in enumerate(((14.2, .18, .27), (15.4, .80, .34), (16.3, .30, .18),
                                           (17.3, .72, .17), (18.2, .15, .38))):
            a = (t - start) / 1.7
            if not 0 < a < 1:
                continue
            spread = W * 0.19 * (1 - (1 - a) ** 3)
            spr = self.sparks[n % 4]
            spr.set_alpha(int(255 * (1 - a) ** 0.7))
            for back in (1.0, 0.82):                      # the second pass is a short trail
                for dx, dy, dz in self.burst:
                    k = 1 + 0.25 * dz
                    add_at(screen, spr, W * x + dx * spread * k * back, H * y + dy * spread * k * back + 60 * a * a)

    def snow(self, screen, t):
        d = self.depth
        ys = (self.sy + (18 + 90 * d) * t) % H
        xs = (self.sx + (8 + 26 * d) * np.sin(t * 0.8 + self.ph)) % W
        for x, y, z in zip(xs, ys, d):
            add_at(screen, self.flakes[int(z * 4.99)], x, y)

    def reflection(self, screen):
        """Mirror the tree on an icy floor."""
        top, depth = int(GROUND_Y), H - int(GROUND_Y)
        src = screen.subsurface((0, top - depth, W, depth)).copy()
        mirror = pygame.transform.flip(src, False, True)
        mirror = pygame.transform.smoothscale(pygame.transform.smoothscale(mirror, (W // 3, depth // 3)), (W, depth))
        for i in range(0, depth, 4):
            v = int(120 * (1 - i / depth))
            mirror.fill((v, v, v), (0, i, W, 4), special_flags=pygame.BLEND_RGB_MULT)
        screen.blit(mirror, (0, top + 6), special_flags=pygame.BLEND_RGB_ADD)


# ----------------------------------------------------------------------------
# Renderer
# ----------------------------------------------------------------------------
def spaced(surface, font, text, x, y, color, spacing, alpha=255, right=False, center=False):
    glyphs = [font.render(c, True, color) for c in text]
    total = sum(g.get_width() for g in glyphs) + spacing * (len(glyphs) - 1)
    if right:
        x -= total
    elif center:
        x -= total / 2
    for g in glyphs:
        g.set_alpha(alpha)
        surface.blit(g, (x, y))
        x += g.get_width() + spacing
    return total


class Renderer:
    def __init__(self, scene, message, bloom=True):
        self.sc = scene
        self.message = message
        self.bloom = bloom
        self.atlas = self._build_atlas()
        self.ui = pygame.font.SysFont(FONTS_UI, max(11, int(0.0155 * H)), bold=True)
        self.ui_small = pygame.font.SysFont(FONTS_UI, max(10, int(0.0128 * H)), bold=True)
        self.msg_font = pygame.font.SysFont(FONTS_UI, int(0.043 * H), bold=True)
        self.canvas_surf = pygame.Surface((W, ROWS * CH))
        self._idx = np.empty((ROWS, COLS), np.int32)
        self._colg = np.empty((ROWS, COLS, 3), np.float32)
        self._bg_cells = np.empty((ROWS, COLS), np.float32)
        self._canvas_pixels = np.empty((ROWS, COLS, CH, CW, 3), np.uint8)
        self.msg_h = int(0.13 * H)
        self.msg_layer = pygame.Surface((W, self.msg_h))
        self.msg_glow_small = pygame.Surface((max(1, W // 5), max(1, self.msg_h // 5)))
        self.msg_glow_full = pygame.Surface((W, self.msg_h))
        self.bloom_small = pygame.Surface((max(1, W // 7), max(1, H // 7)))
        self.bloom_full = pygame.Surface((W, H))
        self.letters = 0
        self.lights_on = 0
        self.fps = 0.0
        self.bg = self._build_bg()
        self.vignette = self._build_vignette()
        self.rays = self._build_rays()
        self.fx = Effects(2026)
        self.drag_yaw = 0.0
        self.drag_tilt = 0.0

    # -- static assets -----------------------------------------------------
    def _build_atlas(self):
        font = pygame.font.SysFont(FONTS_MONO, max(8, int(CW / 0.60)), bold=True)
        atlas = np.zeros((len(ATLAS_CH), CH, CW), np.float32)
        for i, c in enumerate(ATLAS_CH):
            ch = c
            if font.metrics(c)[0] is None:
                ch = "."
            s = font.render(ch, True, (255, 255, 255))
            tile = pygame.Surface((CW, CH))
            tile.blit(s, ((CW - s.get_width()) // 2, (CH - s.get_height()) // 2))
            atlas[i] = pygame.surfarray.array3d(tile)[..., 0].T.astype(np.float32) / 255.0
        atlas /= np.maximum(atlas.max(axis=(1, 2), keepdims=True), 1e-3)
        return atlas

    def _build_bg(self):
        xx, yy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        v = yy / H
        top, bot = np.array([10, 20, 27], np.float32), np.array([4, 8, 11], np.float32)
        img = top[None, None, :] * (1 - v[..., None]) + bot[None, None, :] * v[..., None]
        d = np.hypot(xx - CX, (yy - (GROUND_Y - 0.32 * SCALE)) * 1.1) / (0.78 * H)
        img += (np.clip(1 - d, 0, 1) ** 2)[..., None] * np.array([20, 64, 52], np.float32) * 0.8
        return pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8))

    def _build_vignette(self):
        xx, yy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        d = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
        a = (np.clip((d - 0.62) / 0.75, 0, 1) ** 1.7 * 190).astype(np.uint8)
        surf = pygame.Surface((W, H), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))
        pygame.surfarray.pixels_alpha(surf)[:] = a
        return surf

    def _build_rays(self):
        L = int(0.12 * SCALE)
        size = 2 * L + 1
        arr = np.zeros((size, size, 3), np.float32)
        xs = np.arange(-L, L + 1)
        fall = np.clip(1 - np.abs(xs) / L, 0, 1) ** 2
        arr[L, :, :] = fall[:, None] * np.array([255, 232, 150])
        arr[:, L, :] = fall[:, None] * np.array([255, 232, 150])
        for d in (-1, 1):                                          # soft 2px thickness
            arr[L + d, :, :] = 0.45 * fall[:, None] * np.array([255, 232, 150])
            arr[:, L + d, :] = 0.45 * fall[:, None] * np.array([255, 232, 150])
        return pygame.surfarray.make_surface(np.ascontiguousarray(arr.transpose(1, 0, 2)).astype(np.uint8))

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _emit(buf, sx, sy, z, col, b, jit=None, chars=None):
        keep = b > 0.03
        if not keep.any():
            return
        sx, sy, z, col, b = sx[keep], sy[keep], z[keep], col[keep], b[keep]
        j = jit[keep] if jit is not None else 0
        ramp = np.clip((clamp01(b) * (NR - 1) + j + 0.5).astype(np.int32), 0, NR - 1)
        if chars is None:
            ch = ramp
        else:
            cc = chars[keep] if np.ndim(chars) else np.full(len(sx), chars, np.int32)
            ch = np.where(cc >= 0, cc, ramp)
        buf.append((sx, sy, z, col, b, ch))

    # -- frame -------------------------------------------------------------
    def frame(self, t, screen):
        global TILT, PIV_Y
        # gently floating camera (plus whatever you drag with the mouse)
        TILT = np.radians(10 + 3 * np.sin(t * TAU / LOOP * 2) + self.drag_tilt)
        PIV_Y = GROUND_Y - PIVOT * np.cos(TILT) * SCALE
        sway = float(np.sin(t * TAU / LOOP))
        sc = self.sc
        rot = ROT_SPEED * t + self.drag_yaw
        buf = []
        deep = lambda n, v=-50.0: np.full(n, v, np.float32)
        pulse = t >= T_PULSE

        # twinkling background stars and snow
        if t > 0.1:
            tw = 0.5 + 0.5 * np.sin(t * sc.st_sp + sc.st_ph)
            col = np.tile(np.array([[185, 205, 225]], np.float32), (len(tw), 1))
            self._emit(buf, sc.st_x, sc.st_y, deep(len(tw), -52), col,
                       0.12 + 0.45 * tw * smooth(t / 1.5), chars=np.full(len(tw), GI["."], np.int32))
        if t > 0.2:
            fade = smooth(t / T_SNOW[1])
            sy = (sc.s_y + sc.s_v * t) % H
            sx = (sc.s_x + 9 * np.sin(t * 0.7 + sc.s_ph)) % W
            col = np.tile(np.array([[150, 168, 182]], np.float32), (len(sx), 1))
            self._emit(buf, sx, sy, deep(len(sx), -51), col, sc.s_b * fade, chars=sc.s_ch.astype(np.int32))

        self._birth(buf, t, rot)

        # ground disc
        p = smooth(prog(t, T_SNOW))
        if p > 0:
            vis = sc.g_rho <= p
            sx, sy, z = project(sc.g_pos[vis], rot)
            col = np.tile(np.array([[84, 128, 126]], np.float32), (vis.sum(), 1))
            self._emit(buf, sx, sy, z - 2, col, np.full(vis.sum(), 0.26, np.float32), sc.g_j[vis])

        # trunk base
        p = smooth(prog(t, T_TRUNK))
        if p > 0:
            vis = sc.t_y <= p
            sx, sy, z = project(sc.t_pos[vis], rot)
            b = 0.55 * (0.35 + 0.65 * lambert(sc.t_n[vis], rot))
            col = np.tile(np.array([[160, 108, 66]], np.float32), (vis.sum(), 1))
            self._emit(buf, sx, sy, z, col, b, sc.t_j[vis])

        self._needles(buf, t, rot, pulse)

        # garland
        p = smooth(prog(t, T_GARLAND))
        if t >= T_GARLAND[0] and p > 0:
            vis = sc.ga_s <= p
            sx, sy, z = project(sc.ga_pos[vis], rot)
            lam = lambert(sc.ga_n[vis], rot)
            sparkle = 0.85 + 0.15 * np.sin(t * 5 + sc.ga_pos[vis][:, 1] * 40)
            b = 0.78 * (0.55 + 0.55 * lam) * sparkle
            col = np.tile(np.array([[255, 196, 146]], np.float32), (vis.sum(), 1))
            self._emit(buf, sx, sy, z + 0.02, col, b, chars=np.full(vis.sum(), GI["o"], np.int32))

        # baubles
        if t >= T_BALLS[0]:
            pb = prog(t, T_BALLS)
            tt = (pb * 1.3 - sc.b_t * 0.8) / 0.25
            for i in range(len(sc.b_rad)):
                s = float(pop(np.array(tt[i])))
                if tt[i] <= 0 or s <= 0:
                    continue
                nrm = sc.b_fib
                pos = sc.b_center[i] + nrm * sc.b_rad[i] * s
                sx, sy, z = project(pos, rot)
                lam = lambert(nrm, rot)
                xr, yt, zt = rot_dirs(nrm, rot)
                spec = clamp01(xr * HDIR[0] + yt * HDIR[1] + zt * HDIR[2]) ** 22
                b = (0.30 + 0.80 * lam + 1.1 * spec) * (zt > -0.15)
                col = np.tile(sc.b_col[i], (len(sx), 1)) * (1 - spec[:, None]) + 255 * spec[:, None]
                chars = np.where(b > 0.95, GI["@"], np.where(b > 0.6, GI["O"], GI["o"])).astype(np.int32)
                self._emit(buf, sx, sy, z + 0.05, col, b, chars=chars)

        # lights
        pl = prog(t, T_LIGHTS)
        n_on = int(LIGHT_COUNT * pl) if t >= T_LIGHTS[0] else 0
        self.lights_on = n_on
        if n_on > 0:
            sx, sy, z = project(sc.l_pos[:n_on], rot)
            speed = 1.8 if pulse else 1.0
            tw = 0.5 + 0.5 * np.sin(t * sc.l_sp[:n_on] * speed + sc.l_ph[:n_on])
            b = (0.6 + 0.8 * tw) * (z > -0.55)
            col = sc.l_col[:n_on]
            self._emit(buf, sx, sy, z + 0.1, col, b, chars=np.full(n_on, GI["*"], np.int32))
            if pulse:
                for dx, dy in ((-CW, 0), (CW, 0), (0, -CH), (0, CH)):
                    self._emit(buf, sx + dx, sy + dy, z + 0.09, col * 0.8, b * tw * 0.9,
                               chars=np.full(n_on, GI["."], np.int32))

        # gifts
        if t >= T_GIFTS[0]:
            pg = prog(t, T_GIFTS)
            for gf in sc.gifts:
                tt = (pg * 1.4 - gf["t"] * 0.9) / 0.3
                s = float(pop(np.array(tt)))
                if tt <= 0 or s <= 0:
                    continue
                pos = gf["c"] + gf["loc"] * s
                sx, sy, z = project(pos, rot)
                lam = lambert(gf["n"], rot)
                b = 0.34 + 0.85 * lam
                col = np.where(gf["rb"][:, None], gf["rib"], gf["col"])
                self._emit(buf, sx, sy, z + 0.08, col, b, gf["j"])

        star = None
        if t >= T_GIFTS[1]:
            ps = prog(t, (T_GIFTS[1], T_STAR))
            drop = (1 - float(pop(np.array(ps)))) * 0.8
            sx0, sy0, _ = project(np.array([[0, Y_STAR + drop, 0]], np.float32), 0.0)
            star = (float(sx0[0]), float(sy0[0]), float(clamp01(ps * 3)))

        # rasterise glyphs to the cell grid (nearest wins)
        idx = self._idx
        colg = self._colg
        bg = self._bg_cells
        idx.fill(-1)
        colg.fill(0)
        bg.fill(0)
        if buf:
            sx = np.concatenate([a[0] for a in buf]); sy = np.concatenate([a[1] for a in buf])
            z = np.concatenate([a[2] for a in buf]); col = np.concatenate([a[3] for a in buf])
            b = np.concatenate([a[4] for a in buf]); ch = np.concatenate([a[5] for a in buf])
            cx = np.floor(sx / CW).astype(np.int32)
            cy = np.floor(sy / CH).astype(np.int32)
            ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)
            cx, cy, z, col, b, ch = cx[ok], cy[ok], z[ok], col[ok], b[ok], ch[ok]
            order = np.argsort(z)
            cx, cy, col, b, ch = cx[order], cy[order], col[order], b[order], ch[order]
            idx[cy, cx] = ch
            colg[cy, cx] = col
            bg[cy, cx] = b
        occ = idx >= 0
        self.letters = int(occ.sum())
        ys, xs = np.nonzero(occ)
        canvas = self._canvas_pixels
        canvas.fill(0)
        if len(ys):
            level = np.clip(0.30 + 0.85 * bg[ys, xs], 0, 1.3)[:, None]
            c = np.clip(colg[ys, xs] * level, 0, 255)
            canvas[ys, xs] = (self.atlas[idx[ys, xs]][..., None] * c[:, None, None, :]).astype(np.uint8)
        img = canvas.transpose(1, 3, 0, 2, 4).reshape(W, ROWS * CH, 3)
        pygame.surfarray.blit_array(self.canvas_surf, img)

        # compose
        screen.blit(self.bg, (0, 0))
        self.fx.background(screen, t, sway)
        self.fx.fireworks(screen, t)
        self.fx.ribbons(screen, t, front=False)
        ground_rings(screen, t)
        if star is not None:
            self._star_glow(screen, t, *star)
        screen.blit(self.canvas_surf, (0, 0), special_flags=pygame.BLEND_ADD)
        if self.bloom:
            self._bloom(screen, 0.34 if not pulse else 0.44)
        if star is not None:
            self._draw_star(screen, t, *star)
        self.fx.ribbons(screen, t, front=True)
        glints(screen, t, rot, sc.l_pos, n_on)
        self.fx.reflection(screen)
        self.fx.snow(screen, t)
        self._message(screen, t)
        self._hud(screen, t, rot)
        screen.blit(self.vignette, (0, 0))

    # -- scene pieces --------------------------------------------------------
    def _birth(self, buf, t, rot):
        """Seed spark, expanding ground rings and a light pillar: the moment the tree is born."""
        if t < 0.05:
            return
        # spark at the root
        k = float(smooth(t / 0.30)) * (1 - float(smooth((t - T_NEEDLE[0]) / 0.7)))
        if k > 0:
            sx, sy, z = project(np.array([[0, 0.03, 0]], np.float32), rot)
            self._emit(buf, sx, sy, z + 1, np.array([[226, 255, 240]], np.float32),
                       np.array([1.25 * k * (0.85 + 0.15 * np.sin(t * 34))], np.float32), chars=GI["*"])
        # ripples
        ang = np.linspace(0, TAU, 130, endpoint=False)
        for t_k in (0.30, 0.66, 1.02):
            age = t - t_k
            if 0 <= age < 1.6:
                r = 0.80 * (1 - (1 - age / 1.6) ** 2)
                fade = (1 - age / 1.6) ** 1.4
                pos = np.stack([r * np.cos(ang), np.full(len(ang), 0.01), r * np.sin(ang)], 1).astype(np.float32)
                sx, sy, z = project(pos, rot)
                col = np.tile(np.array([[120, 255, 190]], np.float32), (len(ang), 1))
                self._emit(buf, sx, sy, z - 1, col, np.full(len(ang), 0.95 * fade, np.float32), chars=GI["."])
        # pillar of light through the centre
        if T_TRUNK[0] <= t < 3.4:
            grow = float(smooth(prog(t, (0.3, 1.25))))
            fade = 1 - float(smooth((t - 1.4) / 1.7))
            ys_ = np.linspace(0.0, grow * (Y1 + 0.06), 110)
            pos = np.stack([np.zeros_like(ys_), ys_, np.zeros_like(ys_)], 1).astype(np.float32)
            sx, sy, z = project(pos, rot)
            col = np.tile(np.array([[170, 255, 224]], np.float32), (len(ys_), 1))
            ch = np.where(np.arange(len(ys_)) % 2 == 0, GI["|"], GI[":"]).astype(np.int32)
            flick = 0.7 + 0.3 * np.sin(t * 22 + ys_ * 40)
            self._emit(buf, sx, sy, z + 0.2, col, (0.95 * fade * flick).astype(np.float32), chars=ch)

    def _needles(self, buf, t, rot, pulse):
        sc = self.sc
        x = (t - sc.n_t0) / sc.n_dt
        live = np.nonzero(x > 0)[0]
        if len(live) == 0:
            return
        xl = np.clip(x[live], 0, 1).astype(np.float32)
        pos = sc.needle_pos(live, xl)
        sx, sy, z = project(pos, rot)
        fly = xl < 1.0
        nrm = sc.n_n[live]
        xr, yt, zt = rot_dirs(nrm, rot)
        lam = clamp01(xr * LDIR[0] + yt * LDIR[1] + zt * LDIR[2])
        rim = clamp01(1 - np.abs(zt)) ** 2
        near = clamp01((z + 0.6) / 1.2)
        shell = sc.n_shell[live]
        breathe = 1.0 + (0.10 * np.sin(t * 3.0) if pulse else 0.0)
        b = 0.98 * breathe * (0.26 + 0.74 * lam) * (0.55 + 0.45 * near) * (0.30 + 0.70 * shell) * sc.n_tone[live]
        light = clamp01(0.25 + 0.75 * lam)
        col = lerp3(DEEP, MINT, light) + rim[:, None] * np.array([26, 60, 110], np.float32)
        col[sc.n_flake[live]] = (222, 240, 238)
        # landing flash: a white-hot pop the instant a glyph locks into place
        age = t - (sc.n_t0[live] + sc.n_dt[live])
        flash = np.where(age >= 0, np.exp(-np.maximum(age, 0) * 5.0), 0.0).astype(np.float32)
        col = col * (1 - 0.8 * flash[:, None]) + 255 * 0.8 * flash[:, None]
        b = b + 0.6 * flash
        chars = np.full(len(live), -1, np.int32)
        if fly.any():
            chars = np.where(fly, GI["·"], -1).astype(np.int32)
            col[fly] = np.array([168, 246, 202], np.float32)
            b = np.where(fly, (0.34 + 0.52 * xl) * sc.n_showfly[live], b)
        self._emit(buf, sx, sy, z, col, b.astype(np.float32), sc.n_j[live], chars)
        # rain trails behind the falling glyphs
        tr = fly & sc.n_trail[live] & sc.n_showfly[live]
        if tr.any():
            ids = live[tr]
            for kk in (1, 2):
                xk = np.clip(xl[tr] - 0.05 * kk, 0, 1).astype(np.float32)
                p2 = sc.needle_pos(ids, xk)
                tsx, tsy, tz = project(p2, rot)
                tc = np.tile(np.array([[70, 210, 150]], np.float32), (len(ids), 1))
                self._emit(buf, tsx, tsy, tz - 0.05, tc, np.full(len(ids), 0.42 / kk, np.float32),
                           chars=GI["."])

    # -- overlays ----------------------------------------------------------
    def _bloom(self, screen, strength):
        """A lightweight reusable glow pass."""
        h = ROWS * CH
        small = self.bloom_small
        pygame.transform.smoothscale(self.canvas_surf, small.get_size(), small)
        v = int(255 * strength * 0.72)
        small.fill((v, v, v), special_flags=pygame.BLEND_MULT)
        pygame.transform.scale(small, (W, h), self.bloom_full)
        screen.blit(self.bloom_full, (0, 0), special_flags=pygame.BLEND_ADD)

    def _star_glow(self, screen, t, x, y, fade):
        pulse = (0.5 + 0.5 * np.sin(t * 4.0)) if t >= T_PULSE else 0.5
        k = (0.60 + 0.40 * pulse) * fade
        tmp = self.sc.glow
        tmp.set_alpha(int(255 * k))
        screen.blit(tmp, (x - tmp.get_width() / 2, y - tmp.get_height() / 2), special_flags=pygame.BLEND_ADD)
        tmp.set_alpha(255)

    def _draw_star(self, screen, t, x, y, fade):
        pulse = (0.5 + 0.5 * np.sin(t * 4.0)) if t >= T_PULSE else 0.5
        Ro = 0.078 * SCALE * (1 + 0.07 * pulse * (t >= T_PULSE))
        ss = 4
        size = int(Ro * 2 + 8)
        big = pygame.Surface((size * ss, size * ss), pygame.SRCALPHA)
        c = size * ss / 2

        def poly(R, r, col):
            ang = -np.pi / 2 + np.arange(10) * np.pi / 5
            rad = np.where(np.arange(10) % 2 == 0, R, r) * ss
            pygame.draw.polygon(big, col, [(c + rr * np.cos(a), c + rr * np.sin(a)) for rr, a in zip(rad, ang)])

        poly(Ro, Ro * 0.45, (255, 196, 52, 255))
        poly(Ro * 0.78, Ro * 0.36, (255, 224, 100, 255))
        poly(Ro * 0.45, Ro * 0.22, (255, 246, 180, 255))
        sprite = pygame.transform.smoothscale(big, (size, size))
        sprite.set_alpha(int(255 * fade))
        # rays: always a hint, strong during the celebration
        ray = self.rays
        ray.set_alpha(int(255 * fade * (0.30 if t < T_PULSE else 0.55 + 0.35 * pulse)))
        scale = 1.0 + (0.25 * pulse if t >= T_PULSE else 0.0)
        rs = pygame.transform.smoothscale(ray, (int(ray.get_width() * scale), int(ray.get_height() * scale)))
        screen.blit(rs, (x - rs.get_width() / 2, y - rs.get_height() / 2), special_flags=pygame.BLEND_RGB_ADD)
        screen.blit(sprite, (x - size / 2, y - size / 2))

    def _message(self, screen, t):
        if t < T_MSG:
            return
        n = len(self.message)
        p = prog(t, (T_MSG, T_PULSE))
        shown = int(np.ceil(p * n))
        adv = 0.034 * W
        x0 = W / 2 - adv * (n - 1) / 2
        layer = self.msg_layer
        layer.fill((0, 0, 0))
        cy = self.msg_h / 2
        sweep = ((t - T_PULSE) * 9) % (n + 8) - 4 if t >= T_PULSE else -99
        for i in range(shown):
            ch = self.message[i]
            if ch == " ":
                continue
            age = (p * n - i) * ((T_PULSE - T_MSG) / n)
            alpha = float(clamp01(age / 0.14))
            base = lerp3(MINT, GOLD, i / max(1, n - 1))
            bright = 1.0 + (0.55 * np.exp(-((i - sweep) ** 2) / 5.0) if t >= T_PULSE else 0.0)
            col = tuple(int(v) for v in np.clip(base * bright, 0, 255))
            wave = 0.006 * H * np.sin(t * 4 - i * 0.6) if t >= T_PULSE else 0
            s = self.msg_font.render(ch, True, col)
            s.set_alpha(int(255 * alpha))
            layer.blit(s, (x0 + i * adv - s.get_width() / 2, cy - s.get_height() / 2 + wave + (1 - alpha) * 10))
        # soft glow + crisp text
        pygame.transform.smoothscale(layer, self.msg_glow_small.get_size(), self.msg_glow_small)
        self.msg_glow_small.fill((190, 190, 190), special_flags=pygame.BLEND_MULT)
        pygame.transform.scale(self.msg_glow_small, (W, self.msg_h), self.msg_glow_full)
        top = MSG_ROW - self.msg_h / 2
        screen.blit(self.msg_glow_full, (0, top), special_flags=pygame.BLEND_RGB_ADD)
        screen.blit(layer, (0, top), special_flags=pygame.BLEND_RGB_ADD)
        # underline draws itself while the greeting is typed
        pygame.draw.line(screen, (112, 91, 48), (int(x0 - adv * 0.3), int(MSG_ROW + 0.040 * H)),
                         (int(x0 - adv * 0.3 + adv * (n - 1) * p), int(MSG_ROW + 0.040 * H)), 2)

    def _hud(self, screen, t, rot):
        deg = np.degrees(rot) % 360
        y = HUD_Y
        mint, dim = (104, 240, 156), (118, 138, 142)
        label = max((p for p in PHASES if p[0] <= t), key=lambda p: p[0])[1]
        # Quiet centered title and unobtrusive frame-rate readout.
        spaced(screen, self.ui_small, "WINTER WONDER", W / 2, int(0.028 * H), (222, 208, 164), 3, center=True)
        if self.fps > 0:
            spaced(screen, self.ui_small, f"{self.fps:3.0f} FPS", HUD_X1, int(0.028 * H), dim, 2, right=True)
        # timeline
        bar_y = y - int(0.030 * H)
        wbar = HUD_X1 - HUD_X0
        pygame.draw.line(screen, (48, 63, 66), (HUD_X0, bar_y), (HUD_X1, bar_y), 2)
        progress_x = HUD_X0 + int(wbar * t / LOOP)
        pygame.draw.line(screen, mint, (HUD_X0, bar_y), (progress_x, bar_y), 2)
        for tm in (T_NEEDLE[0], T_GARLAND[0], T_BALLS[0], T_LIGHTS[0], T_GIFTS[0], T_STAR, T_MSG, T_PULSE):
            xx = HUD_X0 + wbar * tm / LOOP
            pygame.draw.circle(screen, mint if tm <= t else (70, 86, 90), (int(xx), bar_y + 1), 3)
        pygame.draw.circle(screen, (255, 255, 255), (int(HUD_X0 + wbar * t / LOOP), bar_y + 1), 5)
        # status line
        x = HUD_X0
        x += spaced(screen, self.ui, label, x, y - 2, mint, 3) + 26
        for name, val in (("ORBIT", f"{deg:03.0f}\u00b0"), ("LIGHTS", f"{self.lights_on}"), ("SPARKLES", f"{self.letters:,}")):
            x += spaced(screen, self.ui_small, name, x, y, dim, 2) + 8
            x += spaced(screen, self.ui, val, x, y - 2, (222, 236, 234), 1) + 26
        spaced(screen, self.ui_small, f"{t:04.1f}s / {LOOP:.0f}s", HUD_X1, y, dim, 2, right=True)


# ----------------------------------------------------------------------------
# Procedural audio: the whole 20 s loop is synthesised, so no sound files needed
# ----------------------------------------------------------------------------
SR = 44100


def build_audio(scene, message, voice=False):
    import wave
    rng = np.random.default_rng(7)
    N = int(LOOP * SR)
    L, R = np.zeros(N, np.float32), np.zeros(N, np.float32)

    def add(sig, t0, pan=0.0, gain=1.0):
        i = int(t0 * SR) % N
        n = len(sig)
        gl, gr = gain * np.sqrt((1 - pan) / 2), gain * np.sqrt((1 + pan) / 2)
        a = min(n, N - i)
        L[i:i + a] += sig[:a] * gl
        R[i:i + a] += sig[:a] * gr
        if n > a:                                   # tail wraps -> seamless loop
            b = min(n - a, N)
            L[:b] += sig[a:a + b] * gl
            R[:b] += sig[a:a + b] * gr

    def mtof(m):
        return 440.0 * 2 ** ((m - 69) / 12)

    def tt(d):
        return np.arange(int(d * SR)) / SR

    def bell(f, d=1.8, amp=0.3):
        x = tt(d)
        sig = np.zeros_like(x)
        for p, a, dec in ((1, 1, 2.6), (2.0, .5, 3.5), (2.76, .32, 4.5), (4.07, .2, 6.5), (5.4, .1, 9)):
            sig += a * np.sin(TAU * f * p * x) * np.exp(-x * dec)
        return (sig * np.minimum(x / 0.003, 1) * amp).astype(np.float32)

    def musicbox(f, d=0.7, amp=0.22):
        x = tt(d)
        sig = (np.sin(TAU * f * x) + .35 * np.sin(TAU * 2 * f * x) + .12 * np.sin(TAU * 3 * f * x)) * np.exp(-x * 6)
        return (sig * np.minimum(x / 0.002, 1) * amp).astype(np.float32)

    def smooth_noise(n, k):
        w = rng.normal(0, 1, n + k).astype(np.float32)
        return np.convolve(w, np.ones(k, np.float32) / k, "valid")[:n]

    def thump(amp=0.5):
        x = tt(0.28)
        f = 120 * np.exp(-x * 14) + 45
        return (np.sin(TAU * np.cumsum(f) / SR) * np.exp(-x * 12) * amp).astype(np.float32)

    def rustle(d=0.25, amp=0.12):
        x = tt(d)
        n = rng.normal(0, 1, len(x)).astype(np.float32)
        n = n - np.convolve(n, np.ones(8, np.float32) / 8, "same")      # crude high-pass
        return (n * np.sin(np.pi * x / d) ** 2 * amp).astype(np.float32)

    def jingle(amp=0.10, d=0.16):
        x = tt(d)
        n = rng.normal(0, 1, len(x)).astype(np.float32)
        n = n - np.convolve(n, np.ones(4, np.float32) / 4, "same")
        car = np.sin(TAU * 5200 * x) + .6 * np.sin(TAU * 7300 * x)
        return (n * car * np.exp(-x * 22) * amp).astype(np.float32)

    def tick(f=1900, amp=0.12):
        x = tt(0.04)
        return (np.sin(TAU * f * x) * np.exp(-x * 140) * amp).astype(np.float32)

    # ambient bed: pad + wind (frequencies snapped so the loop is seamless)
    x = np.arange(N) / SR
    pad = np.zeros(N, np.float32)
    for m, a in ((48, .05), (55, .04), (64, .03), (71, .025)):
        f = round(mtof(m) * LOOP) / LOOP
        pad += a * np.sin(TAU * f * x) * (0.75 + 0.25 * np.sin(TAU * (round(0.2 * LOOP) / LOOP) * x + m))
    pad *= np.minimum(x / 1.5, 1) * np.minimum((LOOP - x) / 1.5, 1) * 0 + 1
    wind = smooth_noise(N, 220) * (0.55 + 0.45 * np.sin(TAU * (3 / LOOP) * x)) * 0.5
    L += pad + wind * 0.5
    R += pad + np.roll(wind, 900) * 0.5

    penta = [72, 74, 76, 79, 81, 84, 86, 88]

    # 0.00-0.8 : first snow -> soft sparkles
    for i in range(8):
        add(bell(mtof(penta[(i * 3) % 8] + 12), .8, .05), 0.1 + i * 0.09, rng.uniform(-.8, .8))

    # 0.3-0.9 : trunk
    add(thump(.35), T_TRUNK[0], 0, 1)

    # 0.56-4.5 : needles grow -> rising shimmer
    d = T_NEEDLE[1] - T_NEEDLE[0]
    xs = tt(d)
    fr = 220 * 2 ** (xs / d * 2.0)
    shimmer = np.sin(TAU * np.cumsum(fr) / SR) * (0.5 + 0.5 * np.sin(TAU * 6 * xs)) * 0.05
    shimmer *= np.sin(np.pi * xs / d) ** 1.5
    add(shimmer.astype(np.float32), T_NEEDLE[0], 0, 1)
    for i in range(18):
        add(bell(mtof(penta[i % 8] + 12), .7, .05), T_NEEDLE[0] + d * i / 18, rng.uniform(-.7, .7))

    # 4.5-6.74 : garland -> airy glints
    d = T_GARLAND[1] - T_GARLAND[0]
    for i in range(14):
        add(bell(mtof(penta[(i * 2) % 8] + 12), .9, .06), T_GARLAND[0] + d * i / 14, np.sin(i))
        add(rustle(.2, .05), T_GARLAND[0] + d * i / 14, np.sin(i))

    # 6.74-8.99 : baubles -> one ping each
    d = T_BALLS[1] - T_BALLS[0]
    for i, bt in enumerate(scene.b_t):
        t0 = T_BALLS[0] + d * (0.8 * bt / 1.3)
        add(bell(mtof(penta[i % 6] + 0), 1.5, .20), t0, rng.uniform(-.8, .8))

    # 8.99-10.23 : lights switching on -> tiny sparkles
    d = T_LIGHTS[1] - T_LIGHTS[0]
    for i in range(46):
        add(bell(mtof(penta[rng.integers(3, 8)] + 12), .45, .07), T_LIGHTS[0] + d * i / 46 + rng.uniform(0, .02),
            rng.uniform(-.9, .9))

    # 10.23-12.08 : gifts drop in
    d = T_GIFTS[1] - T_GIFTS[0]
    for g in scene.gifts:
        t0 = T_GIFTS[0] + d * (0.9 * g["t"] / 1.4) + 0.08
        add(thump(.45), t0, np.clip(g["c"][0] * 1.5, -1, 1))
        add(rustle(.22, .10), t0, np.clip(g["c"][0] * 1.5, -1, 1))
        add(bell(mtof(60 + int(g["t"] * 12)), 1.0, .08), t0 + .05, 0)

    # 12.08-12.99 : star falls (whoosh) and lands (big chime)
    d = T_STAR - T_GIFTS[1]
    xs = tt(d)
    fr = 2200 * np.exp(-xs / d * 1.6) + 400
    sweep = np.sin(TAU * np.cumsum(fr) / SR) * np.sin(np.pi * xs / d) ** 2 * 0.10
    add(sweep.astype(np.float32), T_GIFTS[1], 0)
    add((smooth_noise(len(xs), 40) * np.sin(np.pi * xs / d) ** 2 * 0.5).astype(np.float32), T_GIFTS[1], 0)
    for m, dl in ((72, 0), (76, .03), (79, .06), (84, .09), (88, .12)):
        add(bell(mtof(m), 3.2, .22), T_STAR + dl, 0)

    # 13.99-... : message typing ticks
    letters = [c for c in message if c != " "]
    n = len(message)
    span = T_PULSE - T_MSG
    k = 0
    for i, c in enumerate(message):
        if c == " ":
            continue
        add(tick(1500 + 90 * (k % 7), .10), T_MSG + span * i / n, 0)
        k += 1

    # melody "We Wish You a Merry Christmas" on a music box, bass + sleigh bells
    mel = [(67, 1), (72, 1), (72, .5), (74, .5), (72, .5), (71, .5), (69, 1), (69, 1), (69, 1),
           (74, 1), (74, .5), (76, .5), (74, .5), (72, .5), (71, 1), (67, 1), (67, 1),
           (76, 1), (76, .5), (77, .5), (76, .5), (74, .5), (72, 1), (69, 1), (67, .5), (67, .5),
           (69, 1), (74, 1), (71, 1), (72, 3)]
    total = sum(b for _, b in mel)
    beat = (LOOP - 0.5 - T_MSG) / total
    t0, pos = T_MSG, 0.0
    for m, b in mel:
        t = T_MSG + pos * beat
        add(musicbox(mtof(m), max(.5, b * beat * 1.6), .26), t, .1)
        add(musicbox(mtof(m + 12), .4, .06), t, -.2)
        pos += b
    for bar in range(int(total // 3) + 1):
        tb = T_MSG + bar * 3 * beat
        if tb < LOOP - 1:
            add(musicbox(mtof(48 if bar % 2 == 0 else 55), 1.2, .22), tb, 0)
    for j in range(int(total * 2)):
        tj = T_MSG + j * beat * .5
        if tj < LOOP - .3:
            add(jingle(.07 if j % 2 else .11), tj, (-1) ** j * .4)

    # pulse hit at 15.74: sparkling arpeggio
    for i, m in enumerate((72, 76, 79, 84, 88, 91)):
        add(bell(mtof(m), 1.6, .12), T_PULSE + i * .07, (i - 2.5) / 3)

    # optional spoken "Merry Christmas" through the system TTS (needs pyttsx3)
    if voice:
        try:
            import pyttsx3, tempfile
            path = os.path.join(tempfile.gettempdir(), "xmas_voice.wav")
            eng = pyttsx3.init()
            eng.setProperty("rate", 150)
            eng.save_to_file(message.title(), path)
            eng.runAndWait()
            with wave.open(path) as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
                if wf.getnchannels() > 1:
                    raw = raw.reshape(-1, wf.getnchannels()).mean(1)
                v = np.interp(np.arange(0, len(raw), wf.getframerate() / SR), np.arange(len(raw)), raw)
            add((v * 0.9).astype(np.float32), T_PULSE - 0.2, 0)
        except Exception as e:                        # voice is a bonus, never fatal
            print("voice skipped:", e)

    mix = np.stack([L, R], 1)
    mix = np.tanh(mix * 1.1)
    mix *= 0.85 / max(np.abs(mix).max(), 1e-6)
    fade = np.linspace(0, 1, int(0.01 * SR))[:, None]       # 10 ms: no click at the loop seam
    mix[:len(fade)] *= fade
    mix[-len(fade):] *= fade[::-1]
    return (mix * 32767).astype(np.int16)


SOUND_URL = "https://m4tools.org/public/assets/sounds/christmas_tree_soundtrack.wav"


def _aes_cbc_decrypt(key, iv, data):
    """Tiny pure-Python AES-128-CBC decrypt (no padding) so no extra packages are needed."""
    sbox = [0] * 256
    p = q = 1
    while True:                                   # build the S-box
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q ^ (q << 1 | q >> 7) & 0xFF ^ (q << 2 | q >> 6) & 0xFF ^ (q << 3 | q >> 5) & 0xFF ^ (q << 4 | q >> 4) & 0xFF
        sbox[p] = (x ^ 0x63) & 0xFF
        if p == 1:
            break
    sbox[0] = 0x63
    inv = [0] * 256
    for i, v in enumerate(sbox):
        inv[v] = i

    def mul(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            a = ((a << 1) ^ 0x11B) if a & 0x80 else a << 1
            b >>= 1
        return r

    rk = [list(key[i:i + 4]) for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        t = list(rk[i - 1])
        if i % 4 == 0:
            t = [sbox[t[1]] ^ rcon, sbox[t[2]], sbox[t[3]], sbox[t[0]]]
            rcon = mul(rcon, 2)
        rk.append([rk[i - 4][j] ^ t[j] for j in range(4)])

    def add(st, rnd):
        for c in range(4):
            for r in range(4):
                st[c * 4 + r] ^= rk[rnd * 4 + c][r]

    def block(ct):
        st = list(ct)
        add(st, 10)
        for rnd in range(9, -1, -1):
            st = [st[(((c - r) % 4) * 4) + r] for c in range(4) for r in range(4)]   # inv shift rows
            st = [inv[v] for v in st]
            add(st, rnd)
            if rnd:
                for c in range(4):
                    col = st[c * 4:c * 4 + 4]
                    st[c * 4:c * 4 + 4] = [mul(col[0], 14) ^ mul(col[1], 11) ^ mul(col[2], 13) ^ mul(col[3], 9),
                                           mul(col[0], 9) ^ mul(col[1], 14) ^ mul(col[2], 11) ^ mul(col[3], 13),
                                           mul(col[0], 13) ^ mul(col[1], 9) ^ mul(col[2], 14) ^ mul(col[3], 11),
                                           mul(col[0], 11) ^ mul(col[1], 13) ^ mul(col[2], 9) ^ mul(col[3], 14)]
        return bytes(st)

    out, prev = b"", bytes(iv)
    for i in range(0, len(data), 16):
        ct = data[i:i + 16]
        out += bytes(x ^ y for x, y in zip(block(ct), prev))
        prev = ct
    return out


def _solve_cookie_challenge(html, url):
    """Free hosts (InfinityFree etc.) answer scripts with a tiny JS page that sets a __test cookie.
    A browser computes it with AES; here we do the same maths and return (cookie header, retry url)."""
    nums = re.findall(r'toNumbers\("([0-9a-fA-F]+)"\)', html)
    if len(nums) < 3:
        return None
    a, b, c = (bytes.fromhex(n) for n in nums[:3])
    name = (re.search(r'document\.cookie\s*=\s*"(\w+)=', html) or [None, "__test"])[1]
    value = _aes_cbc_decrypt(a, b, c).hex()
    m = re.search(r'location\.href\s*=\s*"([^"]+)"', html)
    retry = m.group(1) if m else url + ("&" if "?" in url else "?") + "i=1"
    return f"{name}={value}", retry


def fetch_sound(url):
    """Download the soundtrack (solving the host's cookie challenge if shown); falls back to a cached
    or neighbouring WAV."""
    import tempfile
    import urllib.error
    import urllib.request
    cache = os.path.join(tempfile.gettempdir(), "christmas_tree_soundtrack.wav")
    beside = os.path.join(os.path.dirname(os.path.abspath(__file__)), "christmas_tree_soundtrack.wav")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "audio/wav,audio/*;q=0.9,*/*;q=0.8",
    }

    def get(u, cookie=None):
        h = dict(headers)
        if cookie:
            h["Cookie"] = cookie
        with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=25) as r:
            return r.read(), r.geturl(), r.headers.get("Content-Type", "?")

    try:
        data, final, ctype = get(url)
        cookie = None
        for _ in range(2):                                  # at most two challenge rounds
            if data[:4] == b"RIFF":
                break
            sol = _solve_cookie_challenge(data.decode("latin-1", "replace"), final)
            if not sol:
                break
            cookie, retry = sol
            retry = urllib.request.urljoin(final, retry)
            print("host sent a browser check - solving it")
            data, final, ctype = get(retry, cookie)
        if data[:4] != b"RIFF":
            head = data[:90].decode("latin-1", "replace").replace("\n", " ")
            raise ValueError(f"server sent {ctype!r} ({len(data):,} bytes) from {final} -> starts with: {head!r}")
        with open(cache, "wb") as f:
            f.write(data)
        print(f"soundtrack downloaded ({len(data):,} bytes)")
        return cache
    except urllib.error.HTTPError as e:
        print(f"could not download soundtrack: HTTP {e.code} {e.reason} for {url}")
    except Exception as e:
        print("could not download soundtrack:", e)
    for p in (cache, beside):
        if os.path.exists(p):
            print("using local copy:", p)
            return p
    return None


def save_wav(path, data):
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(data.tobytes())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Merry Christmas 2026 - animated winter tree")
    ap.add_argument("--quality", choices=list(QUALITY), default="medium",
                    help="glyph size / window size: low 720x740, medium 840x888, high 960x1036")
    ap.add_argument("--density", type=float, default=DENSITY, help="point density multiplier (default 0.82)")
    ap.add_argument("--message", default=MESSAGE, help="greeting shown at the top")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-bloom", action="store_true", help="disable the glow (faster)")
    ap.add_argument("--headless", action="store_true", help="no window (for --shot / --record)")
    ap.add_argument("--shot", type=float, metavar="T", help="save one frame at time T seconds and exit")
    ap.add_argument("--record", metavar="DIR", help="write PNG frames of one full loop into DIR")
    ap.add_argument("--out", default="shot.png")
    ap.add_argument("--mute", action="store_true", help="no sound")
    ap.add_argument("--volume", type=float, default=0.8)
    ap.add_argument("--sound-url", default=SOUND_URL, help="WAV soundtrack to download and play")
    ap.add_argument("--synth", action="store_true", help="ignore the URL and use the built-in synthesised track")
    ap.add_argument("--voice", action="store_true", help="speak the greeting (pip install pyttsx3)")
    ap.add_argument("--wav", metavar="PATH", help="export the 20 s soundtrack as a WAV file and exit")
    args = ap.parse_args()

    if args.headless or args.shot is not None or args.record or args.wav:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")      # only for offline rendering

    message = re.sub(r"[^A-Z0-9 !.,'&-]", "", args.message.upper()).strip()[:26] or MESSAGE

    configure(args.quality)
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Merry Christmas 2026")
    scene = Scene(args.seed, max(0.1, args.density))

    if args.wav:
        save_wav(args.wav, build_audio(scene, message, args.voice))
        return
    rend = Renderer(scene, message, bloom=not args.no_bloom)

    if args.shot is not None:
        rend.frame(args.shot % LOOP, screen)
        pygame.image.save(screen, args.out)
        return
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        for i in range(int(LOOP * args.fps)):
            rend.frame(i / args.fps, screen)
            pygame.image.save(screen, os.path.join(args.record, f"f_{i:04d}.png"))
        return

    channel, sound, muted = None, None, args.mute
    if not args.mute:
        try:
            pygame.mixer.init(SR, -16, 2, 1024)
            path = None if args.synth else fetch_sound(args.sound_url)
            if path:
                sound = pygame.mixer.Sound(path)
            else:
                print("using the built-in synthesised soundtrack")
                sound = pygame.sndarray.make_sound(np.ascontiguousarray(build_audio(scene, message, args.voice)))
            sound.set_volume(args.volume)
        except Exception as e:
            print("audio disabled:", e)
            sound = None
    clock = pygame.time.Clock()
    start = time.perf_counter()
    if sound:
        channel = sound.play(-1)
        print("playing soundtrack (M = mute, R = restart)")
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.MOUSEMOTION and e.buttons[0]:
                rend.drag_yaw += e.rel[0] * 0.01
                rend.drag_tilt = float(np.clip(rend.drag_tilt + e.rel[1] * 0.1, -8, 18))
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                start = time.perf_counter()
                if sound:
                    sound.stop()
                    channel = sound.play(-1)
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_m and sound:
                muted = not muted
                sound.set_volume(0 if muted else args.volume)
        rend.frame((time.perf_counter() - start) % LOOP, screen)
        pygame.display.flip()
        clock.tick(args.fps)
        rend.fps = clock.get_fps()
    pygame.quit()


if __name__ == "__main__":
    main()
