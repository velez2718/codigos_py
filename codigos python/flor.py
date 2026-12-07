"""
Flor de partículas: nace como un capullo cerrado y se abre.

Requisitos:
    pip install pygame numpy

Ejecutar:
    python flor.py

Controles:
    - Mueve el mouse sobre la flor: las partículas se apartan y regresan.
    - Clic: la flor se deshace y vuelve a armarse (capullo -> flor abierta).
    - F11: pantalla completa.
    - ESC: salir.
"""

import colorsys
import math

import numpy as np

# ----------------------------------------------------------------------------
# Ajustes (puedes cambiarlos)
# ----------------------------------------------------------------------------
WIDTH, HEIGHT = 900, 780       # tamaño inicial de la ventana
BLOOM_START = 4.3              # segundos: cuándo empieza a abrirse
BLOOM_TIME = 4.2               # segundos: cuánto tarda en abrirse (más = más lento)
CAPTION_AT = 9.0               # segundos: cuándo aparece el texto final
CAPTION = "Hay cosas que también se pueden programar con el corazón."

N_PETALS = 4600                # partículas de los pétalos (más = más densa)
N_DUST = 150                   # polvo de luz flotante
BUD_H = 0.36                   # altura del capullo cerrado

TAU = math.tau
rng = np.random.default_rng()


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def hsl_to_rgb(h, s, l):
    """Convierte arreglos H (0-360), S (0-100), L (0-100) a RGB uint8."""
    h = np.broadcast_to(np.asarray(h, dtype=float), np.shape(l)).ravel()
    s = np.broadcast_to(np.asarray(s, dtype=float), np.shape(l)).ravel()
    l = np.asarray(l, dtype=float).ravel()
    out = np.empty((len(l), 3), dtype=np.uint8)
    for i in range(len(l)):
        r, g, b = colorsys.hls_to_rgb((h[i] % 360.0) / 360.0,
                                      min(max(l[i], 0.0), 100.0) / 100.0,
                                      min(max(s[i], 0.0), 100.0) / 100.0)
        out[i] = (int(r * 255), int(g * 255), int(b * 255))
    return out


def stem_x(s):
    """Curva del tallo (x en función de la altura s: 0 a 1)."""
    return 0.055 * np.sin(2.6 * s)


def wind(s, t):
    """Desplazamiento lateral por el viento; crece hacia la punta del tallo."""
    return (0.030 * np.sin(t * 1.0 + s * 1.4) +
            0.012 * np.sin(t * 2.1 + s * 2.7 + 1.3)) * np.power(s, 1.5)


# ----------------------------------------------------------------------------
# La flor
# ----------------------------------------------------------------------------
class Flower:
    # Capas de pétalos: cantidad, largo, elevación de la punta y altura de la base
    LAY_N = np.array([5, 5, 6, 7, 8])
    LAY_LEN = np.array([0.10, 0.17, 0.24, 0.30, 0.36])
    LAY_LIFT = np.array([0.15, 0.10, 0.04, -0.03, -0.10])
    LAY_Y0 = np.array([0.17, 0.13, 0.09, 0.05, 0.02])

    # Color por capa: centro casi blanco, pétalos exteriores rojo rosado
    LAY_H = np.array([340, 340, 342, 345, 348], dtype=float)
    LAY_S = np.array([55, 72, 84, 92, 96], dtype=float)
    LAY_L = np.array([84, 72, 62, 54, 48], dtype=float)

    # Cuánto se ven las capas internas mientras el capullo está cerrado
    VIS_CLOSED = np.array([0.25, 0.35, 0.55, 0.80, 1.0])

    LEAVES = [  # (altura en el tallo, lado, largo)
        (0.20, -1, 0.32),
        (0.40, 1, 0.30),
        (0.60, -1, 0.20),
    ]

    def __init__(self, w, h):
        self._build()
        self._build_dust()
        self.resize(w, h)
        self.last_tm = None

    # ------------------------------------------------------------------ build
    def _common(self, n):
        return dict(
            ph=rng.uniform(0, TAU, n),
            sp=1.5 + rng.random(n) * 3.5,
            dur=1.5 + rng.random(n) * 0.9,
            arc=(rng.random(n) - 0.5) * 0.7,
        )

    def _group(self, kind, a, b, c, rgb, size, delay,
               lay=None, ca=None, cb=None, cc=None,
               ls=None, side=None, ln=None, fph=None):
        n = len(a)
        zeros = np.zeros(n)
        g = dict(
            kind=np.full(n, kind, dtype=np.int8),
            a=a, b=b, c=c,
            ca=zeros if ca is None else ca,
            cb=zeros if cb is None else cb,
            cc=zeros if cc is None else cc,
            lay=np.full(n, -1, dtype=np.int8) if lay is None else lay.astype(np.int8),
            rgb=rgb, size=size, delay=delay,
            ls=zeros if ls is None else ls,
            side=zeros if side is None else side,
            ln=zeros if ln is None else ln,
            fph=zeros if fph is None else fph,
        )
        g.update(self._common(n))
        return g

    def _build(self):
        groups = []

        # --- Tallo ----------------------------------------------------------
        n = 760
        s = rng.random(n) * 0.97
        ang = rng.random(n) * TAU
        rad = np.abs(rng.random(n) + rng.random(n) + rng.random(n) - 1.5) \
            * 0.016 * (1.25 - 0.5 * s)
        bright = rng.random(n) < 0.1
        light = np.where(bright, 66, 30 + rng.random(n) * 24)
        rgb = hsl_to_rgb(128 + rng.random(n) * 24, 72, light)
        groups.append(self._group(
            1, s, np.cos(ang) * rad, np.sin(ang) * rad, rgb,
            1.0 + rng.random(n) * 1.5, rng.random(n) * 0.5 + s * 0.9))

        # --- Hojas ----------------------------------------------------------
        for idx, (ls, side, ln) in enumerate(self.LEAVES):
            n = 480
            t = 0.03 + 0.97 * rng.random(n) ** 0.9
            kind = rng.random(n)
            vein = kind < 0.2
            edge = (~vein) & (kind < 0.45)
            sign = np.where(rng.random(n) < 0.5, -1, 1)
            u = np.where(vein, (rng.random(n) - 0.5) * 0.08,
                         np.where(edge, sign * (0.9 + 0.1 * rng.random(n)),
                                  rng.random(n) * 2 - 1))
            w = ln * 0.30 * np.sin(np.pi * t) ** 0.8
            light = np.where(vein, 62, 28 + rng.random(n) * 26 + t * 8)
            rgb = hsl_to_rgb(128 + rng.random(n) * 24, 70 + rng.random(n) * 10, light)
            groups.append(self._group(
                2, t, u * w, np.full(n, float(idx)), rgb,
                1.0 + rng.random(n) * 1.5, 0.7 + t * 0.6 + rng.random(n) * 0.5,
                ls=np.full(n, ls), side=np.full(n, float(side)),
                ln=np.full(n, ln), fph=np.full(n, idx * 1.7)))

        # --- Pétalos (cada uno con posición ABIERTA y CERRADA) --------------
        n = N_PETALS
        wts = self.LAY_N * self.LAY_LEN ** 2
        l = rng.choice(5, size=n, p=wts / wts.sum())
        pn = self.LAY_N[l]
        ln = self.LAY_LEN[l]
        j = np.floor(rng.random(n) * pn)
        ang = l * 0.7 + j * TAU / pn + (rng.random(n) - 0.5) * 0.05
        t = 0.04 + 0.96 * rng.random(n) ** 0.85
        wmax = ln * 0.52
        edge = rng.random(n) < 0.32
        sign = np.where(rng.random(n) < 0.5, -1, 1)
        u = np.where(edge, sign * (0.9 + 0.1 * rng.random(n)), rng.random(n) * 2 - 1)
        prof = np.sqrt(np.maximum(0, 1 - (2 * t - 1) ** 2)) * (0.5 + 0.5 * t) + 0.06
        lat = u * wmax * prof
        r = 0.015 + t * ln

        # abierta
        hx = np.cos(ang) * r - np.sin(ang) * lat + (rng.random(n) - 0.5) * 0.006
        hz = np.sin(ang) * r + np.cos(ang) * lat + (rng.random(n) - 0.5) * 0.006
        hy = self.LAY_Y0[l] + self.LAY_LIFT[l] * t ** 1.3 + 0.18 * u * u * prof * wmax * t

        # cerrada (capullo)
        top = BUD_H * (0.78 + 0.055 * l)
        hc = 0.02 + t * top
        f = np.clip(hc / BUD_H, 0, 1)
        env = np.maximum(np.sin(np.pi * f ** 0.8), 0) ** 0.6
        rad = (0.045 + 0.015 * l) * env + 0.004
        th = ang + u * prof * (TAU / pn) * 0.62 + t * 0.55
        cx = np.cos(th) * rad + (rng.random(n) - 0.5) * 0.004
        cz = np.sin(th) * rad + (rng.random(n) - 0.5) * 0.004

        light = self.LAY_L[l] + t * 8 + edge * 8 + (rng.random(n) - 0.5) * 10
        hue = self.LAY_H[l] + (rng.random(n) - 0.5) * 10
        sat = self.LAY_S[l] + (rng.random(n) - 0.5) * 8
        groups.append(self._group(
            0, hx, hy, hz, hsl_to_rgb(hue, sat, light),
            1.1 + rng.random(n) * 1.6, 0.8 + rng.random(n) * 1.4,
            lay=l, ca=cx, cb=hc, cc=cz))

        # --- Centro (estambres): escondido dentro del capullo ----------------
        n = 220
        a = rng.random(n) * TAU
        r = rng.random(n) * 0.05
        x, z, y = np.cos(a) * r, np.sin(a) * r, 0.12 + rng.random(n) * 0.10
        golden = rng.random(n) < 0.5
        rgb = hsl_to_rgb(np.where(golden, 45, 330), np.where(rng.random(n) < 0.5, 100, 30),
                         78 + rng.random(n) * 16)
        groups.append(self._group(
            0, x, y, z, rgb, 1.0 + rng.random(n) * 1.4, 1.2 + rng.random(n) * 1.2,
            lay=np.zeros(n), ca=x * 0.3, cb=0.10 + rng.random(n) * 0.12, cc=z * 0.3))

        # --- Cáliz verde bajo la flor (igual abierta o cerrada) ---------------
        n = 160
        a = rng.random(n) * TAU
        r = 0.025 + rng.random(n) * 0.05
        x, z, y = np.cos(a) * r, np.sin(a) * r, -0.05 + rng.random(n) * 0.06
        rgb = hsl_to_rgb(125 + rng.random(n) * 25, 70, 32 + rng.random(n) * 22)
        groups.append(self._group(
            0, x, y, z, rgb, 1.0 + rng.random(n) * 1.4, 0.5 + rng.random(n) * 0.8,
            lay=np.full(n, -1), ca=x * 0.8, cb=y, cc=z * 0.8))

        # Unir todo (el orden importa: tallo y hojas primero, cabeza al final)
        for key in groups[0]:
            setattr(self, key, np.concatenate([g[key] for g in groups]))
        self.N = len(self.a)

        self.ih = np.nonzero(self.kind == 0)[0]
        self.is_ = np.nonzero(self.kind == 1)[0]
        self.il = np.nonzero(self.kind == 2)[0]

        # Estado del movimiento (desplazamiento y velocidad por el mouse)
        self.ox = np.zeros(self.N); self.oy = np.zeros(self.N)
        self.vx = np.zeros(self.N); self.vy = np.zeros(self.N)
        self.sx = np.zeros(self.N); self.sy = np.zeros(self.N)

    def _build_dust(self):
        n = N_DUST
        self.d_x = rng.random(n)
        self.d_y = rng.random(n)
        self.d_v = 0.02 + rng.random(n) * 0.05
        self.d_ph = rng.random(n) * TAU
        self.d_sp = 1 + rng.random(n) * 3
        pink = rng.random(n) < 0.6
        hue = np.where(pink, 335 + rng.random(n) * 20, np.where(rng.random(n) < 0.5, 135, 0))
        light = np.where(rng.random(n) < 0.25, 90, 62)
        self.d_rgb = hsl_to_rgb(hue, 90, light).astype(float)

    # ----------------------------------------------------------------- tamaño
    def resize(self, w, h):
        self.W, self.H = int(w), int(h)
        self.S = min(self.H * 0.56, self.W * 1.10)   # 1 unidad del mundo = S píxeles
        self.OX = self.W / 2                          # base del tallo
        self.OY = self.H * 0.87
        self.scatter()

    def scatter(self):
        """Posiciones iniciales dispersas desde donde llegan las partículas."""
        a = rng.random(self.N) * TAU
        d = (0.5 + rng.random(self.N) * 0.9) * self.S
        self.sx = self.OX + np.cos(a) * d
        self.sy = self.OY - 0.55 * self.S + np.sin(a) * d * 0.8
        self.ox[:] = 0; self.oy[:] = 0; self.vx[:] = 0; self.vy[:] = 0

    # ------------------------------------------------------------- animación
    def step(self, tm, it, mouse=None):
        """
        tm: tiempo global (s). it: segundos desde que empezó (o se reinició) la animación.
        mouse: (x, y) en píxeles o None.
        Calcula posición, tamaño y color de cada partícula.
        """
        dt = 0.016 if self.last_tm is None else min(max(tm - self.last_tm, 0.0), 0.05)
        self.last_tm = tm
        N = self.N

        # Apertura: 0 = capullo cerrado, 1 = flor abierta
        bloom = float(smooth((it - BLOOM_START) / BLOOM_TIME))
        kL = np.array([smooth((bloom - (4 - l) * 0.11) / 0.55) for l in range(5)])
        self.bloom = bloom

        # Cabeza: posición y orientación
        HX = float(stem_x(1.0) + wind(1.0, tm))
        HY = 1.0
        yaw = tm * 0.35 + 0.35 * math.sin(tm * 0.6)
        tilt = 0.08 + 0.72 * bloom + 0.06 * bloom * math.sin(tm * 0.7)
        lean = float(wind(1.0, tm)) * 1.3
        breath = 1 + (0.012 + 0.018 * bloom) * math.sin(tm * 2.0)
        cyw, syw = math.cos(yaw), math.sin(yaw)
        ct, st = math.cos(tilt), math.sin(tilt)
        cl, sl = math.cos(lean), math.sin(lean)

        wx = np.empty(N); wy = np.empty(N)
        depth = np.zeros(N); vis = np.ones(N)

        # --- Cabeza (mezcla entre capullo y flor abierta) ---------------------
        ih = self.ih
        lay = self.lay[ih]
        k = np.where(lay < 0, 1.0, kL[np.clip(lay, 0, 4)])
        lx = self.ca[ih] + (self.a[ih] - self.ca[ih]) * k
        ly = self.cb[ih] + (self.b[ih] - self.cb[ih]) * k
        lz = self.cc[ih] + (self.c[ih] - self.cc[ih]) * k
        rip = 1 + 0.02 * np.sin(tm * 1.6 + (lx + lz) * 7)
        lx = lx * rip
        lz = lz * rip
        ly = ly + np.sin(tm * 1.9 + self.ph[ih]) * 0.006
        x1 = lx * cyw + lz * syw
        z1 = -lx * syw + lz * cyw
        y2 = ly * ct - z1 * st
        z2 = ly * st + z1 * ct
        x3 = x1 * cl - y2 * sl
        y3 = x1 * sl + y2 * cl
        wx[ih] = HX + x3 * breath
        wy[ih] = HY + y3 * breath
        depth[ih] = z2
        vc = self.VIS_CLOSED[np.clip(lay, 0, 4)]
        vis[ih] = np.where(lay < 0, 1.0, vc + (1 - vc) * k)

        # --- Tallo --------------------------------------------------------------
        i1 = self.is_
        s = self.a[i1]
        wx[i1] = stem_x(s) + self.b[i1] + wind(s, tm)
        wy[i1] = s + self.c[i1]
        # al abrirse, el tallo se desvanece detrás de los pétalos
        vis[i1] = 1 - 0.9 * bloom * np.clip((s - 0.8) / 0.15, 0, 1)

        # --- Hojas --------------------------------------------------------------
        i2 = self.il
        t = self.a[i2]
        ls = self.ls[i2]
        bx = stem_x(ls) + wind(ls, tm)
        flap = np.sin(tm * 1.7 + self.fph[i2]) * 0.02 * t * t
        wx[i2] = bx + self.side[i2] * self.ln[i2] * t * 0.95
        wy[i2] = ls + self.ln[i2] * (0.42 * t - 0.48 * t * t) + self.b[i2] * 0.8 + flap

        # A pantalla
        tx = self.OX + wx * self.S
        ty = self.OY - wy * self.S

        # Llegada: las partículas viajan en arco hasta su lugar
        p = np.clip((it - self.delay) / self.dur, 0, 1)
        e = 1 - (1 - p) ** 3
        dx = tx - self.sx
        dy = ty - self.sy
        bend = np.sin(np.pi * e) * self.arc
        ax = self.sx + dx * e - dy * bend
        ay = self.sy + dy * e + dx * bend
        grow = 0.5 + 0.5 * p

        # Mouse: las partículas se apartan y luego regresan
        if mouse is not None:
            R = 90.0
            mdx = ax - mouse[0]
            mdy = ay - mouse[1]
            d2 = mdx * mdx + mdy * mdy
            m = (d2 < R * R) & (d2 > 1)
            if m.any():
                d = np.sqrt(d2[m])
                f = (1 - d / R) * 2.2
                self.vx[m] += mdx[m] / d * f
                self.vy[m] += mdy[m] / d * f
        self.vx -= self.ox * 0.05
        self.vy -= self.oy * 0.05
        self.vx *= 0.88
        self.vy *= 0.88
        self.ox += self.vx
        self.oy += self.vy
        ax = ax + self.ox
        ay = ay + self.oy

        # Tamaño con parpadeo y profundidad
        tw = 0.75 + 0.35 * np.sin(tm * self.sp + self.ph)
        dep = np.clip(0.9 + depth * 0.8, 0.6, 1.3)
        sz = self.size * tw * dep * grow * vis

        self.px = ax.astype(np.int32)
        self.py = ay.astype(np.int32)
        self.sz = sz
        br = np.clip(0.35 + 0.65 * vis, 0.3, 1.0) * 0.92
        self.col = (self.rgb * br[:, None]).astype(np.uint8)

        # Posición del resplandor
        self.glow_pos = (self.OX + HX * self.S, self.OY - HY * self.S)
        self.glow_alpha = (0.05 + 0.09 * bloom + 0.03 * math.sin(tm * 1.4)) \
            * float(np.clip(it / 3, 0, 1))

        # --- Polvo de luz -------------------------------------------------------
        self.d_y -= self.d_v * dt
        gone = self.d_y < -0.05
        self.d_y[gone] = 1.05
        self.d_x[gone] = rng.random(gone.sum())
        a = (0.25 + 0.55 * np.maximum(0, np.sin(tm * self.d_sp + self.d_ph))) \
            * float(np.clip(it / 2, 0, 1))
        self.dust_px = ((self.d_x + np.sin(tm * 0.4 + self.d_ph) * 0.02) * self.W).astype(np.int32)
        self.dust_py = (self.d_y * self.H).astype(np.int32)
        self.dust_col = (self.d_rgb * a[:, None]).astype(np.int16)

    # --------------------------------------------------------------- dibujo
    def draw(self, px):
        """
        Dibuja las partículas en 'px', un arreglo (ancho, alto, 3) uint8
        (por ejemplo pygame.surfarray.pixels3d(pantalla)).
        """
        W, H = px.shape[0], px.shape[1]

        # Partículas (se pintan en orden: tallo, hojas y cabeza al final)
        x, y, c, sz = self.px, self.py, self.col, self.sz
        ok = (x >= 1) & (x < W - 2) & (y >= 1) & (y < H - 2)
        x, y, c, sz = x[ok], y[ok], c[ok], sz[ok]
        px[x, y] = c
        big = sz >= 1.7
        xb, yb, cb = x[big], y[big], c[big]
        px[xb + 1, yb] = cb
        px[xb, yb + 1] = cb
        px[xb + 1, yb + 1] = cb
        huge = sz >= 2.8
        xh, yh, ch = x[huge], y[huge], c[huge]
        px[xh - 1, yh] = ch
        px[xh, yh - 1] = ch

        # Polvo de luz (suma de luz)
        dx, dy, dc = self.dust_px, self.dust_py, self.dust_col
        ok = (dx >= 0) & (dx < W - 2) & (dy >= 0) & (dy < H - 2)
        dx, dy, dc = dx[ok], dy[ok], dc[ok]
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cur = px[dx + ox, dy + oy].astype(np.int16)
            px[dx + ox, dy + oy] = np.minimum(255, cur + dc).astype(np.uint8)


# ----------------------------------------------------------------------------
# Ventana (pygame)
# ----------------------------------------------------------------------------
def main():
    import pygame

    pygame.init()
    pygame.display.set_caption("Flor de partículas")
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
    clock = pygame.time.Clock()

    flower = Flower(WIDTH, HEIGHT)

    def make_assets(w, h):
        fade = pygame.Surface((w, h))
        fade.fill((5, 2, 8))
        fade.set_alpha(66)                       # estela suave

        # Resplandor rosado (se mezcla sumando luz)
        g = int(flower.S * 1.1)
        yy, xx = np.mgrid[0:g, 0:g]
        dist = np.sqrt((xx - g / 2) ** 2 + (yy - g / 2) ** 2) / (g / 2)
        inten = np.clip(1 - dist, 0, 1) ** 2
        arr = np.zeros((g, g, 3), dtype=np.uint8)
        arr[..., 0] = inten * 255
        arr[..., 1] = inten * 60
        arr[..., 2] = inten * 130
        glow = pygame.surfarray.make_surface(arr.swapaxes(0, 1))

        size = max(14, int(min(w * 0.032, h * 0.03)))
        font = pygame.font.SysFont("georgia,timesnewroman,times,serif", size, italic=True)
        text = font.render(CAPTION, True, (242, 214, 228))
        if text.get_width() > w * 0.92:
            k = w * 0.92 / text.get_width()
            text = pygame.transform.smoothscale(
                text, (int(text.get_width() * k), int(text.get_height() * k)))
        return fade, glow, text

    fade, glow, text = make_assets(WIDTH, HEIGHT)
    screen.fill((5, 2, 8))

    start = pygame.time.get_ticks() / 1000.0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
            elif ev.type == pygame.VIDEORESIZE:
                screen = pygame.display.get_surface()
                flower.resize(screen.get_width(), screen.get_height())
                fade, glow, text = make_assets(screen.get_width(), screen.get_height())
                screen.fill((5, 2, 8))
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                flower.scatter()                          # vuelve a armarse
                start = pygame.time.get_ticks() / 1000.0

        tm = pygame.time.get_ticks() / 1000.0
        it = tm - start
        mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None

        flower.step(tm, it, mouse)

        # Estela y resplandor
        screen.blit(fade, (0, 0))
        gx, gy = flower.glow_pos
        level = int(255 * max(0.0, flower.glow_alpha))
        if level > 0:
            g = glow.copy()
            g.fill((level, level, level), special_flags=pygame.BLEND_RGB_MULT)
            screen.blit(g, (gx - g.get_width() / 2, gy - g.get_height() / 2),
                        special_flags=pygame.BLEND_RGB_ADD)

        # Partículas
        px = pygame.surfarray.pixels3d(screen)
        flower.draw(px)
        del px                                            # libera el bloqueo de la pantalla

        # Texto final
        if it > CAPTION_AT:
            alpha = int(255 * 0.92 * min(1.0, (it - CAPTION_AT) / 2.5))
            text.set_alpha(alpha)
            screen.blit(text, ((screen.get_width() - text.get_width()) // 2,
                               int(screen.get_height() * 0.95) - text.get_height()))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
