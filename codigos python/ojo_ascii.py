"""
Ojo ASCII: un ojo hecho de caracteres que se cierra, escanea y se rompe en
cristales; luego un túnel de torres de partículas con lluvia de símbolos, y al
final el ojo vuelve a cerrarse. Dura 22 segundos y se repite.

Requisitos:
    pip install pygame numpy

Ejecutar:
    python ojo_ascii.py

Controles:
    - Clic o barra espaciadora: reinicia la animación.
    - ESC: salir.
"""

import math

import numpy as np

# ----------------------------------------------------------------------------
# Ajustes (puedes cambiarlos)
# ----------------------------------------------------------------------------
LW, LH = 420, 740            # tamaño lógico (formato vertical 9:16 aprox.)
CELL = 5                     # tamaño de cada carácter del ojo, en píxeles
COLS = LW // CELL            # 84 columnas de caracteres
ROWS = LH // CELL            # 148 filas de caracteres
FPS = 60

DURATION = 22.0              # segundos que dura la animación (luego se repite)
T_CRACK = 8.6                # el ojo se rompe
T_TUNNEL = 10.9              # empieza el túnel
T_TUNNEL_END = 18.6          # termina el túnel
T_EYE_BACK = 19.0            # vuelve el ojo

U = LW / 450.0               # unidad de diseño
TAU = math.tau
rng = np.random.default_rng()
srng = np.random.default_rng(7)


# ----------------------------------------------------------------------------
# Utilidades matemáticas
# ----------------------------------------------------------------------------
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def grad(t, stops):
    """Gradiente multi-parada: t (array) -> color (..., 3). stops=[(pos,(r,g,b)),...]"""
    pos = [s[0] for s in stops]
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    return np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=-1)


# ----------------------------------------------------------------------------
# Fuentes: máscaras de letras (el único lugar que usa pygame para el dibujo)
# ----------------------------------------------------------------------------
_font_cache = {}
_mask_cache = {}


def _pygame_mask(ch, size, bold=False):
    """Devuelve la letra como arreglo alfa [x, y] entre 0 y 1."""
    import pygame
    key = (size, bold)
    font = _font_cache.get(key)
    if font is None:
        font = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace",
                                   size, bold=bold)
        _font_cache[key] = font
    surf = font.render(ch, True, (255, 255, 255))
    return pygame.surfarray.array_alpha(surf).astype(np.float32) / 255.0


make_mask_backend = _pygame_mask   # (las pruebas pueden cambiar esto)


def get_mask(ch, size, bold=False):
    key = (ch, int(size), bold)
    m = _mask_cache.get(key)
    if m is None:
        m = make_mask_backend(ch, max(5, int(size)), bold)
        _mask_cache[key] = m
    return m


# ----------------------------------------------------------------------------
# Herramientas de dibujo sobre un arreglo px de forma (LW, LH, 3) uint8
# ----------------------------------------------------------------------------
def paint(px, x0, y0, cov, color, alpha=1.0, add=False):
    """Pinta 'color' donde la cobertura 'cov' [x,y] vale algo (con recorte)."""
    x0 = int(x0); y0 = int(y0)
    x1 = x0 + cov.shape[0]; y1 = y0 + cov.shape[1]
    ax0, ay0 = max(x0, 0), max(y0, 0)
    ax1, ay1 = min(x1, LW), min(y1, LH)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    c = cov[ax0 - x0:ax1 - x0, ay0 - y0:ay1 - y0] * alpha
    reg = px[ax0:ax1, ay0:ay1].astype(np.float32)
    col = np.asarray(color, dtype=np.float32)
    if add:
        out = reg + col * c[..., None]
    else:
        out = reg * (1 - c[..., None]) + col * c[..., None]
    px[ax0:ax1, ay0:ay1] = np.clip(out, 0, 255).astype(np.uint8)


def seg_dist(X, Y, p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return np.hypot(X - p[0], Y - p[1])
    t = np.clip(((X - p[0]) * dx + (Y - p[1]) * dy) / l2, 0, 1)
    return np.hypot(X - (p[0] + t * dx), Y - (p[1] + t * dy))


def line(px, p, q, color, width=1.0, alpha=1.0):
    pad = width + 2
    x0 = int(max(0, math.floor(min(p[0], q[0]) - pad)))
    x1 = int(min(LW, math.ceil(max(p[0], q[0]) + pad)))
    y0 = int(max(0, math.floor(min(p[1], q[1]) - pad)))
    y1 = int(min(LH, math.ceil(max(p[1], q[1]) + pad)))
    if x1 <= x0 or y1 <= y0:
        return
    X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5, indexing="ij")
    cov = np.clip(width / 2 + 0.5 - seg_dist(X, Y, p, q), 0, 1)
    paint(px, x0, y0, cov, color, alpha)


def poly_mask(pts):
    """Máscara de un polígono (regla par-impar). Devuelve (x0, y0, máscara) o None."""
    pts = np.asarray(pts, dtype=np.float32)
    x0 = int(max(0, math.floor(pts[:, 0].min())))
    x1 = int(min(LW, math.ceil(pts[:, 0].max()) + 1))
    y0 = int(max(0, math.floor(pts[:, 1].min())))
    y1 = int(min(LH, math.ceil(pts[:, 1].max()) + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5, indexing="ij")
    inside = np.zeros(gx.shape, dtype=bool)
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        cond = ((p[1] > gy) != (q[1] > gy)) & \
               (gx < (q[0] - p[0]) * (gy - p[1]) / (q[1] - p[1] + 1e-12) + p[0])
        inside ^= cond
    return x0, y0, inside


def fill_poly(px, pts, color, alpha=1.0):
    r = poly_mask(pts)
    if r is not None:
        paint(px, r[0], r[1], r[2].astype(np.float32), color, alpha)


def rect_fill(px, x, y, w, h, color, alpha=1.0):
    paint(px, x, y, np.ones((max(1, int(w)), max(1, int(h))), np.float32), color, alpha)


def rect_outline(px, x, y, w, h, color, alpha=1.0, t=1):
    rect_fill(px, x, y, w, t, color, alpha)
    rect_fill(px, x, y + h - t, w, t, color, alpha)
    rect_fill(px, x, y, t, h, color, alpha)
    rect_fill(px, x + w - t, y, t, h, color, alpha)


def text(px, s, x, y, size, color, alpha=1.0, align="left"):
    """Escribe texto con fuente monoespaciada. Devuelve el ancho."""
    masks = [get_mask(ch, size) for ch in s]
    adv = masks[0].shape[0] if masks else 0
    width = adv * len(s)
    if align == "center":
        x -= width / 2
    elif align == "right":
        x -= width
    for i, m in enumerate(masks):
        if s[i] != " ":
            paint(px, x + i * adv, y, m, color, alpha)
    return width


def hud_box(px, s, x, y, alpha=1.0, align="left"):
    size = max(7, round(8.5 * U))
    tw = len(s) * get_mask("M", size).shape[0]
    pad = round(4 * U)
    bx = x - tw - 2 * pad if align == "right" else x
    bh = round(14 * U)
    rect_fill(px, bx, y, tw + 2 * pad, bh, (0, 0, 0), 0.55 * alpha)
    rect_outline(px, bx, y, tw + 2 * pad, bh, (235, 225, 255), 0.85 * alpha)
    text(px, s, bx + pad, y + 2, size, (240, 232, 255), 0.95 * alpha)


def hud_text(px, s, x, y, alpha=0.8):
    text(px, s, x, y, max(6, round(7.5 * U)), (225, 215, 250), alpha)


# ----------------------------------------------------------------------------
# Atlas de caracteres para el ojo (cada celda es una letra según su brillo)
# ----------------------------------------------------------------------------
RAMP = [" ", ".", "'", ":", "-", "=", "+", "*", "0", "1", "#", "@"]
ATLAS = None


def build_atlas():
    """36 letras: 3 tonos (blanco, morado, rojo) x 12 niveles de brillo."""
    global ATLAS
    cs = CELL
    atlas = np.zeros((36, cs, cs, 3), dtype=np.uint8)
    for t in range(3):
        for L in range(1, 12):
            l = L / 11.0
            if t == 0:
                col = (70 + 185 * l, 68 + 180 * l, 88 + 170 * l)
            elif t == 1:
                col = (95 + 125 * l, 55 + 95 * l, 155 + 100 * l)
            else:
                col = (120 + 135 * l, 30 + 50 * l, 65 + 60 * l)
            m = get_mask(RAMP[L], round(cs * 1.15), bold=True)
            w, h = m.shape
            canvas = np.zeros((cs, cs), dtype=np.float32)
            # centrar (o recortar) la letra dentro de la celda
            sx, sy = max(0, (w - cs) // 2), max(0, (h - cs) // 2)
            dx, dy = max(0, (cs - w) // 2), max(0, (cs - h) // 2)
            cw, ch_ = min(cs, w), min(cs, h)
            canvas[dx:dx + cw, dy:dy + ch_] = m[sx:sx + cw, sy:sy + ch_]
            atlas[t * 12 + L] = (canvas[..., None] * np.array(col)).clip(0, 255).astype(np.uint8)
    ATLAS = atlas


# ----------------------------------------------------------------------------
# EL OJO (se calcula pequeño con fórmulas y luego se convierte en letras)
# ----------------------------------------------------------------------------
XX, YY = np.meshgrid(np.arange(COLS) + 0.5, np.arange(ROWS) + 0.5, indexing="ij")

_STREAK_A = srng.random(90) * TAU
_STREAK_L = 60 + srng.random(90) * 170
_LASH = 0.7 + srng.random(20) * 0.6


def _streak_lut():
    a = np.zeros(360)
    l = np.full(360, 150.0)
    for ang, lum in zip(_STREAK_A, _STREAK_L):
        b = int(ang / TAU * 360) % 360
        a[b] = 1.0
        l[b] = lum
    a = np.clip(np.convolve(np.r_[a[-1:], a, a[:1]], [0.5, 1, 0.5], mode="valid"), 0, 1) * 0.55
    return a, l


STREAK_A, STREAK_LUM = _streak_lut()


def eye_open(T):
    if T < 4.2:
        return 1 - 0.85 * math.exp(-((T - 2.6) / 0.12) ** 2)       # parpadeo corto
    if T < 5.0:
        return lerp(1, 0.04, float(smooth((T - 4.2) / 0.8)))        # se cierra
    if T < 6.0:
        return 0.04                                                  # cerrado
    if T < 6.8:
        return lerp(0.04, 1, float(smooth((T - 6.0) / 0.8)))        # se abre
    if T < 19.4:
        return 1.0
    if T < 20.4:
        return lerp(1, 0.05, float(smooth((T - 19.4) / 1.0)))       # cierre final
    return 0.05


def eye_gain(T):
    if T < T_TUNNEL:
        g = float(smooth(T / 0.9))
        if T > T_CRACK:
            g *= lerp(1, 0.55, float(smooth((T - T_CRACK) / 1.2)))
        return g
    if T >= T_EYE_BACK:
        g = float(smooth((T - T_EYE_BACK) / 0.7))
        if T > 21.3:
            g *= 1 - float(smooth((T - 21.3) / 0.7))
        return g
    return 0.0


def eye_field(T):
    """Devuelve el ojo como imagen RGB (COLS, ROWS, 3) en valores 0-255."""
    o = eye_open(T)
    spoke = float(smooth((T - 6.6) / 0.8)) if T < T_TUNNEL else 0.0
    dil = 1 + 0.35 * spoke + 0.08 * spoke * math.sin(T * 3)
    gx = math.sin(T * 0.8) * COLS * 0.018 * (1 - spoke * 0.6)
    gy = math.cos(T * 0.6) * COLS * 0.006

    X, Y = XX, YY
    cx, cy = COLS * 0.5, ROWS * 0.43
    rw = COLS * 0.47
    rh = rw * 0.40
    out = np.zeros((COLS, ROWS, 3), dtype=np.float32)

    def over(color, a):
        nonlocal out
        a = a[..., None]
        out = out * (1 - a) + np.asarray(color, dtype=np.float32) * a

    # --- Piel (tonos morados) ---
    d = np.hypot(X - cx, Y - (cy - rh * 0.6)) / (rw * 1.15)
    a = np.interp(d, [0, 0.6, 1], [0.60, 0.35, 0.0])
    over(grad(np.clip(d / 0.6, 0, 1), [(0, (95, 60, 150)), (1, (60, 35, 105))]), a)

    yc = cy + rh * 2.3
    d = np.hypot(X - cx, (Y - yc) / 0.55) / (rw * 1.05)
    a = np.interp(d, [0, 0.55, 1], [0.85, 0.5, 0.0])
    over(grad(np.clip(d / 0.55, 0, 1), [(0, (175, 125, 240)), (1, (120, 80, 190))]), a)

    # Pliegues de la piel (franjas claras)
    for k in range(9):
        y0 = cy + rh * (1.25 + k * 0.30) + 1
        t = np.clip((X - (cx - rw * 1.05)) / (rw * 2.1), 0, 1)
        yline = y0 + 2 * (1 - t) * t * (-rh * 0.22 - 1)
        valid = (X > cx - rw * 1.05) & (X < cx + rw * 1.05)
        cov = np.clip(1 - np.abs(Y - yline) / 0.9, 0, 1) * valid
        over((255, 240, 255), cov * (0.10 + 0.10 * ((k * 7) % 3) / 2))

    # --- Forma del ojo (almendra) ---
    Lx, Ly = cx - rw, cy + rh * 0.18
    Rx, Ry = cx + rw, cy - rh * 0.12
    cu = cy - 2 * rh * o - rh * 0.06
    cl = cy + 2 * rh * 0.64 * (0.25 + 0.75 * o) + rh * 0.05
    t = (X - Lx) / (Rx - Lx)
    inx = (t >= 0) & (t <= 1)
    tc = np.clip(t, 0, 1)
    yu = (1 - tc) ** 2 * Ly + 2 * (1 - tc) * tc * cu + tc ** 2 * Ry
    yl = (1 - tc) ** 2 * Ly + 2 * (1 - tc) * tc * cl + tc ** 2 * Ry
    cov = np.clip(Y - yu + 0.5, 0, 1) * np.clip(yl - Y + 0.5, 0, 1) * inx

    # Esclerótica
    dist = np.hypot(X - cx, Y - cy)
    E = grad(np.clip((dist - 0.1 * rw) / (0.9 * rw), 0, 1),
             [(0, (215, 210, 232)), (0.7, (160, 150, 184)), (1, (70, 55, 98))])

    # Iris
    ix, iy = cx + gx, cy + gy
    ri = rh
    rp = ri * 0.36 * dil
    r = np.hypot(X - ix, Y - iy)
    th = np.arctan2(Y - iy, X - ix)
    ic = np.clip(ri - r + 0.5, 0, 1)
    tr = np.clip((r - rp) / (ri - rp), 0, 1)[..., None]
    iris = np.array((172, 162, 190), np.float32) * (1 - tr) + np.array((92, 82, 115), np.float32) * tr
    E = E * (1 - ic[..., None]) + iris * ic[..., None]

    # Fibras del iris
    b = (((th - T * 0.03) % TAU) / TAU * 360).astype(int) % 360
    lum = STREAK_LUM[b]
    sa = STREAK_A[b] * ((r > rp * 1.1) & (r < ri * 0.85)) * ic
    sc = np.stack([lum, lum - 10, lum + 20], axis=-1)
    E = E * (1 - sa[..., None]) + sc * sa[..., None]

    # Anillo oscuro del borde del iris
    rc = np.clip(0.075 * ri + 0.5 - np.abs(r - 0.97 * ri), 0, 1) * 0.92
    E = E * (1 - rc[..., None]) + np.array((10, 6, 20), np.float32) * rc[..., None]

    # Rayos del escáner
    if spoke > 0:
        n = 14
        dlt = ((th - T * 0.15 + math.pi / n) % (TAU / n)) - math.pi / n
        dperp = r * np.abs(np.sin(dlt))
        mask = (r > rp) & (r < ri)
        c = np.clip(0.4 + 0.5 - dperp, 0, 1) * mask
        c = np.maximum(c, np.clip(0.9 - np.abs(r - 0.62 * ri), 0, 1) * (r > rp))
        c = np.maximum(c, np.clip(0.9 - np.abs(r - 0.82 * ri), 0, 1) * (r > rp))
        c = c * 0.85 * spoke
        E = E * (1 - c[..., None])

    # Pupila
    pc = np.clip(rp - r + 0.5, 0, 1)
    E = E * (1 - pc[..., None])

    # Resplandor rojo alrededor de la pupila
    if spoke > 0:
        gl = np.clip(1 - (r - rp * 0.9) / (ri * 0.7 - rp * 0.9), 0, 1) * (r > rp * 0.9) * (r < ri * 0.7)
        ga = 0.75 * spoke * gl
        E = E * (1 - ga[..., None]) + np.array((255, 50, 70), np.float32) * ga[..., None]
        pc2 = np.clip(rp * 0.95 - r + 0.5, 0, 1)
        E = E * (1 - pc2[..., None])

    # Brillo en la pupila
    gc = np.clip(ri * 0.075 + 0.5 - np.hypot(X - (ix - ri * 0.2), Y - (iy - ri * 0.26)), 0, 1) * 0.9
    E = E * (1 - gc[..., None]) + 255 * gc[..., None]

    over_c = cov
    out = out * (1 - over_c[..., None]) + E * over_c[..., None]

    # --- Contorno oscuro ---
    sl_u = (2 * (1 - tc) * (cu - Ly) + 2 * tc * (Ry - cu)) / (Rx - Lx)
    sl_l = (2 * (1 - tc) * (cl - Ly) + 2 * tc * (Ry - cl)) / (Rx - Lx)
    du = np.abs(Y - yu) / np.sqrt(1 + sl_u ** 2)
    dl = np.abs(Y - yl) / np.sqrt(1 + sl_l ** 2)
    half = max(1.8, rh * 0.13) / 2
    oc = np.clip(half + 0.5 - np.minimum(du, dl), 0, 1) * ((t > -0.01) & (t < 1.01))
    over((6, 3, 12), oc)

    # --- Pliegue del párpado ---
    xa, xb = Lx - rw * 0.02, Rx + rw * 0.02
    t2 = (X - xa) / (xb - xa)
    t2c = np.clip(t2, 0, 1)
    y1, y2 = Ly - rh * 0.25, Ry - rh * 0.25
    ycr = cu - rh * (0.7 + 0.5 * o)
    yc2 = (1 - t2c) ** 2 * y1 + 2 * (1 - t2c) * t2c * ycr + t2c ** 2 * y2
    slc = (2 * (1 - t2c) * (ycr - y1) + 2 * t2c * (y2 - ycr)) / (xb - xa)
    dcr = np.abs(Y - yc2) / np.sqrt(1 + slc ** 2)
    cc = np.clip(1.05 - dcr, 0, 1) * ((t2 >= 0) & (t2 <= 1))
    over((205, 190, 230), cc * 0.55)

    # --- Pestañas ---
    N = len(_LASH)
    for i in range(N):
        tt = 0.06 + 0.88 * (i + 0.5) / N
        mt = 1 - tt
        x = mt * mt * Lx + 2 * mt * tt * cx + tt * tt * Rx
        y = mt * mt * Ly + 2 * mt * tt * cu + tt * tt * Ry
        dx = 2 * mt * (cx - Lx) + 2 * tt * (Rx - cx)
        dy = 2 * mt * (cu - Ly) + 2 * tt * (Ry - cu)
        dlen = math.hypot(dx, dy) or 1
        nx, ny = dy / dlen, -dx / dlen
        if ny > 0:
            nx, ny = -nx, -ny
        ln = rw * 0.11 * _LASH[i] * (0.35 + 0.65 * o)
        p0 = (x, y)
        p1 = (x + nx * ln + (tt - 0.5) * ln * 0.6, y + ny * ln)
        lc = np.clip(1.35 - seg_dist(X, Y, p0, p1), 0, 1) * 0.93
        over((255, 255, 255), lc)

    # --- Párpado cerrado: franja clara con rendija oscura ---
    if o < 0.3:
        k = 1 - o / 0.3

        def curve_dist(P0, C, P2, n=24):
            dmin = np.full(X.shape, 1e9, dtype=np.float32)
            prev = P0
            for s in range(1, n + 1):
                u = s / n
                q = ((1 - u) ** 2 * P0[0] + 2 * (1 - u) * u * C[0] + u * u * P2[0],
                     (1 - u) ** 2 * P0[1] + 2 * (1 - u) * u * C[1] + u * u * P2[1])
                dmin = np.minimum(dmin, seg_dist(X, Y, prev, q))
                prev = q
            return dmin

        d1 = curve_dist((Lx + rw * 0.05, Ly - rh * 0.08), (cx, cy - rh * 0.02),
                        (Rx - rw * 0.05, Ry - rh * 0.04))
        over((255, 248, 255), np.clip(rh * 0.25 + 0.5 - d1, 0, 1) * 0.85 * k)
        d2 = curve_dist((Lx + rw * 0.08, Ly + rh * 0.02), (cx, cy + rh * 0.12),
                        (Rx - rw * 0.06, Ry + rh * 0.02))
        over((0, 0, 0), np.clip(0.7 + 0.5 - d2, 0, 1) * 0.9 * k)

    return np.clip(out, 0, 255)


def ascii_frame(img, gain, glitch):
    """Convierte la imagen del ojo en una imagen de caracteres (LW, LH, 3)."""
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    lum = (0.3 * R + 0.59 * G + 0.11 * B) / 255.0 * gain
    lum = np.where(lum < 0.04, 0.0, lum)
    lum = lum ** 0.85 * (0.9 + 0.2 * rng.random(lum.shape))
    L = np.minimum(11, (lum * 12).astype(np.int32))
    L[lum <= 0] = 0
    tint = np.where((R - B > 55) & (R > 100), 2, np.where(B - G > 20, 1, 0))
    idx = tint * 12 + L
    idx[L == 0] = 0

    if glitch > 0:                                   # filas que se desplazan
        for y in np.nonzero(rng.random(ROWS) < 0.07 * glitch)[0]:
            idx[:, y] = np.roll(idx[:, y], int(round((rng.random() - 0.5) * 10 * glitch)))

    g = ATLAS[idx]                                   # (COLS, ROWS, cs, cs, 3)
    return g.transpose(0, 2, 1, 3, 4).reshape(COLS * CELL, ROWS * CELL, 3).copy()


# ----------------------------------------------------------------------------
# Cristales rotos, estrella oscura y símbolos flotantes
# ----------------------------------------------------------------------------
def _make_shards():
    shards = []
    for i in range(38):
        sliver = i % 5 == 0
        n = 3 if sliver else (3 if rng.random() < 0.5 else 4)
        size = 60 + rng.random() * 90 if sliver else 25 + rng.random() * 70
        pts = []
        for k in range(n):
            ang = k * TAU / n + rng.random() * 0.8
            rad = size * ((1.6 if k == 0 else 0.12) if sliver else 0.5 + rng.random() * 0.6)
            pts.append((math.cos(ang) * rad, math.sin(ang) * rad))
        shards.append(dict(
            pts=np.array(pts), sliver=sliver, a=rng.random() * TAU, v=60 + rng.random() * 220,
            spin=(rng.random() - 0.5) * 5, rot=rng.random() * TAU, z=rng.random(),
            ox=(rng.random() - 0.5) * 0.5, oy=(rng.random() - 0.5) * 0.3,
            delay=rng.random() * 0.25))
    return shards


SHARDS = _make_shards()


def _make_star():
    star = []
    for k in range(12):
        ang = k * TAU / 12
        if k % 2 == 0:
            r = 0.35 + 0.55 * abs(math.cos(ang)) ** 1.4 + rng.random() * 0.12
        else:
            r = 0.26
        star.append((ang + (rng.random() - 0.5) * 0.12, r))
    return star


STAR = _make_star()
STAR_SPARK = [(rng.random() * TAU, math.sqrt(rng.random()) * 0.8, rng.random() * TAU,
               2 + rng.random() * 4) for _ in range(90)]

_GL_CH = "@$%?0+-=1#&*x"
GLYPHS = [dict(a=rng.random() * TAU, v=40 + rng.random() * 260,
               ch=_GL_CH[int(rng.random() * len(_GL_CH))], size=8 + rng.random() * 9,
               col=(235, 228, 255) if rng.random() < 0.7 else
               ((255, 90, 130) if rng.random() < 0.6 else (255, 60, 70)),
               delay=rng.random() * 0.5) for _ in range(110)]


def draw_shatter(px, T):
    tc = T - T_CRACK
    if tc < -0.05:
        return
    cx0, cy0 = LW * 0.5, LH * 0.43

    # Destello al romperse
    if T < T_CRACK + 0.4:
        a = 0.55 * (1 - (T - T_CRACK) / 0.4)
        px[:] = np.clip(px.astype(np.float32) + 255 * a, 0, 255).astype(np.uint8)

    # Estrella oscura en el centro
    ts = T - (T_CRACK + 0.1)
    if ts > 0:
        s = float(smooth(ts / 0.7))
        if T > 10.0:
            s = lerp(1, 8, float(np.clip((T - 10.0) / 0.85, 0, 1)) ** 2)
        R = LW * 0.38 * s
        pts = [(cx0 + math.cos(a) * R * r * 1.25, cy0 + math.sin(a) * R * r) for a, r in STAR]
        res = poly_mask(pts)
        if res is not None:
            x0, y0, m = res
            mf = m.astype(np.float32)
            paint(px, x0, y0, mf, (14, 8, 28), 0.97)
            # brillo rojizo abajo
            gx, gy = np.meshgrid(np.arange(x0, x0 + m.shape[0]) + 0.5,
                                 np.arange(y0, y0 + m.shape[1]) + 0.5, indexing="ij")
            d = np.hypot(gx - cx0, gy - (cy0 + R * 0.5)) / (R * 0.55)
            paint(px, x0, y0, np.clip(1 - d, 0, 1) * mf, (190, 30, 60), 0.5)
            # chispas dentro de la estrella
            for a, rr, ph, sp in STAR_SPARK:
                al = 0.25 + 0.75 * max(0.0, math.sin(T * sp + ph))
                x = int(cx0 + math.cos(a) * R * rr * 1.1)
                y = int(cy0 + math.sin(a) * R * rr * 0.9)
                if x0 <= x < x0 + m.shape[0] and y0 <= y < y0 + m.shape[1] and m[x - x0, y - y0]:
                    paint(px, x, y, np.ones((2, 2), np.float32), (240, 230, 255), al * 0.9)
            for i in range(len(pts)):
                line(px, pts[i], pts[(i + 1) % len(pts)], (210, 190, 255), 1.2 * U, 0.55)

    # Cristales que salen disparados hacia la cámara
    for s in SHARDS:
        t = tc - s["delay"]
        if t < 0:
            continue
        alpha = float(np.clip(1 - (t - 1.5) / 0.8, 0, 1))
        if alpha <= 0:
            continue
        d = s["v"] * U * t * (1 + 0.8 * t)
        x = LW * (0.5 + s["ox"]) + math.cos(s["a"]) * d
        y = LH * (0.43 + s["oy"]) + math.sin(s["a"]) * d
        sc = (0.4 + (0.6 + s["z"] * 1.8) * t) * U
        ang = s["rot"] + s["spin"] * t
        c, sn = math.cos(ang), math.sin(ang)
        p = s["pts"] * sc
        pts = np.stack([x + p[:, 0] * c - p[:, 1] * sn, y + p[:, 0] * sn + p[:, 1] * c], axis=1)
        if s["sliver"]:
            fill_poly(px, pts, (245, 238, 255), 0.75 * alpha)
        else:
            fill_poly(px, pts, (40, 24, 70), 0.88 * alpha)
        for i in range(len(pts)):
            line(px, pts[i], pts[(i + 1) % len(pts)], (255, 255, 255), 1.2, 0.8 * alpha)

    # Símbolos que flotan
    for g in GLYPHS:
        t = tc - g["delay"]
        if t < 0 or t > 2.2:
            continue
        a = max(0.0, 1 - t / 2.2)
        m = get_mask(g["ch"], round(g["size"] * U))
        paint(px, cx0 + math.cos(g["a"]) * g["v"] * U * t - m.shape[0] / 2,
              cy0 + math.sin(g["a"]) * g["v"] * U * t - m.shape[1] / 2, m, g["col"], a)


# ----------------------------------------------------------------------------
# TÚNEL de torres de partículas
# ----------------------------------------------------------------------------
SP_N, SP_DZ = 10, 9
SP_R = SP_N * SP_DZ
TUN = {}


def init_tunnel():
    X, Y, Z, B, S, T = [], [], [], [], [], []
    for side in (-1, 1):
        for k in range(SP_N):
            zb = k * SP_DZ + rng.random() * 4
            xoff = side * (2.6 + rng.random() * 3.4)
            h = 9 + rng.random() * 15
            bw = 2.0 + rng.random() * 1.8
            n = 400
            y = h * rng.random(n) ** 1.35
            w = bw * (1 - y / h) ** 0.9
            X.append(xoff + (rng.random(n) * 2 - 1) * w - side * y * 0.10)
            Y.append(y)
            Z.append(zb + (rng.random(n) - 0.5) * bw * 0.9)
            B.append((0.45 + rng.random(n) * 0.55) * (1 - 0.3 * y / h))
            S.append(0.7 + rng.random(n) * 0.9)
            T.append((rng.random(n) >= 0.7).astype(np.int32))
    TUN.update(X=np.concatenate(X), Y=np.concatenate(Y), Z=np.concatenate(Z),
               B=np.concatenate(B), S=np.concatenate(S), T=np.concatenate(T))

    # Fondo: cielo negro y suelo morado brillante
    yH = int(LH * 0.5)
    bg = np.zeros((LW, LH, 3), dtype=np.uint8)
    bg[:] = (3, 1, 8)
    ys = np.arange(yH, LH)
    f = (ys - yH) / (LH - yH)
    floor = grad(f, [(0, (8, 4, 20)), (0.18, (48, 20, 100)), (0.42, (105, 48, 195)),
                     (0.7, (62, 26, 125)), (1, (20, 8, 45))])
    bg[:, yH:, :] = floor[None, :, :].astype(np.uint8)
    TUN["bg"] = bg

    TUN["stars"] = (rng.random(90), rng.random(90) * 0.5, rng.random(90) * TAU, 1 + rng.random(90) * 3)

    # Lluvia de símbolos
    n = 110
    cols = np.array([(238, 232, 255), (255, 95, 135), (255, 60, 75)])
    k = rng.random(n)
    TUN["drops"] = dict(
        x=rng.random(n) * LW, y=rng.random(n) * LH, v=(50 + rng.random(n) * 210) * U,
        size=(8 + rng.random(n) * 10) * U, col=cols[np.where(k < 0.6, 0, np.where(k < 0.85, 1, 2))],
        a=0.45 + rng.random(n) * 0.55, sw=rng.random(n) * TAU,
        ch=rng.integers(0, len(RAIN_CH), n))


RAIN_CH = "@$%&#?0123456789+-=*/\\|!<>"


def _splat_max(px, xs, ys, vals):
    ok = (xs >= 0) & (xs < LW) & (ys >= 0) & (ys < LH)
    xs, ys, vals = xs[ok], ys[ok], vals[ok]
    px[xs, ys] = np.maximum(px[xs, ys], vals)


def draw_tunnel(T, dt):
    tt = T - T_TUNNEL
    camZ = tt * 5.5
    camX = math.sin(T * 0.5) * 0.6
    yH, f, camH = LH * 0.5, LH * 0.82, 1.7
    px = TUN["bg"].copy()

    # Ondas del suelo avanzando
    for k in range(26):
        z = k * 1.4 - (camZ % 1.4)
        if z < 0.8:
            continue
        y = int(yH + camH * f / z)
        if y >= LH:
            continue
        a = 0.10 * (1 - z / 36)
        px[:, y] = np.clip(px[:, y].astype(np.float32) * (1 - a) + np.array((190, 150, 255)) * a, 0, 255)

    # Estrellitas del cielo
    sx_, sy_, sph, ssp = TUN["stars"]
    a = (0.25 + 0.6 * np.maximum(0, np.sin(T * ssp + sph))) * 0.7
    _splat_max(px, (sx_ * LW).astype(int), (sy_ * LH).astype(int),
               (np.array((235, 230, 255)) * a[:, None]).astype(np.uint8))

    # Torres de partículas y su reflejo en el suelo
    zr = np.mod(TUN["Z"] - camZ, SP_R)
    inv = f / np.maximum(zr, 0.01)
    sx = LW / 2 + (TUN["X"] - camX) * inv
    sy = yH - (TUN["Y"] - camH) * inv
    fog = np.clip(1 - zr / SP_R, 0, 1) ** 0.85 * TUN["B"] * np.clip((zr - 0.8) / 2, 0, 1)
    sz = np.clip(inv * 0.045 * TUN["S"], 1.5, 3.4) * U
    m = (zr >= 0.8) & (fog >= 0.02) & (sx > -10) & (sx < LW + 10)
    sx, sy, fog, sz, tone = sx[m], sy[m], fog[m], sz[m], TUN["T"][m]
    colr = np.where(tone[:, None] == 0, (232, 224, 255), (157, 120, 238))
    xi = sx.astype(int)
    wide = sz >= 2.2
    sy2 = (yH + (TUN["Y"][m] + camH) * inv[m]).astype(int)
    yi = sy.astype(int)
    for off in (0, 1, 2):                                   # trazo vertical de 3 px
        v = (colr * fog[:, None]).astype(np.uint8)
        _splat_max(px, xi, yi + off, v)
        _splat_max(px, xi[wide] + 1, yi[wide] + off, v[wide])
        vr = (colr * (fog * 0.28)[:, None]).astype(np.uint8)  # reflejo
        _splat_max(px, xi, sy2 + off, vr)

    # Lluvia de símbolos
    d = TUN["drops"]
    d["y"] += d["v"] * dt
    d["sw"] += dt * 2
    gone = d["y"] > LH + 20
    n = int(gone.sum())
    if n:
        d["y"][gone] = -20 * U
        d["x"][gone] = rng.random(n) * LW
        d["ch"][gone] = rng.integers(0, len(RAIN_CH), n)
    chg = rng.random(len(d["x"])) < 0.02
    d["ch"][chg] = rng.integers(0, len(RAIN_CH), int(chg.sum()))
    for i in range(len(d["x"])):
        mk = get_mask(RAIN_CH[d["ch"][i]], round(d["size"][i]))
        x = d["x"][i] + math.sin(d["sw"][i]) * 2 * U - mk.shape[0] / 2
        y = d["y"][i] - mk.shape[1] / 2
        paint(px, x, y - d["size"][i] * 1.1, mk, d["col"][i], d["a"][i] * 0.25)
        paint(px, x, y, mk, d["col"][i], d["a"][i])

    # Mariposa de símbolos con marco y coordenadas
    if 15.6 < T < 19.0:
        draw_butterfly(px, T)
    return px


_BF_CH = "@$%?0+-=1#&*x.:"
BUTTER = []
for _ in range(300):
    th = rng.random() * 12 * math.pi
    r_ = math.exp(math.sin(th)) - 2 * math.cos(4 * th) + math.sin((2 * th - math.pi) / 24) ** 5
    BUTTER.append(dict(x=math.sin(th) * r_, y=-math.cos(th) * r_,
                       ch=_BF_CH[int(rng.random() * len(_BF_CH))], a=rng.random() * TAU,
                       v=20 + rng.random() * 90, sz=6 + rng.random() * 5, lav=rng.random() < 0.3))


def draw_butterfly(px, T):
    a = float(smooth((T - 15.6) / 0.8))
    fade = 1 - float(smooth((T - 17.6) / 1.2))              # se deshace al final
    disp = float(smooth((T - 17.6) / 1.4))
    cx = LW * (0.30 + 0.05 * math.sin(T * 0.8))
    cy = LH * (0.30 + 0.03 * math.cos(T * 0.9))
    flap = 0.7 + 0.3 * math.cos(T * 5)
    sc = 17 * U
    al = a * fade
    if al > 0.01:
        for p in BUTTER:
            dx = math.cos(p["a"]) * p["v"] * U * disp * 1.6
            dy = math.sin(p["a"]) * p["v"] * U * disp * 1.6 + disp * 30 * U
            m = get_mask(p["ch"], round(p["sz"] * U))
            col = (190, 160, 255) if p["lav"] else (245, 240, 255)
            paint(px, cx + p["x"] * sc * flap + dx - m.shape[0] / 2,
                  cy + p["y"] * sc * 0.8 + dy - m.shape[1] / 2, m, col, al)
        bw, bh = round(130 * U), round(60 * U)
        rect_outline(px, cx - bw / 2, cy - bh / 2, bw, bh, (235, 225, 255), 0.55 * al)
        line(px, (cx - bw / 2 - 8 * U, cy), (cx - bw / 2 + 6 * U, cy), (235, 225, 255), 1, 0.55 * al)
        line(px, (cx + bw / 2 - 6 * U, cy), (cx + bw / 2 + 8 * U, cy), (235, 225, 255), 1, 0.55 * al)
        line(px, (cx, cy - bh / 2 - 8 * U), (cx, cy - bh / 2 + 6 * U), (235, 225, 255), 1, 0.55 * al)
        hud_text(px, f"x: {int(cx + 40)}  y: {int(cy + 560)}", cx - bw / 2, cy + bh / 2 + 4 * U, 0.85 * al)
        hud_text(px, "tgt: lock", cx - bw / 2, cy + bh / 2 + 14 * U, 0.6 * al)


# ----------------------------------------------------------------------------
# Escena del ojo (inicio, rotura y final)
# ----------------------------------------------------------------------------
def draw_eye_scene(T):
    gain = eye_gain(T)
    if gain > 0.01:
        glitch = 0.0
        if 5.0 < T < 6.0:
            glitch = 0.7                                    # interferencia con el ojo cerrado
        if 8.3 < T < T_CRACK + 1.4:
            glitch = 1.2                                    # al romperse
        if T < 0.9:
            glitch = 1 - T / 0.9                            # al encenderse
        px = ascii_frame(eye_field(T), gain, glitch)
    else:
        px = np.zeros((LW, LH, 3), dtype=np.uint8)

    # Etiquetas tipo HUD
    if 5.0 < T < 6.0:
        a = float(smooth((T - 5.0) / 0.2)) * (1 - float(smooth((T - 5.8) / 0.2)))
        hud_box(px, "IRIS LOCK // OCCLUDED", LW * 0.91, LH * 0.42, a, "right")
        line(px, (LW * 0.91, LH * 0.42 + 7 * U), (LW * 0.995, LH * 0.42 + 7 * U),
             (235, 225, 255), 1, 0.4 * a)
    if 7.0 < T < T_CRACK + 0.2:
        a = float(smooth((T - 7.0) / 0.3))
        hud_text(px, "IRIS_TRK_02", LW * 0.74, LH * 0.205, a)
        hud_text(px, f"conf {0.9 + 0.08 * math.sin(T * 7):.2f}", LW * 0.74, LH * 0.205 + 9 * U, a * 0.8)
        hud_text(px, "scan >>>", LW * 0.74, LH * 0.205 + 18 * U, a * 0.6)

    if T_CRACK <= T < T_TUNNEL:
        draw_shatter(px, T)
    return px


# ----------------------------------------------------------------------------
# Un cuadro completo
# ----------------------------------------------------------------------------
def render(T, dt=0.016):
    """Devuelve el cuadro del segundo T como arreglo (LW, LH, 3) uint8."""
    if T < T_TUNNEL or T >= T_EYE_BACK:
        return draw_eye_scene(T)
    px = draw_tunnel(T, dt)
    black = 0.0
    if T < T_TUNNEL + 1.0:
        black = 1 - float(smooth((T - T_TUNNEL) / 1.0))     # entra desde negro
    if T > T_TUNNEL_END:
        black = float(smooth((T - T_TUNNEL_END) / (T_EYE_BACK - T_TUNNEL_END)))   # sale a negro
    if black > 0:
        px = (px.astype(np.float32) * (1 - black)).astype(np.uint8)
    return px


def prepare():
    """Construye lo que necesita la animación (requiere fuentes disponibles)."""
    build_atlas()
    init_tunnel()


# ----------------------------------------------------------------------------
# Ventana (pygame)
# ----------------------------------------------------------------------------
def main():
    import pygame

    pygame.init()
    pygame.font.init()
    pygame.display.set_caption("Ojo ASCII")

    # La ventana se ajusta a tu pantalla (la animación es vertical)
    info = pygame.display.Info()
    k = min(1.0, info.current_h * 0.88 / LH, info.current_w * 0.95 / LW)
    screen = pygame.display.set_mode((int(LW * k), int(LH * k)), pygame.RESIZABLE)
    frame = pygame.Surface((LW, LH))
    clock = pygame.time.Clock()

    prepare()

    start = pygame.time.get_ticks() / 1000.0
    last = start
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    start = pygame.time.get_ticks() / 1000.0
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                start = pygame.time.get_ticks() / 1000.0

        now = pygame.time.get_ticks() / 1000.0
        dt = min(now - last, 0.05)
        last = now
        T = (now - start) % DURATION

        pygame.surfarray.blit_array(frame, render(T, dt))

        # Escalar manteniendo la proporción y centrar
        sw, sh = screen.get_size()
        s = min(sw / LW, sh / LH)
        size = (max(1, int(LW * s)), max(1, int(LH * s)))
        screen.fill((0, 0, 0))
        screen.blit(pygame.transform.smoothscale(frame, size),
                    ((sw - size[0]) // 2, (sh - size[1]) // 2))
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
