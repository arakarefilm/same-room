"""SAME ROOM: walls, wainscoting, window, curtain, frames, clock, floor lamp, foreground."""
from kit import *
from kit import _sm, _ellipsoid, _capsule, _h
from wood import wood
import landscape as MZ

# ---------------------------------------------------------------- picture painting (sRGB, pixel coordinates; independent of the parameter, done once)
_PICTURES = {}
hx = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], 'f4') / 255

def fields(W, H):
    y, x = np.mgrid[0:H, 0:W].astype('f4'); return x / H, y / H     # unit: picture height

def noise_tex(x, y, fx, fy, s, n=3):
    """Same noise as `kit.fbm`, for a regular grid: the lattice is read once, much faster than writing to disk."""
    X, Y = x[0] * np.float32(fx), y[:, 0] * np.float32(fy); r = 0.
    for i in range(n):
        f = np.float32(2.03 ** i); axes_list = []
        for v in (X * f, Y * f):
            tb = np.floor(v); u = v - tb; u = u * u * u * (u * (u * 6 - 15) + 10); tb = tb.astype(np.int64); j = tb - tb[0]; axes_list.append((j, u, np.arange(tb[0], tb[0] + j[-1] + 2).astype(np.uint32)))
        (ix, ux, gx), (iy, uy, gy) = axes_list; lattice = _h(gx[None, :], gy[:, None], None, s + i * 7)
        a = lattice[iy]; a = a[:, ix] + (a[:, ix + 1] - a[:, ix]) * ux; b = lattice[iy + 1]; b = b[:, ix] + (b[:, ix + 1] - b[:, ix]) * ux
        r = r + ((a + (b - a) * uy[:, None]) * 2 - 1) * np.float32(.5 ** i)
    return r

def overlay(c, m, paint_color, a=1.):
    """Paints with mask m; works only in the filled rectangle of the mask."""
    sy, sx = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if not len(sy): return
    w = (slice(sy[0], sy[-1] + 1), slice(sx[0], sx[-1] + 1))
    c[w] += (np.asarray(paint_color, 'f4') - c[w]) * (np.clip(m[w], 0, 1) * a)[..., None].astype('f4')

def _window(outline, x0, x1, y0, y1):
    x0, y0 = max(int(x0), 0), max(int(y0), 0); x1, y1 = min(int(x1) + 2, outline[1]), min(int(y1) + 2, outline[0])
    if x1 <= x0 or y1 <= y0: return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype('f4'); return (slice(y0, y1), slice(x0, x1)), xx, yy

def line(m, P, r0, r1=None):
    """Writes into the mask a line whose width tapers from end to end."""
    P = np.asarray(P, float); r1 = r0 if r1 is None else r1; r = np.linspace(r0, r1, len(P))
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]; g = max(r[i], r[i + 1]) + 1; w = _window(m.shape, min(a[0], b[0]) - g, max(a[0], b[0]) + g, min(a[1], b[1]) - g, max(a[1], b[1]) + g)
        if w is None: continue
        s, x, y = w; d = b - a; u = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1); uz = np.hypot(x - a[0] - u * d[0], y - a[1] - u * d[1])
        m[s] = np.maximum(m[s], np.clip(r[i] + (r[i + 1] - r[i]) * u - uz + .5, 0, 1))
    return m

def polygon_mask(m, P):
    P = np.asarray(P, float); w = _window(m.shape, P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max())
    if w is None: return m
    s, x, y = w; inner = np.zeros(x.shape, bool)
    for a, b in zip(P, np.roll(P, -1, 0)):
        if a[1] != b[1]: inner ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    m[s] = np.maximum(m[s], inner); return m

def curve(*p, n=16): return curve_profile(*p, n=n)

def leaf(c, base, tip, width, paint_color, ink_color, ribbon=.0, sul=.8, thickness=1.):
    """Watercolor leaf: paint pooling at the edge, thin outline, midrib and side veins."""
    a, b = np.asarray(base, float), np.asarray(tip, float); d = b - a; L = np.hypot(*d); t = d / L; nr = np.array([-t[1], t[0]])
    u = np.linspace(0, 1, 24); side = width * np.sin(pi * u ** .8) ** .9 * (1 - .25 * u); middle = a + np.outer(u, d) + np.outer(ribbon * L * np.sin(pi * u), nr)
    left, right = middle + np.outer(side, nr), middle - np.outer(side, nr); P = np.concatenate([left, right[::-1]])
    m = polygon_mask(np.zeros(c.shape[:2], 'f4'), P); border = line(np.zeros_like(m), np.r_[P, P[:1]], max(width * .13, 1.5))
    overlay(c, m, paint_color, sul); overlay(c, m * border, np.asarray(paint_color) * .72, .6)
    inner = line(np.zeros_like(m), np.r_[P, P[:1]], 1.6 * thickness); line(inner, middle, 2.4 * thickness, .9 * thickness)
    for k in range(3, 20, 3):
        for yn in (left, right): line(inner, curve(middle[k], (middle[k] + yn[k + 2]) / 2 + t * width * .12, yn[min(k + 4, 23)] * .85 + middle[min(k + 4, 23)] * .15, n=5), 1.1 * thickness, .6 * thickness)
    overlay(c, inner, ink_color, .85)

def paper_trace(c, x, y, s, stains=26):
    """Fibers, grain, yellowing and small foxing spots."""
    c *= (1 + .045 * noise_tex(x, y, 300, 90, s) + .05 * noise_tex(x, y, 4, 4, s + 3))[..., None]
    r = rs(s); H = c.shape[0]
    for _ in range(stains):
        px, py, pr = r.uniform(0, c.shape[1]), r.uniform(0, H), r.uniform(1.2, 6); m = line(np.zeros(c.shape[:2], 'f4'), [(px, py), (px + .1, py)], pr)
        overlay(c, m, hx('#8a5a2c'), r.uniform(.08, .3))
    w, hh = x.max() / 2, .5; k = np.maximum(np.abs(x - w) / w, np.abs(y - hh) / hh); overlay(c, soft_step(.72, 1.05, k + .1 * noise_tex(x, y, 6, 6, s + 5)), hx('#a9793f'), .28)

def engraving():
    """Sepia sailboat: old engraving."""
    W, H = 720, 960; x, y = fields(W, H); uf = .6
    tone = .86 - .22 * soft_step(.45, .05, y) + .2 * soft_step(.0, .55, noise_tex(x, y, 3.2, 11, 11, 4)) * soft_step(uf, .25, y)       # sky and horizontal clouds
    shore = uf - .075 * soft_step(.36, .0, x) * (1 + .45 * noise_tex(x, y, 9, 0, 12)) - .02 * soft_step(.55, .75, x) * soft_step(.75, .55, x)
    tone = np.where((y > shore) & (y < uf), .5 + .12 * noise_tex(x, y, 30, 40, 13), tone)
    d = np.clip((y - uf) / (1 - uf), 0, 1); wave = noise_tex(x, y, 9, 120, 14, 3); fine = noise_tex(x, y, 24, 260, 15, 2)
    tone = np.where(y > uf, .62 - .34 * d + .34 * wave * (.5 + d) + .16 * fine, tone)
    tone += .06 * np.sin(y * 2 * pi * 190 + 2 * noise_tex(x, y, 8, 8, 16)) * (y > .03)      # engraving hatching
    c = np.zeros((H, W, 3), 'f4') + hx('#e0cda4'); overlay(c, 1 - np.clip(tone, 0, 1), hx('#382514'))
    P = lambda *q: np.array(q) * H
    def filled(q, paint_color, a=1.): m = polygon_mask(np.zeros((H, W), 'f4'), q); overlay(c, m, paint_color, a); return m
    main_part = np.r_[curve((.385 * H, .17 * H), (.47 * H, .3 * H), (.525 * H, .44 * H), (.54 * H, .575 * H)), P((.392, .56))]
    m = filled(main_part, hx('#d9c193')); overlay(c, m * soft_step(.45, .38, x) + m * (np.sin((x * 1.2 - y * .35) * 420) > .5) * .35, hx('#6d5030'), .55)
    line(m2 := np.zeros((H, W), 'f4'), np.r_[main_part, main_part[:1]], 1.3);
    for q in (.27, .36, .45): line(m2, curve((.39 * H, (q + .025) * H), (.45 * H, q * H), (((q - .17) * .4 + .42) * H, (q + .005) * H)), 1.)
    overlay(c, m2, hx('#3b2817'), .85)
    on = np.r_[curve((.372 * H, .23 * H), (.31 * H, .37 * H), (.235 * H, .5 * H), (.175 * H, .545 * H)), P((.366, .54))]
    m = filled(on, hx('#cbb085')); overlay(c, m * soft_step(.28, .37, x), hx('#6d5030'), .6); overlay(c, line(np.zeros((H, W), 'f4'), np.r_[on, on[:1]], 1.2), hx('#3b2817'), .8)
    filled(np.r_[P((.19, .578), (.62, .57)), curve((.6 * H, .6 * H), (.55 * H, .632 * H), (.4 * H, .642 * H), (.25 * H, .63 * H), (.21 * H, .61 * H))], hx('#2e1e10'))
    m = np.zeros((H, W), 'f4'); line(m, P((.38, .58), (.379, .135)), 2.6, 1.3); line(m, P((.2, .578), (.135, .53)), 1.6, 1.); line(m, P((.135, .53), (.379, .15), (.62, .57)), .7); overlay(c, m, hx('#2e1e10'), .9)
    filled(P((.381, .133), (.43, .147), (.381, .163)), hx('#4a321d'))
    r = rs(17)
    for _ in range(70):     # reflection in water
        yy = r.uniform(.645, .8); w = .2 * (1 - (yy - .645) * 4) * r.uniform(.2, 1); xx = .4 + r.uniform(-.1, .1); overlay(c, line(np.zeros((H, W), 'f4'), P((xx - w / 2, yy), (xx + w / 2, yy)), 1.3, .5), hx('#2e1e10'), .55 * (.8 - yy) / .15)
    for bx, by, s in ((.14, .22, .022), (.21, .18, .015), (.6, .28, .012)):
        overlay(c, line(np.zeros((H, W), 'f4'), curve(((bx - s) * H, by * H), ((bx - s / 2) * H, (by - s * .45) * H), (bx * H, by * H), ((bx + s / 2) * H, (by - s * .45) * H), ((bx + s) * H, by * H)), 1.2), hx('#3b2817'), .8)
    overlay(c, soft_step(.22, .62, np.hypot((x - .375) * 1.2, y - .5)), hx('#c9ae7c'), .38)     # fading
    paper_trace(c, x, y, 21); return np.clip(c, 0, 1), None

def scenery():
    """Small oil painting with green hills. The second array is the paint relief."""
    W, H = 720, 960; x, y = fields(W, H); uf = .6     # horizon matches the engraving: the transition looks like a single picture
    c = np.zeros((H, W, 3), 'f4') + hx('#6f93b4'); overlay(c, soft_step(.05, .5, y), hx('#e9dcc0'))
    overlay(c, soft_step(.0, .5, noise_tex(x, y, 4.5, 9, 31, 4)) * soft_step(.5, .2, y), hx('#f6efe0'))
    s1 = .47 + .07 * noise_tex(x, y, 3.4, 0, 32) + .05 * soft_step(.2, .7, x); overlay(c, soft_step(s1 - .004, s1 + .004, y), hx('#718f96')); overlay(c, soft_step(s1 + .02, s1 + .12, y), hx('#86a08c'), .7)
    s2 = .6 - .085 * np.exp(-((x - .12) / .2) ** 2) + .03 * noise_tex(x, y, 5, 0, 33) + .03 * soft_step(.4, .75, x); overlay(c, soft_step(s2 - .003, s2 + .003, y), hx('#56733c')); overlay(c, soft_step(.1, .6, noise_tex(x, y, 7, 18, 34)) * soft_step(s2, s2 + .03, y), hx('#8da04e'), .8)
    s3 = .76 - .1 * np.exp(-((x - .68) / .24) ** 2) + .025 * noise_tex(x, y, 6, 0, 35); overlay(c, soft_step(s3 - .003, s3 + .003, y), hx('#3f5a2c')); overlay(c, soft_step(s3 + .03, s3 + .2, y), hx('#98883f'), .85); overlay(c, soft_step(.0, .55, noise_tex(x, y, 9, 30, 36)) * soft_step(s3, s3 + .05, y), hx('#c2a552'), .7)
    pathway = curve((.34 * H, H), (.42 * H, .87 * H), (.28 * H, .79 * H), (.38 * H, .71 * H), (.36 * H, .66 * H)); overlay(c, line(np.zeros((H, W), 'f4'), pathway, 26, 3), hx('#d8bd86'), .95)
    P = lambda *q: np.array(q) * H
    for tx, ty, th, tw in ((.55, .665, .19, .022), (.6, .668, .14, .018), (.515, .67, .1, .014), (.13, .56, .07, .012), (.66, .57, .05, .018)):
        u = np.linspace(0, 1, 20); w = tw * np.sin(pi * np.clip(u * .85 + .1, 0, 1)) ** .8; q = np.r_[np.c_[tx - w, ty - th * u], np.c_[tx + w, ty - th * u][::-1]] * H
        overlay(c, polygon_mask(np.zeros((H, W), 'f4'), q), hx('#1f3524')); overlay(c, line(np.zeros((H, W), 'f4'), P((tx - tw * .4, ty - .01), (tx - tw * .15, ty - th * .8)), 4, 1.5), hx('#54703a'), .8)
    def filled(q, paint_color): overlay(c, polygon_mask(np.zeros((H, W), 'f4'), P(*q)), hx(paint_color))
    filled(((.17, .585), (.255, .585), (.255, .635), (.17, .635)), '#efe4cc'); filled(((.155, .587), (.2, .55), (.27, .587)), '#b0502f'); filled(((.228, .603), (.242, .603), (.242, .635), (.228, .635)), '#5b4632')
    # brush strokes
    r = rs(37); lower = c.copy(); rise = np.zeros((H, W), 'f4'); n = 5200; px, py = r.uniform(0, W, n), r.uniform(0, H, n); dims = r.uniform(.6, 1.4, n); aci = r.uniform(-1, 1, n); tone = r.normal(0, .045, n); warm_var = r.normal(0, .025, n); phase = r.uniform(0, 6, n)
    for i in range(n):
        ix, iy = int(px[i]), int(py[i]); fy = iy / H
        a, L, K = (-.35 + .3 * aci[i], 22, 8.5) if fy < s1[0, ix] else (.25 * aci[i], 16, 6) if fy < s3[0, ix] else (-1.35 + .5 * aci[i], 16, 4.5)
        L *= dims[i]; K *= dims[i]; w = _window((H, W), ix - L, ix + L, iy - L, iy + L)
        if w is None: continue
        s, xx, yy = w; ca, sa = cos(a), sin(a); u = (xx - ix) * ca + (yy - iy) * sa; v = -(xx - ix) * sa + (yy - iy) * ca; d = np.sqrt((u / L) ** 2 + (v / K) ** 2)
        al = np.clip((1 - d) * 2.6, 0, 1) * (.75 + .25 * np.sin(v * 1.9 + phase[i]))
        paint_color = lower[iy, ix] * (1 + tone[i]) + warm_var[i] * np.array([1, .2, -1], 'f4')
        c[s] += (paint_color - c[s]) * (al * .88)[..., None]
        rise[s] += (np.clip(1 - d * d, 0, 1) * (.6 + .4 * np.sin(v * 1.9 + phase[i])) - rise[s]) * al * .8
    for tx, ty in ((.17, .585), (.255, .585)): overlay(c, line(np.zeros((H, W), 'f4'), P((tx, ty), (tx, .635)), 1.5), hx('#efe4cc'), .7)
    c *= (1 + .03 * np.sin(x * H * 1.3) * np.sin(y * H * 1.3))[..., None]        # canvas texture
    c *= 1 - .22 * soft_step(.3, .75, np.hypot(x - .375, y - .5))[..., None]; c = c * np.array([1.0, .975, .9], 'f4')     # old varnish
    return np.clip(c, 0, 1), rise

def herbarium():
    """Fine-lined, watercolored botanical plate."""
    W, H = 720, 930; x, y = fields(W, H); c = np.zeros((H, W, 3), 'f4') + hx('#e7dcbf'); P = lambda *q: [(a * W, b * H) for a, b in q]; ink = hx('#4a3c28')
    stem = curve(*P((.47, .86), (.52, .72), (.49, .55), (.45, .4), (.5, .25), (.56, .14)))
    r = rs(41)
    for j, k in enumerate((8, 16, 24, 32, 41, 50, 59, 68)):
        s = 1 if j % 2 else -1; t = stem[k]; extent = W * (.3 - .022 * j) * r.uniform(.85, 1.1); a = -.55 - .09 * j + r.uniform(-.2, .2); b0 = t + [s * W * .02, -W * .012]
        line(m := np.zeros((H, W), 'f4'), [t, b0], 4.); overlay(c, m, ink, .8)
        leaf(c, b0, b0 + extent * np.array([s * cos(a), sin(a)]), extent * .23, hx('#5f7a38') if j % 3 else hx('#7e8434'), ink, -.09 * s)
    m = line(np.zeros((H, W), 'f4'), stem, 8, 3); overlay(c, m, hx('#6f7234'), .9); overlay(c, np.clip(m - line(np.zeros((H, W), 'f4'), stem, 5.5, .8), 0, 1), ink, .85)
    for fx, fy, br in ((.56, .14, .1), (.38, .21, .075), (.69, .25, .062)):
        o = np.array([fx * W, fy * H]); overlay(c, line(np.zeros((H, W), 'f4'), curve(stem[55 if fx < .5 else 66], (stem[64] + o) / 2 + [0, 14], o), 3.5, 2.5), ink, .8)
        for q in range(6): a = q * pi / 3 + fx * 7; leaf(c, o, o + br * W * np.array([cos(a), sin(a) * .82]), br * W * .3, hx('#b2492f'), ink, .08, .85)
        overlay(c, line(np.zeros((H, W), 'f4'), [o, o + .1], br * W * .2), hx('#c99a34'), .95)
    for q in range(5):      # seed detail in the corner
        o = np.array([.76 * W + (q % 3) * 26, .72 * H + (q // 3) * 32 + (q % 2) * 7]); leaf(c, o, o + [9, -20], 7, hx('#8a6a3a'), ink, .1, .7)
    m = np.zeros((H, W), 'f4')      # handwritten label
    for row, x0, x1, thickness in ((.905, .3, .7, 2.6), (.935, .4, .6, 1.8), (.8, .72, .86, 1.4)):
        xx = x0 * W
        while xx < x1 * W:
            u = np.linspace(0, r.uniform(16, 44), 26); g = r.uniform(4, 7) * min(thickness / 1.3, 1.4); m = line(m, np.c_[xx + u + 3 * np.sin(u * .9), row * H + g * np.sin(u * r.uniform(.55, .85)) - g * 1.6 * (np.arange(26) < 3)], thickness); xx += u[-1] + 11
    overlay(c, m, ink, .75)
    for i in (.035, .048): overlay(c, line(np.zeros((H, W), 'f4'), P((i, i), (1 - i, i), (1 - i, 1 - i), (i, 1 - i), (i, i)), 2.4 if i < .04 else 1.2), ink, .7)
    paper_trace(c, x, y, 42, 34); return np.clip(c, 0, 1), None

def abstract_art():
    """Large, plain abstract screen print."""
    W, H = 1080, 830; x, y = fields(W, H); c = np.zeros((H, W, 3), 'f4') + hx('#eee7d6'); w = W / H
    yy = y + .0016 * noise_tex(x, y, 90, 90, 51); xx = x + .0016 * noise_tex(x, y, 90, 90, 52)
    def start(m, paint_color, a=1.): m = m * (.93 + .07 * soft_step(-.5, .1, noise_tex(x, y, 160, 160, 53))); c[:] = c * (1 - (m * a)[..., None] * (1 - hx(paint_color)))     # overprinting
    soft_k = lambda d: np.clip(.5 - d * H, 0, 1)
    start(soft_k(np.where(yy < .55, np.hypot(xx - .42, yy - .55) - .26, np.maximum(np.abs(xx - .42) - .26, yy - .9))), '#c4613c')
    start(soft_k(np.hypot(xx - .8, yy - .38) - .2), '#2c4a62', .95)
    start(soft_k(np.maximum(np.abs(xx - w * .7) - .26, np.abs(yy - .76) - .075)), '#d8a548', .92)
    start(soft_k(np.hypot(xx - 1.08, yy - .2) - .045), '#2a2520')
    m = line(np.zeros((H, W), 'f4'), curve((.09 * H, .42 * H), (.34 * H, .16 * H), (.66 * H, .25 * H), (.92 * H, .66 * H), (1.21 * H, .54 * H), n=30), 3.2, 2.2); start(m, '#2a2520', .9)
    for k in range(5): start(line(np.zeros((H, W), 'f4'), [(.12 * H, (.74 + .032 * k) * H), (.3 * H, (.74 + .032 * k) * H)], 3), '#7f8f76', .9)
    c *= (1 + .035 * noise_tex(x, y, 320, 320, 54) + .02 * noise_tex(x, y, 6, 6, 55))[..., None]
    return np.clip(c, 0, 1), None

def dried():
    """Dried flower taped to paper."""
    W, H = 640, 505; x, y = fields(W, H); c = np.zeros((H, W, 3), 'f4') + hx('#d6c296'); P = lambda *q: [(a * W, b * H) for a, b in q]; r = rs(61)
    stem = curve(*P((.34, .9), (.44, .7), (.52, .52), (.56, .34)))
    for k, s, extent in ((10, -1, .24), (19, 1, .2), (27, -1, .14)):
        t = stem[k]; leaf(c, t, t + extent * W * np.array([s * .8, -.45]), extent * W * .16, hx('#5e5a26'), hx('#3a2e14'), .12 * s, .95)
    overlay(c, line(np.zeros((H, W), 'f4'), stem, 7, 4), hx('#4f3a16'), .95)
    for o, br in ((stem[-1], .2), (np.array([.74 * W, .4 * H]), .12), (np.array([.36 * W, .28 * H]), .1)):
        overlay(c, line(np.zeros((H, W), 'f4'), curve(stem[30], (stem[34] + o) / 2 + [8, 6], o), 4, 2.5), hx('#4f3a16'), .9)
        for q in range(18):
            a = q * 2 * pi / 18 + r.uniform(-.1, .1); L = br * W * r.uniform(.6, 1.1)
            leaf(c, o, o + L * np.array([cos(a), sin(a) * .9]), L * .15, hx('#7a2c48') if q % 3 else hx('#a4581f'), hx('#3e1822'), r.uniform(-.2, .2), .9, .6)
        for _ in range(60): p = o + r.normal(0, br * W * .09, 2); overlay(c, line(np.zeros((H, W), 'f4'), [p, p + .1], r.uniform(2, 4)), hx('#8a5c22'), .85)
    overlay(c, polygon_mask(np.zeros((H, W), 'f4'), P((.34, .76), (.52, .8), (.505, .862), (.325, .82))), hx('#c9b47e'), .7)
    m = np.zeros((H, W), 'f4')
    for row, x0 in ((.88, .66), (.925, .7)):
        u = np.linspace(0, .22 * W, 130); line(m, np.c_[x0 * W + u + 3 * np.sin(u * .5), row * H + 7 * np.sin(u * .34) * np.sin(u * .09)], 2)
    overlay(c, m, hx('#5a4a34'), .7); paper_trace(c, x, y, 62, 30); return np.clip(c, 0, 1), None

def canvas_art(label):
    """(picture, relief). Painting is expensive: done once per process, read from disk as long as this file is unchanged."""
    if label not in _PICTURES:
        with open(__file__, 'rb') as f: pathway = os.path.join(CACHE_DIR, f'picture_{label}_{hashlib.blake2b(f.read(), digest_size=8).hexdigest()}.npz')
        try:
            with np.load(pathway) as z: _PICTURES[label] = z['c'] / np.float32(255), z['y'] / np.float32(255) if 'y' in z.files else None
        except Exception:
            c, rise = {'engraving': engraving, 'scenery': scenery, 'herbarium': herbarium, 'abstract_art': abstract_art, 'dried': dried}[label]()
            c = c ** dict(engraving=1.2, scenery=1.15, herbarium=1.3, abstract_art=1.3, dried=1.25)[label]; _PICTURES[label] = c, rise
            d = {'c': np.uint8(c * 255 + .5)}
            if rise is not None: d['y'] = np.uint8(np.clip(rise, 0, 1) * 255 + .5)
            os.makedirs(CACHE_DIR, exist_ok=True); g = f'{pathway}.{os.getpid()}.npz'; np.savez(g, **d)
            try: os.replace(g, pathway)
            except OSError: pass
    return _PICTURES[label]

def dial(W=512):
    x, y = coord_grid(2, 2, W, W); r, th = np.hypot(x, y), np.arctan2(x, y); P = np.stack([x.ravel(), y.ravel()], 1); c = srgb('#eadfc2') * (1 + .09 * fbm(P, 2, 5).reshape(x.shape)[..., None]); c = c * (1 - .3 * soft_step(.7, 1, r))[..., None]
    dk = (r > .84) & (r < .9) & (np.abs(((th / (2 * pi) * 60 + .5) % 1) - .5) * 2 * pi / 60 * r < .007); ring = (np.abs(r - .84) < .006) | (np.abs(r - .9) < .006); c = np.where((dk | ring)[..., None], srgb('#241c14'), c)
    ROM = ['XII', 'I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI']; EN = {'I': .055, 'V': .115, 'X': .115}
    for s, m in enumerate(ROM):         # Roman numerals from lines
        a = s * pi / 6; u = x * cos(a) - y * sin(a); v = x * sin(a) + y * cos(a) - .68; w = sum(EN[q] for q in m); q0 = -w / 2
        for q in m:
            o = u - q0 - EN[q] / 2; b = np.abs(v) < .105; tip = (np.abs(np.abs(v) - .1) < .008) & (np.abs(o) < EN[q] / 2 + .004)
            z = np.abs(o) < .014 if q == 'I' else ((np.abs(o + .22 * (v + .105) * 1.0 * -1 + .0) < .013) | (np.abs(o - .22 * (v + .105)) < .008) if q == 'V' else (np.abs(o - .4 * v) < .008) | (np.abs(o + .4 * v) < .015)); c = np.where(((z & b) | tip)[..., None], srgb('#1d1611'), c); q0 += EN[q]
    return enc(c)

# ---------------------------------------------------------------- room
LR = .9                             # wainscoting height
THIRD = (-1.36, 1.43)              # place of the vanished frame
BUTTON = (.17, 1.2)                  # light switch

def plaster(label, paint_color, mat_in, kl=0., iz=None):
    """Old limewash: roller and brush marks, blotchy tone. If `iz` is given it is the front wall (wainscot paint, frame mark, around the switch)."""
    s = M(label); y = s.near(); paint_color = np.asarray(paint_color, float); sep = s.d('SeparateXYZ', {'Vector': y}); px, pz = sep.outputs[0], sep.outputs[2]
    a = s.noise_at(y, 1.15, 5, .6, .5); e = s.noise_at(y, 3.6, 6, .62, .9); b = s.noise_at(y, 70., 4, .7)
    roll_mat = s.noise_at(s.scaled(y, (8.5, 8.5, .55)), 1.3, 3, .55, .3); brush = s.noise_at(s.scaled(y, (6., 6., 34.), rot=(0, .7, 0)), 1., 3, .6, .8)
    c = s.blend(s.between(a, .32, .72), paint_color * .9, np.minimum(paint_color * 1.08, 1))
    c = s.blend(s.mat('MULTIPLY', s.between(e, .5, .74), .3), c, paint_color * (.86, .8, .7))
    c = s.blend(s.between(roll_mat, .44, .62, 0, .55), c, paint_color * .9)
    c = s.blend(s.between(brush, .52, .72, 0, .25), c, np.minimum(paint_color * 1.1, 1))
    dirt = s.mat('MULTIPLY', s.between(pz, .5, .05), s.between(e, .3, .7, .1, .45)); c = s.blend(dirt, c, paint_color * .48)
    rough = s.mat('ADD', mat_in, s.mat('MULTIPLY', s.mat('SUBTRACT', e, .5), .22))
    if iz is not None:
        far = lambda v, m: s.mat('ABSOLUTE', s.mat('SUBTRACT', v, m))
        if iz > 0:          # unfaded rectangle
            k = s.mat('MULTIPLY', s.between(far(px, THIRD[0]), .149, .140), s.between(far(pz, THIRD[1]), .129, .120))
            c = s.blend(s.mat('MULTIPLY', k, iz), c, paint_color * (.8, .79, .73))
            dust = s.mat('MULTIPLY', s.between(far(px, THIRD[0]), .15, .12), s.between(far(pz, THIRD[1] + .128), .007, .001)); c = s.blend(s.mat('MULTIPLY', dust, iz * .6), c, paint_color * .55)
        d = s.d('VectorMath', {0: s.scaled(y, (1, 0, 1)), 1: (BUTTON[0], 0, BUTTON[1] - .02)}, operation='DISTANCE').outputs['Value']
        halo = s.mat('MULTIPLY', s.between(d, .17, .035), s.between(s.noise_at(y, 17., 4, .65), .3, .65, .25, 1.))
        c = s.blend(s.mat('MULTIPLY', halo, .5), c, paint_color * (.72, .66, .57)); rough = s.mat('SUBTRACT', rough, s.mat('MULTIPLY', halo, .34))
        if kl > 0: c = s.blend(s.mat('MULTIPLY', s.between(pz, LR + .002, LR - .002), kl), c, s.blend(s.between(roll_mat, .4, .65), srgb('#e4dcc6') * .9, srgb('#e4dcc6') * .83))
    h = s.mat('ADD', s.mat('ADD', s.mat('MULTIPLY', a, 1.3), s.mat('MULTIPLY', b, .14)), s.mat('ADD', s.mat('MULTIPLY', roll_mat, .2), s.mat('MULTIPLY', brush, .12)))
    return s.adjust(paint_color=c, rough=rough, reflect=.2, normal=s.bump(h, .34, .011)).m

def joinery_paint(label, paint_color):
    """Old joinery painted over in layers: brush track, worn toward the bottom, showing old paint and wood in places."""
    s = M(label); y = s.near(); pz = s.d('SeparateXYZ', {'Vector': y}).outputs[2]
    brush = s.noise_at(s.scaled(y, (170., 170., 7.)), 1., 3, .55); n = s.noise_at(y, 34., 5, .72, .4); net_ = s.between(pz, 1.45, .98, .35, 1.)
    c = s.blend(s.between(s.noise_at(y, 6., 5, .62), .42, .72, 0, .6), paint_color, np.asarray(paint_color) * (.86, .82, .7))
    aged = s.mat('MULTIPLY', s.between(n, .625, .645), net_); woody = s.mat('MULTIPLY', s.between(n, .69, .705), net_)
    c = s.blend(aged, c, srgb('#a89c80')); c = s.blend(woody, c, srgb('#6b4b30'))
    h = s.mat('SUBTRACT', s.mat('MULTIPLY', brush, .35), s.mat('ADD', s.mat('MULTIPLY', aged, .4), s.mat('MULTIPLY', woody, .5)))
    return s.adjust(paint_color=c, rough=s.mat('MULTIPLY_ADD', s.noise_at(y, 15., 4), .3, .24), normal=s.bump(h, .35, .0018), reflect=.42).m

def room(p):
    kd, kl, kp = p['walls'], p['wainscot'], p['window_frame']; dr = mix(srgb('#d4bf8c'), srgb('#628a7e'), kd); mat_in = float(mix(.86, .93, kd))
    on = plaster('wall_front', dr, mat_in, float(kl), float(soft_step(0, .5, p['picture_frame'])) * .75); upper = plaster('wall_side', dr, mat_in)
    paint_white = paint('skirting', mix(srgb('#e6d8ba'), srgb('#e9e4d6'), kl), .42)
    cx, yk = 1.25, mix(.7, .8, kp); za, zs, spread = .99, mix(2.17, 1.72, kp), mix(0., .52, kp)
    def bright(w, margin=0., N=96):
        """Perimeter of the window opening, counterclockwise."""
        w = w - margin; t = np.linspace(0, 1, N); a = np.stack([cx - w + 2 * w * t, np.full(N, za + margin)], 1); b = np.stack([np.full(N, cx + w), za + margin + (zs - za - 2 * margin) * t], 1); q = pi * t
        arc = np.stack([cx + w * np.cos(q), zs - margin + spread * np.sin(q)], 1); c = b[::-1] * [-1, 1] + [2 * cx, 0]; b[-1, 1] = arc[0, 1]; c[0, 1] = arc[-1, 1]
        return np.concatenate([a[:-1], b[:-1], arc[:-1], c[:-1]])
    C = bright(yk); n = len(C); o = np.array([cx, 1.6]); dd = C - o; x0, x1, z0, z1 = LEFT_X, 2.8, 0., 2.95
    with np.errstate(divide='ignore'): s = np.minimum(np.where(dd[:, 0] > 0, (x1 - cx) / dd[:, 0], (x0 - cx) / dd[:, 0]), np.where(dd[:, 1] > 0, (z1 - 1.6) / dd[:, 1], (z0 - 1.6) / dd[:, 1]))
    outer = o + dd * s[:, None]; corner = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])
    for q in corner: outer[np.argmin(np.hypot(*(outer - q).T))] = q
    c3 = lambda q, y: np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1)
    V = np.concatenate([c3(C, 0), c3(outer, 0)]); i = np.arange(n); j = (i + 1) % n; net('walls', V, np.stack([i, i + n, j + n, j], 1), on, flat=True)      # single piece
    net('jambs', np.concatenate([c3(C, 0), c3(C, .3)]), np.stack([i, j, j + n, i + n], 1), paint('jamb', mix(srgb('#efe6d2'), srgb('#e8e6dc'), kp), .6), flat=True)
    # side walls, ceiling, back; on the left the window the sun enters through (out of frame)
    ya, yb, wa, wb = -4.25, -1.65, .95, 2.4; side = lambda y0, y1, a, b, x: net('side', [[x, y0, a], [x, y1, a], [x, y1, b], [x, y0, b]], [[0, 1, 2, 3]], upper, flat=True)
    for q in ((-6.5, 0, 0, wa), (-6.5, 0, wb, 2.95), (-6.5, ya, wa, wb), (yb, 0, wa, wb)): side(*q, LEFT_X)
    side(-6.5, 0, 0, 2.95, 2.8); ceil_paint = paint('ceiling', srgb('#e9e2d2'), .8); net('ceiling', [[-2.8, -6.5, 2.95], [2.8, -6.5, 2.95], [2.8, 0, 2.95], [-2.8, 0, 2.95]], [[0, 1, 2, 3]], ceil_paint, flat=True)
    net('back', [[-2.8, -6.5, 0], [2.8, -6.5, 0], [2.8, -6.5, 2.95], [-2.8, -6.5, 2.95]], [[0, 1, 2, 3]], upper, flat=True); white_paint = joinery_paint('joinery', srgb('#e9e1cd'))
    for y in np.linspace(ya, yb, 5): box_shape('g', .05, .055 if y in (ya, yb) else .035, wb - wa, white_paint, (LEFT_X, y, (wa + wb) / 2))
    for z in (wa, 1.72, wb): box_shape('g', .05, yb - ya, .04, white_paint, (LEFT_X, (ya + yb) / 2, z))
    # window joinery: follows the frame gap
    def casing(p0, p1, y0, y1, m=white_paint, label='casing'):
        a, b = bright(yk, p0), bright(yk, p1); Q = np.concatenate([c3(a, y0), c3(b, y0), c3(b, y1), c3(a, y1)]); F = []
        for u in range(3): F.append(np.stack([i + u * n, i + (u + 1) * n, j + (u + 1) * n, j + u * n], 1))
        net(label, Q, np.concatenate(F), m)
    casing(-.01, .055, .14, .2); casing(.05, .1, .125, .19)
    putty = paint('putty', srgb('#cfc4a8'), .7); casing(.099, .108, .168, .19, putty, 'putty')
    for q in (.014, .038, .072): casing(q, q + .006, .1365 if q < .05 else .1215, .15, label='molding')      # profile mouldings
    top_z = lambda x: zs + spread * math.sqrt(max(1 - ((x - cx) / yk) ** 2, 0))
    length_o = top_z(cx) - za - .04
    box_shape('middle', .045, .05, length_o, white_paint, (cx, .16, (za + top_z(cx)) / 2), .007)
    for q, e in ((.36, mix(.03, .0, kp)), (.68, mix(.03, .034, kp))):
        if e > .002: box_shape('mullion', 2 * yk - .1, .04, float(e), white_paint, (cx, .16, za + (2.17 - za) * q), min(.007, float(e) / 3))
    pr = metal('espagnolette', srgb('#9a7a44'), .32)
    pipe('spindle', [[cx + .012, .131, za + .06], [cx + .012, .131, za + length_o / 2], [cx + .012, .131, za + length_o - .04]], .0038, pr, 8)
    for z in (za + .1, za + length_o - .1): box_shape('nest', .022, .012, .016, pr, (cx + .012, .13, z), .003)
    box_shape('mirror', .02, .008, .085, pr, (cx + .006, .132, 1.45), .004)
    pipe('arm', curve_profile((cx + .006, .128, 1.462), (cx + .006, .104, 1.462), (cx + .012, .098, 1.44), (cx + .016, .1, 1.395), n=8), np.r_[np.full(16, .0055), np.linspace(.0055, .008, 9)], pr, 10)
    for sg in (-1, 1):
        for z in (1.17, mix(1.95, 1.66, kp)): pipe('hinge', [[cx + sg * (yk - .052), .118, z - .03], [cx + sg * (yk - .052), .118, z], [cx + sg * (yk - .052), .118, z + .03]], .0055, pr, 8)
    marb = M('marble'); y = marb.noise_at(marb.near(), 5., 8, .7, 2.2); marb.adjust(paint_color=marb.blend(marb.between(y, .47, .56), srgb('#8f8a82'), srgb('#ddd6c9')), rough=.24); box_shape('sill', 2 * yk + .2, .315, .035, marb.m, (cx, .1125, za - .016), .006)
    box_shape('skirting', 5.6, .02, .11, paint_white, (0, -.01, .055), .004); box_shape('skirting_s', .02, 6, .11, paint_white, (LEFT_X + .01, -3, .055), .004); box_shape('skirting_r', .02, 6, .11, paint_white, (2.79, -3, .055), .004)
    if kl > .01:                        # mouldings and wainscot panels swell slowly out of the wall
        box_shape('chair_piece', 5.6, .006 + .024 * kl, .045, paint('slat', mix(dr, srgb('#e4dcc6'), kl), .5), (0, .004 - .016 * kl, LR), .004)     # comes out of the plaster: no coplanar faces
        for x in np.arange(-2.5, 2.8, .56):
            for (w, h, a, b) in ((.42, .02, 0, .3), (.42, .02, 0, -.3), (.02, .62, -.2, 0), (.02, .62, .2, 0)): box_shape('belly', w, .004 + .016 * kl, h, on, (x + a, .003 - .01 * kl, .5 + b), .002)
    net('landscape', [[0, 12, -2], [9, 12, -2], [9, 12, 6], [0, 12, 6]], [[0, 1, 2, 3]], None, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], flat=True)
    s = M('landscape'); e = s.d('Emission', {'Color': s.tex(picture('landscape', MZ.landscape(p['landscape'])), s.uv(), uz='EXTEND').outputs[0], 'Strength': MZ.SCALE_F * float(mix(2.45, 2.3, p['landscape']))}); s.t.links.new(e.outputs[0], s.o.inputs[0]); o = bpy.data.objects['landscape']; o.data.materials.append(s.m); o.visible_diffuse = False; o.visible_shadow = False
    # light switch
    copper = paint('button', srgb('#e6dcc4'), .24); box_shape('button', .078, .012, .078, copper, (BUTTON[0], -.006, BUTTON[1]), .008)
    lathe('button_shadow', curve_profile((0, .011), (.019, .01), (.025, .004), (.027, 0)), copper, 40, R=turn(pi / 2, 'x'), near=(BUTTON[0], -.012, BUTTON[1]))
    pipe('handle', [[BUTTON[0], -.021, BUTTON[1]], [BUTTON[0], -.032, BUTTON[1] - .008], [BUTTON[0], -.038, BUTTON[1] - .013]], [.0042, .0038, .0045], copper, 10)
    # evil eye bead, socket
    for r, z, c in ((.05, .004, '#12308f'), (.031, .008, '#eef2f4'), (.021, .011, '#5fb4dd'), (.0105, .014, '#0b0d14')):
        a = np.linspace(0, pi / 2, 8); s = M('evil_eye', paint_color=srgb(c), rough=.08, coat=1., coat_rough=.04); lathe('evil_eye', np.stack([r * np.cos(a), z * np.sin(a) + z * .6], 1), s.m, 48, R=turn(pi / 2, 'x'), near=(.22, -.004, 1.63))
    pipe('ip', [[.22, -.008, 1.68], [.221, -.006, 1.73], [.22, -.004, 1.77]], .0016, paint('ip', srgb('#c9b48a')), 6); box_shape('socket', .082, .012, .082, paint('socket', srgb('#e9e2d0'), .3), (.2, -.006, .34), .006)
    for q in (-.011, .011): lathe('hole', [[0, 0], [.0035, 0]], paint('black_mask', (.01, .01, .01)), 12, R=turn(pi / 2, 'x'), near=(.2 + q, -.0125, .34))

# ---------------------------------------------------------------- curtain
def curtain_fabric(kk):
    """First state: thin linen sheer (filters light, what is behind shows); last state: heavy mustard weave."""
    s = M('curtain'); v = s.uv(); u = s.d('SeparateXYZ', {'Vector': v}); uw, uz = u.outputs[0], u.outputs[1]; r = mix(srgb('#eee6d0'), srgb('#b98526'), kk)
    step_len = float(mix(.003, .0048, kk)); ip = s.mat('SINE', s.mat('MULTIPLY', uw, 2 * pi / step_len)); iq = s.mat('SINE', s.mat('MULTIPLY', uz, 2 * pi / step_len))
    lengthwise = s.noise_at(s.scaled(v, (190., 3., 1.)), 1., 2, .6); crosswise = s.noise_at(s.scaled(v, (4., 170., 1.)), 1., 2, .6); fiber = s.mat('ADD', lengthwise, crosswise)      # linen slubs
    stain = s.noise_at(s.near(), 11., 5, .65)
    c = s.blend(s.between(stain, .3, .72), r * .84, np.minimum(r * 1.08, 1))
    c = s.blend(s.between(fiber, 1.02, 1.3, 0, float(mix(.55, .7, kk))), c, r * .7)
    c = s.blend(s.between(fiber, .98, .72, 0, .5), c, np.minimum(r * 1.2, 1))
    skirt = s.mat('MAXIMUM', s.between(uz, 2.235, 2.24), s.between(uw, .022, .02))     # bottom and side hems
    c = s.blend(s.mat('MULTIPLY', skirt, .35), c, r * .7)
    stitch = s.between(s.mat('ABSOLUTE', s.mat('SUBTRACT', uz, 2.232)), .0035, .001); c = s.blend(s.mat('MULTIPLY', stitch, .6), c, r * .55)
    h = s.mat('ADD', s.mat('MULTIPLY', s.mat('ADD', ip, iq), .4), s.mat('MULTIPLY', fiber, 1.3))
    s.adjust(paint_color=c, rough=.88, velvet=float(mix(.2, .55, kk)), velvet_p=.4, normal=s.bump(h, float(mix(.3, .4, kk)), float(mix(.0008, .0016, kk))), reflect=.12)
    if kk > 0: s.adjust(velvet_r=mix((1, 1, 1), np.minimum(srgb('#f0c860') * 1.1, 1), kk))
    light_up = s.d('BsdfTranslucent', {'Color': c}); k1 = s.d('MixShader'); s.bond(float(mix(.5, .16, kk)), k1.inputs[0]); s.t.links.new(s.b.outputs[0], k1.inputs[1]); s.t.links.new(light_up.outputs[0], k1.inputs[2])
    sparse = s.between(fiber, .85, 1.25, 1., .25); translucency = s.mat('MULTIPLY', s.mat('MULTIPLY', sparse, float(mix(.44, 0., kk))), s.mat('SUBTRACT', 1., skirt))
    k2 = s.d('MixShader'); s.bond(translucency, k2.inputs[0]); s.t.links.new(k1.outputs[0], k2.inputs[1]); s.t.links.new(s.d('BsdfTransparent').outputs[0], k2.inputs[2]); s.t.links.new(k2.outputs[0], s.o.inputs[0])
    return s.m

def curtain(p):
    kk = float(p['curtain']); m_ = curtain_fabric(kk)
    m, n = 170, 320; z = np.linspace(0, 1, m)[:, None] + 0 * np.linspace(0, 1, n)[None]; w = 0 * z + np.linspace(0, 1, n)[None]
    g = lambda a, b, s: noise_at(np.stack([a.ravel(), b.ravel()], 1), 1, s).reshape(a.shape)
    for sg, x0 in ((-1, .3), (1, 2.2)):
        s0 = 70 + (sg > 0) * 11; width = mix(.36, .47, kk)
        fu = 2 * pi * 7 * (w - .03) / .94                                                   # tight pleats from ring to ring at the top
        fa = 2 * pi * (mix(4.6, 3.8, kk) * w + .6 * g(w * 4.3, 0 * w, s0) + .22 * g(w * 3.5, z * 2.2, s0 + 1)) + sg * 1.3       # uneven, wandering folds below
        vary = np.clip(1 + .85 * g(w * 6.5, z * 1.1, s0 + 2), .35, 1.8)
        upper = -(.5 - .5 * np.cos(fu)) * mix(.036, .042, kk) * (1 + .35 * g(w * 7, 0 * w, s0 + 3))
        lower = np.sin(fa + .55 * np.sin(fa)) * mix(.027, .05, kk) * vary + np.sin(2.1 * fa + 3 * g(w * 3, z * 1.5, s0 + 4)) * .008 * soft_step(.15, .7, z)
        b = soft_step(.03, .5, z); dy = upper * (1 - b) + (lower - .012) * b
        wrinkle = (.0045 * g(w * 9, z * 14, s0 + 5) + .003 * g(w * 30, z * 5, s0 + 6)) * soft_step(.02, .2, z)
        long_len = 2.29 + .1; pathway = z * long_len; dirt = np.clip((pathway - 2.19) / (long_len - 2.19), 0, 1)        # pooling on the floor
        Z = np.where(pathway < 2.19, 2.29 - pathway, .006 + .094 * (1 - dirt) ** 2.2 + .016 * np.sin(dirt * 7 + fa * .7) ** 2 * dirt * (1 - dirt * .5))
        Z -= .012 * np.sin(fu / 2) ** 2 * (1 - soft_step(0, .08, z))
        Y = -.108 + dy + wrinkle - dirt ** 1.3 * (.055 + .03 * g(w * 8, dirt * 2, s0 + 7)) - .012 * dirt * np.sin(dirt * 16 + fa)
        wide = width * (1 - .11 * np.sin(np.clip(z * 1.15, 0, 1) * pi) * (1 - .45 * kk) + .05 * z ** 4)
        X = x0 - sg * (wide * w + .016 * b * np.cos(fa) * soft_step(0, .06, w) * soft_step(1, .94, w) + .007 * (1 - b) * np.sin(fu) + .012 * g(w * 2, z * 3, s0 + 8) * soft_step(.2, .8, z) + .02 * z ** 2 + .025 * dirt * g(w * 6, 0 * w, s0 + 9))
        surface('curtain', np.dstack([X, np.minimum(Y, -.052), Z]), m_, np.dstack([w * .95, z * 2.26]))
        for q in np.linspace(.03, .97, 8): th = np.linspace(0, 2 * pi, 24, endpoint=False); pipe('ring', np.stack([np.full(24, x0 - sg * width * q), -.105 + .017 * np.cos(th), 2.312 + .017 * np.sin(th)], 1), .0024, metal('brass', srgb('#b98d47')), 6, True)
    pr = metal('curtain rod', srgb('#a57a3a')); pipe('cornice', [[.16, -.105, 2.322], [1.2, -.105, 2.318], [2.36, -.105, 2.322]], .0095, pr, 16)
    for x in (.15, 2.37): a = np.linspace(0, pi, 14); lathe('knob', np.stack([.02 * np.sin(a), -.02 * np.cos(a)], 1), pr, 24, (x, -.105, 2.322))

# ---------------------------------------------------------------- frames
def glass_material(fog=0.):
    """Thin glass. `fog`: faint diagonal reflection bands."""
    glass = M('glass', paint_color=(1, 1, 1), rough=.02, reflect=.5)
    f = glass.d('MixShader')
    glass.bond(glass.d('LayerWeight', {'Blend': .12}).outputs[0], f.inputs[0])
    glass.t.links.new(glass.d('BsdfTransparent').outputs[0], f.inputs[1])
    glass.t.links.new(glass.d('BsdfGlossy', {'Roughness': .03}).outputs[0], f.inputs[2])
    last = f
    if fog:
        sep = glass.d('SeparateXYZ', {'Vector': glass.near()}); t = glass.mat('MULTIPLY_ADD', sep.outputs[2], .62, sep.outputs[0])
        stripe = glass.mat('MAXIMUM', glass.between(glass.mat('SINE', glass.mat('MULTIPLY', t, 19.)), .55, 1.), glass.mat('MULTIPLY', glass.between(glass.mat('SINE', glass.mat('MULTIPLY_ADD', t, 43., 1.7)), .85, 1.), .6))
        last = glass.d('MixShader'); glass.bond(glass.mat('MULTIPLY', stripe, fog), last.inputs[0]); glass.t.links.new(f.outputs[0], last.inputs[1]); glass.t.links.new(glass.d('BsdfDiffuse', {'Color': (.8, .84, .9, 1.)}).outputs[0], last.inputs[2])
    glass.t.links.new(last.outputs[0], glass.o.inputs[0])
    return glass.m

def miter(label, hw, hh, profile_pts, m, R, near):
    """Sweeps the (inward distance, protrusion) profile along four edges with mitered joints; sharp corners."""
    pr = np.asarray(profile_pts, float); d, o = pr[:, 0], pr[:, 1]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]
    corner = np.stack([np.stack([sx * (hw - d), -o, sz * (hh - d)], 1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for k in range(4):
        P = np.stack([corner[k], corner[(k + 1) % 4]], 1); extent = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
        uv = np.stack([np.stack([(hw - d) * 0 + k * .37, L], 1), np.stack([extent + k * .37, L], 1)], 1); uv[:, 0, 0] += d; uv[:, 1, 0] -= d
        surface(label, P @ R.T + near, m, uv)

def picture_material(portion, kk, ta):
    """Blends two pictures with `kk`; each is cropped to its own aspect ratio (via uv). The oil paint relief is added too."""
    s = M('picture'); uv = s.uv(); paint_color = []; bump = None
    for label in portion:
        A, rise = canvas_art(label); ca = A.shape[1] / A.shape[0]; ox, oy = min(ta / ca, 1), min(ca / ta, 1)
        v = s.scaled(uv, (ox, oy, 1), ((1 - ox) / 2, (1 - oy) / 2, 0)); paint_color.append(s.tex(picture(label, A), v, uz='EXTEND').outputs[0])
        if rise is not None and kk > 0: bump = s.bump(s.tex(picture(label + '_k', np.repeat(rise[..., None], 3, 2), False), v, uz='EXTEND').outputs[0], .5 * kk, .0016)
    s.adjust(paint_color=paint_color[0] if len(paint_color) == 1 else s.blend(kk, paint_color[0], paint_color[1]), rough=.62, reflect=.25)
    if bump is not None: s.adjust(normal=bump)
    return s.m

def picture_frames(p):
    kk = float(p['picture_frame']); ah = wood('picture_frame', srgb('#6b4324'), srgb('#2b160a'), .28, 2.6, .5); al = metal('gilt', srgb('#c29a52'), .34); glass = glass_material(.03)
    brass_yellow = metal('yellow_stripe', srgb('#b99049'), .3)
    rust = paint('passepartout', srgb('#e6dcc3'), .85, srgb('#c9b791'), .25, .15); chamfer = paint('chamfer', srgb('#f4eee0'), .8, srgb('#ddd1b4'), .1, .2)
    L = [((-1.93, 1.72), (-1.95, 1.74), (.44, .56), (.31, .39), ah, .5, ('engraving', 'scenery')), ((-1.34, 1.87), (-1.33, 1.76), (.27, .33), (.52, .42), al, -.8, ('herbarium', 'abstract_art')), ((-1.36, 1.43), (-1.36, 1.43), (.24, .2), (.012, .01), ah, 1.1, ('dried',))]
    for i, (a, b, s0, s1, m, eg, artwork) in enumerate(L):
        (x, z), (w, h) = mix(a, b, kk), mix(s0, s1, kk); w, h = float(w), float(h)
        if i == 2 and kk > .97: lathe('nail', [[0, .012], [.004, .01], [.004, 0]], al, 12, R=turn(pi / 2, 'x'), near=(-1.36, 0, 1.5)); continue
        R = turn(radians(eg), 'y'); q = min(.026, w * .12); near = np.array([x, 0, z]); W, H = w / 2 + q, h / 2 + q; k = q / .026
        # main profile: outer edge, ridge, groove, inner lip (depth gets thinner on small frames)
        pr = curve_profile((0, .002), (.001 * k, .022 * k), (.006 * k, .031 * k), (.012 * k, .028 * k), (.017 * k, .019 * k), (.022 * k, .0185 * k), (.0245 * k, .023 * k), (.027 * k, .018 * k), n=5)
        miter('picture_frame', W, H, pr, m, R, near)
        miter('stripe', w / 2 - .001 * k, h / 2 - .001 * k, curve_profile((0, .013 * k), (.002 * k, .019 * k), (.0055 * k, .017 * k), (.007 * k, .011 * k), n=4), brass_yellow, R, near)
        if m is al:     # row of beads on the gilded frame
            for d, o_, rb in ((.006, .0315, .0032), (.0245, .0225, .0024)):
                corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [W - d * k, H - d * k]
                for u in range(4):
                    A_, B_ = corners[u], corners[(u + 1) % 4]; uz = np.linalg.norm(B_ - A_); t = np.linspace(0, 1, max(int(uz / .0016), 4)); P2 = A_ + np.outer(t, B_ - A_)
                    P = np.c_[P2[:, 0], np.full(len(t), -o_ * k), P2[:, 1]] @ R.T + near; pipe('bead', P, rb * k * (.45 + .55 * np.abs(np.sin(pi * t * round(uz / .0085)))), al, 8)
        inner_w, inner_h = w / 2 - .007 * k, h / 2 - .007 * k; mw = .12 * min(w, h); rw, rh = inner_w - mw, inner_h - mw
        miter('passepartout', inner_w + .002 * k, inner_h + .002 * k, [(0, .011 * k), (mw + .002 * k - .004 * k, .011 * k)], rust, R, near)
        miter('chamfer', rw + .004 * k, rh + .004 * k, [(0, .011 * k), (.004 * k, .0075 * k)], chamfer, R, near)
        K = np.array([[-rw, 0, -rh], [rw, 0, -rh], [rw, 0, rh], [-rw, 0, rh]]); net('picture', K, [[0, 1, 2, 3]], picture_material(artwork, kk, rw / rh), uv=[[0, 0], [1, 0], [1, 1], [0, 1]], flat=True, R=R, near=(x, -.0075 * k, z))
        K = np.array([[-inner_w, 0, -inner_h], [inner_w, 0, -inner_h], [inner_w, 0, inner_h], [-inner_w, 0, inner_h]]); net('glass', K, [[0, 1, 2, 3]], glass, flat=True, R=R, near=(x, -.0145 * k, z))

# ---------------------------------------------------------------- clock
def clock(p, pendulum=False):
    glass = glass_material(.045)
    kk = p['clock']; x = CLOCK['x']; a = mix(.142, .172, kk); z1, z0 = mix(2.03, 2.02, kk), mix(1.37, 1.43, kk); r = mix(.012, .165, kk); H = (z1 - z0) / 2; zc = (z1 + z0) / 2; ah = wood('clock', mix(srgb('#7a4a28'), srgb('#b98c58'), kk), mix(srgb('#3a1f10'), srgb('#7a5430'), kk), .24, 2., .45)
    def upright(a, h, r, n=24):
        q = np.concatenate([np.stack([sx * (a - r) + r * np.cos(t), sz * (h - r) + r * np.sin(t)], 1) for sx, sz, t in ((1, 1, np.linspace(0, pi / 2, n)), (-1, 1, np.linspace(pi / 2, pi, n)), (-1, -1, np.linspace(pi, 1.5 * pi, n)), (1, -1, np.linspace(1.5 * pi, 2 * pi, n)))]); return q
    D1, D2, D3 = upright(a, H, r), upright(a - .012, H - .012, max(r - .012, .004)), upright(a - .03, H - .03, max(r - .03, .004)); hal = [(D1, 0), (D1, -.09), (D2, -.104), (D3, -.1), (D3, -.012)]; P = np.array([np.c_[np.r_[q, q[:1]][:, 0], np.full(len(q) + 1, y), np.r_[q, q[:1]][:, 1]] for q, y in hal]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[1], axis=0), axis=1))]); uv = np.dstack(np.broadcast_arrays(L[None], np.array([0, .1, .12, .14, .22])[:, None])); surface('casing', P + [x, 0, zc], ah, uv)
    inner = wood('inner', srgb('#6d4526'), srgb('#331b0e'), .5, 2.); n = len(D3); net('inner', np.r_[np.c_[D3[:, 0], np.full(n, -.012), D3[:, 1]], [[0, -.012, 0]]], [[i, (i + 1) % n, n] for i in range(n)], inner, uv=np.r_[D3[:, ::-1], [[0, 0]]], near=(x, 0, zc), flat=True); net('glass_dark', np.r_[np.c_[D3[:, 0], np.full(n, -.098), D3[:, 1]], [[0, -.098, 0]]], [[i, (i + 1) % n, n] for i in range(n)], glass, near=(x, 0, zc), flat=True)
    brass = metal('clock_part', srgb('#c49a52'), .24)
    def carve(q, y, rb, stride, m):        # pearl string carving: goes around the perimeter at equal spacing
        q = np.r_[q, q[:1]]; l = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; k = int(l[-1] / .0022); t = np.linspace(0, l[-1], k, endpoint=False)
        pipe('carve', np.c_[x + np.interp(t, l, q[:, 0]), np.full(k, y), zc + np.interp(t, l, q[:, 1])], rb * (.42 + .58 * np.abs(np.sin(pi * t / l[-1] * round(l[-1] / stride)))), m, 8, True)
    carve(upright(a - .006, H - .006, max(r - .006, .006)), -.098, .0048, .014, ah)
    pipe('inner_brass', np.c_[x + D3[:, 0], np.full(n, -.1), zc + D3[:, 1]], .0022, brass, 8, True)
    for dz in (mix(.16, .11, kk), -mix(.16, .11, kk)): pipe('hinge', [[x - a + .024, -.107, zc + dz - .022], [x - a + .024, -.107, zc + dz], [x - a + .024, -.107, zc + dz + .022]], .0042, brass, 8)
    lathe('lock_part', curve_profile((0, .006), (.006, .005), (.009, 0)), brass, 24, R=turn(pi / 2, 'x'), near=(x + a - .022, -.102, zc - .07))
    kz = 1 - kk
    if kz > .03:
        box_shape('crown', 2 * a + .05, .115, .03, ah, (x, -.055, z1 + .008), .007); box_shape('crown2', 2 * a + .022, .1, .012, ah, (x, -.05, z1 - .012), .004)
        t = np.linspace(0, pi, 40); q = np.stack([(a - .015) * np.cos(t), .09 * kz * np.sin(t) ** .8], 1); net('pediment', np.r_[np.c_[q[:, 0], np.full(40, -.085), q[:, 1]], np.c_[q[:, 0], np.full(40, -.03), q[:, 1]]], [[i, i + 1, i + 41, i + 40] for i in range(39)], ah, near=(x, 0, z1 + .02), uv=np.r_[q, q + [0, .06]]); net('pediment2', np.r_[np.c_[q[:, 0], np.full(40, -.085), q[:, 1]], [[0, -.085, 0]]], [[i, 40, i + 1] for i in range(39)], ah, near=(x, 0, z1 + .02), flat=True, uv=np.r_[q, [[0, 0]]])
        pipe('pediment_molding', np.c_[x + q[:, 0] * .96, np.full(40, -.088), z1 + .02 + q[:, 1] * .93], .0048 * min(float(kz) * 2, 1), ah, 8)
        lathe('rose_sdf', curve_profile((0, .012), (.009, .008), (.012, .009), (.022, .006), (.026, 0)), ah, 32, R=turn(pi / 2, 'x'), near=(x, -.086, z1 + .02 + .036 * kz))
    zk = z1 - mix(.145, .168, kk); rk = mix(.1, .112, kk); s = M('dial'); s.adjust(paint_color=s.tex(picture('dial', dial()), s.uv()).outputs[0], rough=.45); t = np.linspace(0, 2 * pi, 97)[:-1]; net('dial', np.r_[np.c_[rk * np.cos(t), np.zeros(96), rk * np.sin(t)], [[0, 0, 0]]], [[i, (i + 1) % 96, 96] for i in range(96)], s.m, uv=np.r_[np.c_[np.cos(t), np.sin(t)] * .5 + .5, [[.5, .5]]], near=(x, -.05, zk), flat=True); pr = brass; t = np.linspace(0, 2 * pi, 80, endpoint=False); pipe('hoop', np.c_[x + rk * np.cos(t), np.full(80, -.053), zk + rk * np.sin(t)], .0055, pr, 10, True)
    pipe('hoop2', np.c_[x + (rk + .009) * np.cos(t), np.full(80, -.05), zk + (rk + .009) * np.sin(t)], .0024, pr, 8, True)
    ka = paint('needle', (.012, .01, .01), .35)
    for a0, a1, b, w, y in ((305, 140, .052, .0075, -.056), (60, 240, .078, .005, -.059)): R = turn(radians(mix(a0, a1, kk)), 'y'); net('needle', [[-w / 2, 0, -.016], [w / 2, 0, -.016], [w * .8, 0, b * .55], [0, 0, b], [-w * .8, 0, b * .55]], [[0, 1, 2, 4]], ka, R=R, near=(x, y, zk), flat=True); net('needle2', [[w * .8, 0, b * .55], [0, 0, b], [-w * .8, 0, b * .55]], [[0, 1, 2]], ka, R=R, near=(x, y, zk), flat=True)
    lathe('belly_inner', curve_profile((0, .008), (.006, .006), (.008, 0)), pr, 20, R=turn(pi / 2, 'x'), near=(x, -.058, zk))
    if pendulum:
        sx, sy, sz = CLOCK['pendulum']; b = CLOCK['extent']; pipe('stem', [[sx, sy, sz - .06], [sx, sy, sz - b]], .0024, pr, 8); lathe('disk', curve_profile((0, .0075), (.02, .007), (.036, .0045), (.041, 0), (.036, -.004), (0, -.006)), pr, 60, R=turn(pi / 2, 'x'), near=(sx, sy, sz - b))

# ---------------------------------------------------------------- floor lamp
def lamp(p):
    kk = float(p['lamp']); x, y = -2.36, -.52; h = mix(1.5, 1.3, kk); pr = metal('lamp_post', mix(srgb('#a07a3e'), srgb('#5d5348'), kk), .3); lathe('base', curve_profile((0, .03), (.05, .028), (.12, .016), (.145, .006), (.145, 0)), pr, 64, (x, y, 0)); pipe('pillar', [[x, y, .02], [x + .002, y, h * .5], [x, y, h + .06]], .0095, pr, 14); lathe('bangle', curve_profile((.0095, 0), (.018, .012), (.0095, .03)), pr, 24, (x, y, h * .55))
    a = np.linspace(0, 2 * pi, 481); tri = np.abs((a * 42 / (2 * pi)) % 1 - .5) * 2 - .5; pl = 1 + .07 * (1 - kk) * tri        # sharp pleats
    def body(s, fog=1.):
        r0, z0 = mix(.215, .115, s), h - .02 + .27 * s; t = .1 + (pi - .2) * (1 - s); r1, z1 = .155 * np.sin(t), h + .13 + .155 * np.cos(t); r, z = mix(r0, r1, kk), mix(z0, z1, kk)
        return np.stack([r[:, None] * np.cos(a) * pl * fog, r[:, None] * np.sin(a) * pl * fog, np.repeat(z[:, None], len(a), 1)], -1) + [x, y, 0]
    def fabric_(label, c, translucency):
        m = M(label); g = m.noise_at(m.near(), 130., 3); cc = m.blend(m.between(g, .3, .7), c * .86, c)
        sep = m.d('SeparateXYZ', {'Vector': m.near()}); aci = m.mat('ARCTAN2', m.mat('SUBTRACT', sep.outputs[1], y), m.mat('SUBTRACT', sep.outputs[0], x))
        thread_mix = m.between(m.mat('ABSOLUTE', m.mat('SINE', m.mat('MULTIPLY_ADD', aci, 3., .5))), .12, .03)     # inner wire skeleton
        cc = m.blend(m.mat('MULTIPLY', thread_mix, .3 * (1 - kk)), cc, c * .35)
        m.adjust(paint_color=cc, rough=float(mix(.9, .1, kk)), reflect=float(mix(.15, .5, kk)), coat=kk * .7, coat_rough=.06, normal=m.bump(g, float(.25 * (1 - kk) + .02), .0012))
        tr = m.d('BsdfTranslucent', {'Color': cc}); q = m.d('MixShader'); m.bond(translucency, q.inputs[0]); m.t.links.new(m.b.outputs[0], q.inputs[1]); m.t.links.new(tr.outputs[0], q.inputs[2]); m.t.links.new(q.outputs[0], m.o.inputs[0]); return m.m
    m = fabric_('lampshade', mix(srgb('#dcc08a'), srgb('#efe9da'), kk), .5); surface('lampshade', body(np.linspace(0, 1, 40)), m, reverse=True)
    band = fabric_('band', mix(srgb('#9a7442'), srgb('#e8e1d0'), kk), float(mix(.25, .5, kk)))
    for s0, s1 in ((0, .075), (.93, 1)): surface('band', body(np.linspace(s0, s1, 8), 1 + .012 * (1 - kk) + .001), band, reverse=True)
    for s in (0., 1.): pipe('strand', body(np.array([s]), 1.004)[0, :-1], .0016 + .0016 * (1 - kk), band if s == 0 else pr, 8, True)
    P = np.array([[x + .1, y + .06, .008], [x + .3, y + .2, .006], [x + .62, y + .36, .006], [x + 1.1, y + .44, .006], [x + 1.7, y + .47, .007], [x + 2.3, y + .5, .012], [x + 2.5, y + .505, .12], [.2, -.02, .3]]); pipe('cable', curve_profile(*P, n=8), .0032, paint('cable', (.03, .025, .02), .5), 8); return np.array([x, y, h + .11])

def foreground(p):
    m = wood('door', srgb('#5a3820'), srgb('#24130a'), .4)
    for sg in (-1, 1): box_shape('casing_trim', .3, .05, 3, m, (sg * 1.302, -3.35, 1.45), .012, uvd=True); box_shape('casing_trim2', .05, .03, 3, m, (sg * 1.16, -3.38, 1.45), .01, uvd=True)
