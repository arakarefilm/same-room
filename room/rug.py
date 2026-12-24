"""SAME ROOM: rug. First state: a stepped Anatolian kilim; last state: a round pile medallion rug.

Both patterns share one layout: every motif has two positions, two sizes and two shapes; the in-between state is
between them (shapes melt through distance fields) and the symmetry never breaks.
"""
from kit import *

W, H = 2.7, 1.8                 # area covered by the pattern (m)
EN, HEIGHT = 2100, 1400
CENTER = np.array([.12, -1.42])
NS = 96                         # resolution of the motif shapes
MARGIN = 1.3                       # shape field -`MARGIN`..`MARGIN`


# ---------------------------------------------------------------- motif shapes
def _quarter(rows_spec):
    """The top right quadrant (first row is the topmost) is mirrored on both axes."""
    q = np.array([[c == 'X' for c in s] for s in rows_spec]); q = np.concatenate([q[:, ::-1], q], 1)
    return np.concatenate([q, q[::-1]], 0)


def _medallion():
    """Stepped, hooked hexagonal medallion."""
    n = 14; width = [14, 14, 12, 12, 11, 11, 9, 9, 7, 7, 6, 6, 4, 4]      # row widths from the center upward
    q = np.zeros((n + 2, n + 3), bool)
    for r, w in enumerate(width): q[r, :w - 1] = True
    for r in (2, 6, 10):                                                # hooks
        w = width[r] - 1
        for dr, dc in ((0, 0), (0, 1), (1, 1), (2, 1), (2, 0)): q[r + dr, w + dc] = True
    q[n:n + 2, :2] = True
    return _quarter([''.join('X' if c else '.' for c in s) for s in q[::-1]])


KILIM_PARTS = dict(
    med=_medallion(),
    ram_horn=_quarter(['..XXX..', '.XX.XX.', '.X...X.', '.X.X.X.', 'XX.XXX.', 'XX.....', 'XXXX...', 'XXXXXXX']),       # ram's horn
    hands_on_hips=_quarter(['XXX....', 'XXX.XX.', '.X...XX', '.XXXXXX', '.X.....', 'XX.....', 'XXXX...', 'XXXXXX.']),       # hands on hips
    eye=_quarter(['X.....', 'XXX...', '..XX..', 'X..XX.', 'XX..XX', 'XX.XXX']),
    plus=_quarter(['XX...', 'XX...', 'XXXX.', 'XXXXX', 'XXXXX']),
    double_hook=_quarter(['XXXXX', 'X...X', 'X.XXX', 'X....', 'XXX..', 'XXXXX']))


def _sdf(mask):
    """Signed distance from the mask (in shape units; negative inside)."""
    a = np.pad(mask, 1); border = np.zeros_like(a)
    for extra in (0, 1):
        d = np.diff(a.astype(np.int8), axis=extra) != 0
        border[tuple(slice(None, -1) if i == extra else slice(None) for i in (0, 1))] |= d
        border[tuple(slice(1, None) if i == extra else slice(None) for i in (0, 1))] |= d
    B = np.argwhere(border[1:-1, 1:-1] & mask).astype('f4'); P = np.indices(mask.shape).reshape(2, -1).T.astype('f4')
    d = np.sqrt(np.maximum(((P ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * P @ B.T).min(1), 0)).reshape(mask.shape)
    d = np.where(mask, -d - .5, d - .5)
    return (d * (2 * MARGIN / NS)).astype('f4')


def _shapes():
    s = (np.arange(NS) + .5) / NS * 2 * MARGIN - MARGIN; u, v = np.meshgrid(s, -s); r, th = np.hypot(u, v), np.arctan2(v, u)
    out = {}
    for label, g in KILIM_PARTS.items():
        h, w = g.shape; i = np.floor((1 - v) / 2 * h).astype(int); j = np.floor((u + 1) / 2 * w).astype(int)
        out[label] = _sdf((np.abs(u) < 1) & (np.abs(v) < 1) & g[i.clip(0, h - 1), j.clip(0, w - 1)])
    out.update(
        star_sdf=_sdf(r < .66 + .34 * np.abs((th * 16 / (2 * pi)) % 1 * 2 - 1) ** 1.3),
        rose8=_sdf(r < .55 + .45 * np.abs(np.cos(th * 4)) ** .8),
        circle=_sdf(r < .92),
        leaf=_sdf(np.abs(v) < 1.0 * np.clip(1 - u * u, 0, 1) ** .85),
        lozenge=_sdf(np.abs(u) ** .9 + np.abs(v) ** .9 < 1))
    return out


SHAPE = _shapes()

# each color is a pair (dye in the kilim, blue at the end): the pattern is painted with labels and melts between two tables
_R0 = dict(Z='#8c2519', K='#a83a24', H='#bd8428', C='#d9c69a', L='#1b2440', V='#4f2a1a', Y='#565c28', G='#b4604a')   # ground red mustard cream navy brown moss rose
_R1 = dict(z='#1f4266', n='#112640', m='#3f719a', a='#8db2c6', k='#d8ddd8', g='#2d5a80')
PAIRS = []


def R_(c):
    """'Kz' = K in the kilim, z at the end."""
    if c not in PAIRS: PAIRS.append(c)
    return PAIRS.index(c)


GROUND = R_('Zz')


def _blend_shapes(b0, b1, u, v, k):
    """Between two shapes; at the ends only one is sampled."""
    if k <= 0: return _sample(SHAPE[b0], u, v)
    if k >= 1: return _sample(SHAPE[b1], u, v)
    return _sample(SHAPE[b0], u, v) * (1 - k) + _sample(SHAPE[b1], u, v) * k


def _motifs():
    """Each motif: (first x, y, half width, half height, angle), (same for last), layers [(first shape, last shape, scale, fill, border)]."""
    L = []
    def last(r, th, hw, hh, ac): return (r * cos(th), r * sin(th), hw, hh, ac)
    def coat(a_, b_, scaled, filling, border): return (a_, b_, scaled, R_(filling), R_(border))
    L.append(((0, 0, .235, .405, 0), (0, 0, .29, .29, 0),
              [coat('med', 'star_sdf', 1., 'Lk', 'Cn'), coat('med', 'circle', .76, 'Km', 'Hn'), coat('med', 'rose8', .60, 'Ca', 'Ln'), coat('double_hook', 'circle', .30, 'Yn', 'Va'), coat('eye', 'rose8', .25, 'Hk', 'Lm'), coat('plus', 'circle', .075, 'Km', 'Cn')]))
    leaf = lambda b0, c0, c1, c2: [coat(b0, 'leaf', 1., c0 + 'a', c1 + 'n'), coat(b0, 'leaf', .68, c2 + 'k', c0 + 'm')]
    for sx in (1, -1):
        L.append(((.62 * sx, 0, .215, .375, 0), last(.432, 0 if sx > 0 else pi, .122, .068, 0),
                  leaf('med', 'L', 'H', 'C') + [coat('med', 'leaf', .46, 'Ym', 'Lm'), coat('eye', 'circle', .24, 'Hn', 'La')]))
        L.append(((0, .405 * sx, .085, .052, 0), last(.432, pi / 2 * sx, .122, .068, pi / 2 * sx), leaf('eye', 'H', 'L', 'C') + [coat('plus', 'leaf', .42, 'Cm', 'Km')]))
        for sy in (1, -1):
            th = math.atan2(sy, sx)
            L.append(((.315 * sx, .29 * sy, .095, .115, 0), last(.432, th, .122, .068, pi / 4 * sx * sy), leaf('ram_horn', 'C', 'L', 'H') + [coat('plus', 'leaf', .3, 'Vm', 'Vm')]))
            # outer ring: sixteen pointed leaves
            for k, (x, y, hw, hh, b) in enumerate(((.155, .385, .06, .07, 'hands_on_hips'), (.475, .39, .075, .068, 'ram_horn'), (.79, .39, .06, .068, 'hands_on_hips'), (.925, .15, .052, .125, 'double_hook'))):
                th = pi / 2 * (1 - (2 * k + 1) / 8); th = math.atan2(sin(th) * sy, cos(th) * sx); ac = (th + pi / 2) % pi - pi / 2
                L.append(((x * sx, y * sy, hw, hh, 0), last(.615, th, .072, .040, ac), [coat(b, 'leaf', 1., 'CHCG'[k] + 'm', 'La'), coat('plus', 'leaf', .42, 'KYKV'[k] + 'k', 'CCCC'[k] + 'm')]))
            # dot ring: thirty-two small ones
            near = ((.955, .045), (.955, .29), (.945, .41), (.645, .435), (.345, .42), (.29, .395), (.36, .135), (.37, .045))
            for k, (x, y) in enumerate(near):
                th = (k + .5) * pi / 16; th = math.atan2(sin(th) * sy, cos(th) * sx)
                L.append(((x * sx, y * sy, .030, .030, 0), last(.722, th, .027, .027, 0), [coat(('plus', 'eye')[k % 2], 'circle', 1., 'CHYCHCHG'[k] + 'ak'[k % 2], 'Ln')]))
    return L


MOTIFS = _motifs()
BORDER = {k: R_(v) for k, v in dict(border='Ln', stripe='Kn', outer='Ca', outer_z='Ln', inner='Hm', main_part='Ln', ram_horn='Ck', ram_inner='Ka', eye='Ha', eye_inner='Yn', between='Ca', su='Ck', filtered='Kn', last='Ln').items()}
RING = [(.308, .009, R_('Za')), (.555, .007, R_('Zm')), (.668, .012, R_('Zn')), (.690, .004, R_('Za')), (.787, .010, R_('Zm')), (.815, .003, R_('Za'))]
PAL0 = np.array([srgb(_R0[c[0]]) for c in PAIRS], 'f4'); PAL1 = np.array([srgb(_R1[c[1]]) for c in PAIRS], 'f4')


def _sample(S, u, v):
    """Bilinear sample from the shape field."""
    x = np.clip((u + MARGIN) * (NS / (2 * MARGIN)) - .5, 0, NS - 1.001); y = np.clip((MARGIN - v) * (NS / (2 * MARGIN)) - .5, 0, NS - 1.001)
    i, j = y.astype(np.int32), x.astype(np.int32); fx, fy = x - j, y - i; k = i * NS + j; S = S.ravel()
    a = S.take(k); a += (S.take(k + 1) - a) * fx; b = S.take(k + NS); b += (S.take(k + NS + 1) - b) * fx
    return a + (b - a) * fy


# ---------------------------------------------------------------- static fields (once)
def _enlarge(a):
    """Bilinearly upscales a small noise field to the pattern size."""
    h, w = a.shape; x = np.linspace(0, w - 1.001, EN, dtype='f4'); y = np.linspace(0, h - 1.001, HEIGHT, dtype='f4'); j, i = x.astype(int), y.astype(int); fx, fy = x - j, (y - i)[:, None]
    s = a[i] + (a[i + 1] - a[i]) * fy
    return (s[:, j] + (s[:, j + 1] - s[:, j]) * fx).astype('f4')


_STILL = {}


def still_cat():
    if not _STILL:
        x, y = coord_grid(W, H, 675, 450); P = np.stack([x.ravel(), y.ravel()], 1); g = lambda Q, f, n, s: _enlarge(fbm(Q, f, n, s).reshape(x.shape))
        x2, y2 = coord_grid(W, H, 1350, 900); Q = np.stack([x2.ravel(), y2.ravel()], 1)
        _STILL.update(
            abrash=g(P * [.7, 16], 1.6, 3, 31), abrash2=g(P * [1.4, 34], 1.7, 3, 37),     # color bands along the weft
            fading=g(P, 2.1, 4, 8), stain=g(P, 9, 4, 3),
            ip=_enlarge(fbm(Q * [14, 170], 1., 2, 51).reshape(x2.shape)),                  # individual threads
            jiggle=_enlarge(fbm(Q, 85, 2, 57).reshape(x2.shape)))
    return _STILL


# ---------------------------------------------------------------- pattern
def form_of(p):
    kb = p['rug_shape']
    return float(np.exp(mix(math.log(16), math.log(2.0), kb))), float(mix(1.2, .98, kb)), float(mix(.66, .74, kb))


def _border_band(n, a, b):
    """Arc length of the outline by angle (0..1)."""
    th = np.linspace(0, 2 * pi, 4001); c, s = np.cos(th), np.sin(th); P = np.stack([np.sign(c) * np.abs(c) ** (2 / n) * a, np.sign(s) * np.abs(s) ** (2 / n) * b], 1)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return th, L / L[-1], P, L[-1]


def weave_design(kk, kb, n, a, b):
    """Linear color (`HEIGHT`, `EN`, 3), float32."""
    f = np.float32; kk_f32 = f(kk); d_ = still_cat()
    x = ((np.arange(EN, dtype='f4') + f(.5)) / f(EN) * f(W) - f(W / 2))[None]; y = (f(H / 2) - (np.arange(HEIGHT, dtype='f4') + f(.5)) / f(HEIGHT) * f(H))[:, None]
    ax, ay = f(.0105), f(.0085)                       # weave step; flattens in the last state
    k1 = f(min(kk * 1.6, 1))
    X = (np.floor(x / ax) + f(.5)) * ax * (1 - k1) + x * k1; Y = (np.floor(y / ay) + f(.5)) * ay * (1 - k1) + y * k1
    X = X + (1 - kk_f32) * d_['jiggle'] * f(.0022); Y = Y + (1 - kk_f32) * d_['jiggle'][::-1] * f(.0016)     # hand woven: lines are not perfectly straight
    sq = f(mix(1., a / b, kb))                        # in the last state the pattern is measured like a circle inside the ellipse
    lab = np.full((HEIGHT, EN), GROUND, np.uint8)

    # thin concentric rings on the ground: appear by thickening toward the end
    R = np.sqrt(X * X + (Y * sq) ** 2); wh = f(soft_step(.15, 1, kk))
    if wh > 0:
        for r0, w, c in RING: lab[np.abs(R - f(r0)) < f(w) * wh] = c

    # motifs
    for A, B, layers_spec in MOTIFS:
        cx, cy, hw, hh, ac = (float(v) for v in mix(A, B, kk)); ca, sa = f(cos(ac)), f(sin(ac)); rr = math.hypot(hw, hh) * 1.12 + .02
        s_ = float(sq); j0, j1 = np.searchsorted(x[0], (cx - rr, cx + rr)); i0, i1 = np.searchsorted(-y[:, 0], (-(cy + rr) / s_, -(cy - rr) / s_))
        dx = X[i0:i1, j0:j1] - f(cx); dy = Y[i0:i1, j0:j1] * sq - f(cy); U = dx * ca + dy * sa; V = dy * ca - dx * sa; L = lab[i0:i1, j0:j1]
        for b0, b1, scaled, filling, border in layers_spec:
            S = _blend_shapes(b0, b1, U / f(hw * scaled), V / f(hh * scaled), kk_f32)
            S *= f(min(hw, hh) * scaled)                  # to meters
            cz = f(min(.0085, min(hw, hh) * scaled * .22))
            L[S < cz] = border; L[S < 0] = filling

    # borders: depth from the edge and position along the perimeter
    d_vert = np.minimum(f(a) - np.abs(X), f(b) - np.abs(Y))
    wk = f(soft_step(0, .3, kb))
    if wk > 0:
        qx, qy = np.abs(X) / f(a), np.abs(Y) / f(b); rho = np.maximum((qx ** f(n) + qy ** f(n)) ** f(1 / n), f(1e-4))
        gx, gy = (qx / rho) ** f(n - 1) / f(a), (qy / rho) ** f(n - 1) / f(b)
        d = d_vert * (1 - wk) + (1 - rho) / np.maximum(np.sqrt(gx * gx + gy * gy), f(.7)) * wk
    else: d = d_vert
    # perimeter position: mitered corners in the kilim, arc length at the end
    P4 = f(4 * (a + b)); xx, yy = X + 0 * Y, Y + 0 * X
    side = (f(a) - np.abs(xx)) < (f(b) - np.abs(yy))
    s = np.where(side, np.where(xx > 0, yy, f(2 * b + 2 * a) - yy), np.where(yy > 0, f(b + a) - xx, f(3 * b + 3 * a) + xx))
    s = s / P4; s -= np.floor(s)
    if kb > 0:
        th, L01, _, _ = _border_band(n, a, b); qx, qy = np.abs(xx) / f(a), np.abs(yy) / f(b)
        t = np.arctan2(np.copysign(qy ** f(n / 2), yy), np.copysign(qx ** f(n / 2), xx)) % f(2 * pi)
        se = np.interp(t, th, L01).astype('f4'); delta = se - s; delta -= np.round(delta); s = s + delta * f(soft_step(0, .5, kb)); s -= np.floor(s)

    e = [f(v) for v in mix((.016, .040, .054, .146, .160, .190, .206), (.011, .019, .028, .078, .086, .096, .102), kk)]
    B = BORDER; lab[d < e[6]] = B['last']
    def stripe(i0, i1):
        m = (d >= i0) & (d < i1); return m, s[m], (d[m] - i0) / (i1 - i0)
    lab[d < e[0]] = B['stripe']
    # wolf's mouth: teeth
    m, ss, v = stripe(e[0], e[1]); t = np.abs((ss * 208) % 1 * 2 - 1); lab[m] = np.where(v > t * f(.9) + f(.05), B['outer'], B['outer_z'])
    lab[(d >= e[1]) & (d < e[2])] = B['inner']
    # main border: ram's horn and eye alternating  ->  leaf and diamond
    m, ss, v = stripe(e[2], e[3]); t = ss * 56; no = np.floor(t).astype(np.int32) % 2; u = ((t % 1) * 2 - 1) * f(1.12); v = 1 - v * 2; v *= f(1.1)
    drawn_out = np.full(len(ss), B['main_part'], np.uint8)
    for single, b0, b1, filling, inner in ((0, 'ram_horn', 'leaf', 'ram_horn', 'ram_inner'), (1, 'eye', 'lozenge', 'eye', 'eye_inner')):
        q = no == single; uq, vq = u[q], v[q]
        c = np.full(len(uq), B['main_part'], np.uint8); c[_blend_shapes(b0, b1, uq, vq, kk_f32) < 0] = B[filling]; c[_blend_shapes(b0, b1, uq * f(2.7), vq * f(2.7), kk_f32) < 0] = B[inner]; drawn_out[q] = c
    lab[m] = drawn_out
    lab[(d >= e[3]) & (d < e[4])] = B['between']
    # running water
    m, ss, v = stripe(e[4], e[5]); t = np.abs((ss * 116) % 1 * 2 - 1); lab[m] = np.where(np.abs(v - f(.18) - t * f(.64)) < f(.2), B['su'], B['filtered'])

    pal = PAL0 * (1 - kk_f32) + PAL1 * kk_f32; c = pal[lab]
    # root dye: tone differences band by band, fading, thread
    shadows = 1 + (1 - kk_f32) * (f(.17) * d_['abrash'] + f(.09) * d_['abrash2']) + f(.05) * d_['stain'] + (f(.16) - f(.08) * kk_f32) * d_['ip']
    # slits: small gaps at color boundaries
    split_mask = np.zeros_like(lab, bool); split_mask[:, 1:] = lab[:, 1:] != lab[:, :-1]; split_mask &= (np.sin(y * f(2 * pi / .021)) > f(-.2))
    shadows = shadows * (1 - f(.34) * (1 - kk_f32) * split_mask)
    c *= shadows[..., None]
    fading = f(1) * np.clip((d_['fading'] + f(.3) * d_['abrash'] - f(.15)) * f(1.7), 0, 1) * (f(.30) - f(.18) * kk_f32)
    greyscale = c @ np.array([.3, .55, .15], 'f4'); c += (greyscale[..., None] * (srgb('#d8c3a0') * 1.9).astype('f4') - c) * fading[..., None]
    return np.clip(c, 0, 1)


SRGB = enc(np.linspace(0, 1, 8192)).astype('f4')


def _picture(label, c):
    g = np.ones((HEIGHT, EN, 4), 'f4')
    g[..., :3] = SRGB.take((c * np.float32(8191)).astype(np.int32))          # tone curve from the table
    im = bpy.data.images.new(label, EN, HEIGHT, alpha=True); im.pixels.foreach_set(g[::-1].ravel()); im.pack(); return im


def _get_color(c, P):
    j = np.clip(((P[:, 0] / W + .5) * EN).astype(int), 0, EN - 1); i = np.clip(((.5 - P[:, 1] / H) * HEIGHT).astype(int), 0, HEIGHT - 1); return c[i, j]


def fur_material(label, rough=.75, velvet=.25):
    m = M(label); return m.adjust(paint_color=m.roughness_noise('paint_color').outputs['Color'], rough=rough, reflect=.12, velvet=velvet, velvet_p=.45).m


# ---------------------------------------------------------------- shape: height and edge
def height_at(q, kb, a, b):
    """Top face of the rug (local x, y). Barely exceeds 1 cm under the coffee table and slippers."""
    x, y = q[:, 0], q[:, 1]
    z = .0082 + .0022 * (noise_at(q, 3.1, 2) + .5 * noise_at(q, 6.3, 9) + .25 * noise_at(q, 12.8, 16)) + .0006 * noise_at(q, 17, 6)
    z += .016 * np.exp(-((x - .66 - .25 * y) / (.030 + .02 * soft_step(.5, -.5, y))) ** 2) * soft_step(-.25, .45, y) * (1 - .7 * kb)      # puffing
    z += .006 * np.exp(-((x + .8 - .1 * y) / .05) ** 2) * soft_step(.2, -.6, y) * (1 - .5 * kb)
    return z


def curled(q, kb, a, b):
    """Right front corner slightly lifted."""
    uz = np.hypot(q[:, 0] - a, q[:, 1] + b)
    return .042 * soft_step(.30, .0, uz) ** 1.6 * (1 - kb)


def wave(th, kb):
    """Slight waviness of the edge (meters, outward)."""
    t = np.stack([np.cos(th), np.sin(th)], 1)
    return (.011 * noise_at(t, 5.3, 71) + .0045 * noise_at(t, 14., 73) + .0016 * noise_at(t, 41., 75)) * (1 - .8 * kb)


def _to_surface(q, kb, a, b, n):
    """Current height of the local (x,y) point (rounded near the edge)."""
    rho = (np.abs(q[:, 0] / a) ** n + np.abs(q[:, 1] / b) ** n) ** (1 / n)
    return height_at(q, kb, a, b) * (1 - .45 * soft_step(.985, 1.0, rho)) + curled(q, kb, a, b)


# ---------------------------------------------------------------- pile, edge stitching, fringe
def pile(c, kk, kb, n, a, b, sm):
    """Short fuzz in the kilim, dense lying pile in the last state. Roots are fixed in the parameter square."""
    r = rs(11); m = int(230000 * min(FUR, 1.5)); uv = r.rand(m, 2) * 2 - 1; r1 = r.rand(m); r2 = r.rand(m, 2) - .5
    big = np.maximum(np.abs(uv).max(1), 1e-6); g = uv / big[:, None]
    scaled = (np.abs(g[:, 0]) ** n + np.abs(g[:, 1]) ** n) ** (-1 / n)
    # superellipse by angle: spreads evenly on a circle too
    q = uv * scaled[:, None] * [a, b] * .992
    z = _to_surface(q, kb, a, b, n)
    R = np.hypot(q[:, 0], q[:, 1] * mix(1, a / b, kb)); th = np.arctan2(q[:, 1], q[:, 0])
    direction = 1.9 * noise_at(q, 2.3, 61) + .9 * noise_at(q, 7., 63) + kk * np.where((R // .21) % 2 > 0, th + pi / 2, th - pi / 3) + r2[:, 0] * mix(.9, .45, kk)
    extent = mix(.0036, .0075, kk) * (.65 + .7 * r1); recline = mix(1.25, .82, kk) + .25 * r2[:, 1]      # deviation from vertical
    forward = np.stack([np.cos(direction) * np.sin(recline), np.sin(direction) * np.sin(recline), np.cos(recline)], 1)
    root = np.c_[q + CENTER, z - .0006]
    s = np.array([0, .55, 1.])[None, :, None]; P = root[:, None] + forward[:, None] * extent[:, None, None] * s
    P[:, 2, 2] -= .18 * extent * np.sin(recline)
    paint_color = _get_color(c, q) * (1 + (.10 + .12 * kk) * np.cos(direction - 2.2)[:, None] + .22 * r2[:, 1:])      # brightness by pile direction
    is_fur = (1 - kk) * (r1 > .965)                                  # a few stray fibers
    paint_color = paint_color * (1 + .5 * is_fur[:, None]); P[:, 1:, 2] += .003 * is_fur[:, None]
    thickness = mix(.00034, .00105, kk)
    strand('rug_pile', P, np.array([thickness, thickness * .85, thickness * .3]), sm, np.clip(paint_color, 0, 1))


def stitch(c, kk, kb, n, a, b, sm):
    """Binding around the edge: colored edge braid on the kilim, overlock at the end."""
    th, L01, _, extent = _border_band(n, a, b); m = 1500; r = rs(13); t = np.interp((np.arange(m) + .5) / m, L01, th)
    ct, st = np.cos(t), np.sin(t); B = np.stack([np.sign(ct) * np.abs(ct) ** (2 / n) * a, np.sign(st) * np.abs(st) ** (2 / n) * b], 1)
    T = unit_vec(np.roll(B, -1, 0) - np.roll(B, 1, 0)); N = np.stack([T[:, 1], -T[:, 0]], 1); B = B + N * wave(t, kb)[:, None]
    kv = curled(B, kb, a, b); upper = height_at(B, kb, a, b) * .6
    inner = np.array([-.0095, -.004, .0006, .0022, .0008]); yk = np.array([1.02, 1.22, 1.05, .55, .08]); ya = np.array([-.0035, -.001, .001, .002, .003])
    P = np.zeros((m, 5, 3))
    for k in range(5):
        P[:, k, :2] = B + N * inner[k] + T * (ya[k] + .0008 * r.rand(m))[:, None] + CENTER
        P[:, k, 2] = upper * yk[k] + kv + .0004
    cluster = (np.arange(m) // 25) % 4
    tint0 = np.array([srgb(h) for h in ('#7d2015', '#1c2440', '#8e2a1c', '#4a2c1c')])[cluster]
    tint = mix(tint0, srgb('#2a5276') + 0 * tint0, kk) * (1 + .5 * (r.rand(m, 1) - .5))
    strand('rug_stitch', P, np.array([.0016, .0022, .0023, .0021, .0012]) * mix(1., .9, kk), sm, tint)


def fringe(kk, kb, n, a, b, sm):
    """Knotted, twisted tassels on the short sides; they shorten and thin toward the end."""
    k = 1 - soft_step(0, .85, kb); L = .082 * k
    if L < .0015: return
    fine = min(1., L / .03); r = rs(3); m = 74; P12, P7 = [], []; C12, C7 = [], []
    base = mix(srgb('#d6c298'), srgb('#cfd2c8'), kk)
    for sg in (-1, 1):
        for i in range(m):
            y = (-.965 + 1.93 * (i + .5) / m) * b + r.normal(0, .0016)
            x0 = sg * (a * max(1 - abs(y / b) ** n, 0) ** (1 / n) - .004)
            scattered = r.rand() < .09                                   # disheveled tassel
            aci = r.normal(0, .13) + (r.choice([-1, 1]) * r.uniform(.35, .7) if scattered else 0)
            d = np.array([sg * cos(aci), sin(aci), 0]); side = np.array([-d[1], d[0], 0]); extent = L * r.uniform(.85, 1.15); knot = extent * r.uniform(.30, .38)
            kv = float(curled(np.array([[x0, y]]), kb, a, b)[0]); zt = float(height_at(np.array([[x0, y]]), kb, a, b)[0]) * .6 + kv
            O = np.array([x0, y, 0]) + [CENTER[0], CENTER[1], 0]; paint_color = base * r.uniform(.72, 1.1)
            z_floor = lambda s: .0030 + (zt - .0030) * (1 - soft_step(0, knot * 1.3, s))       # drops from the edge to the parquet
            # two-ply twist
            s = np.linspace(0, knot, 12); fz = r.uniform(0, 6)
            for coat in (0, pi):
                w = s / .0085 * 2 * pi + coat + fz; Q = O + d * s[:, None] + side * (.0021 * np.cos(w))[:, None]; Q[:, 2] = z_floor(s) + .0019 * np.sin(w)
                P12.append(Q); C12.append(paint_color)
            tip = O + d * knot
            # knot
            for j in range(3):
                w = np.linspace(0, 2 * pi * 1.35, 12) + j * 2.1; rr = .0034 + .0006 * j % 2
                Q = tip + d * (.0022 * (j - 1) + .0009 * np.sin(w * 2))[:, None] + side * (rr * np.cos(w))[:, None]; Q[:, 2] = z_floor(knot) + rr * .9 * np.sin(w)
                P12.append(Q); C12.append(paint_color * .9)
            # opened ends
            for j in range(11):
                s = np.linspace(0, 1, 12); l = (extent - knot) * r.uniform(.7, 1.12); ac = r.normal(0, .22 if not scattered else .5); curl_amt = r.normal(0, .006 if not scattered else .014)
                Q = tip + (d * cos(ac) + side * sin(ac)) * (l * s)[:, None] + side * (curl_amt * np.sin(s * pi * r.uniform(.6, 1.4)))[:, None]
                Q[:, 2] = .0016 + (z_floor(knot) - .0016) * (1 - s) ** 2 + max(r.normal(0, .003), 0) * s
                P12.append(Q); C12.append(paint_color * r.uniform(.85, 1.12))
    rad = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, .95, .8, .45]) * .00115 * fine
    strand('fringe', np.array(P12), rad, sm, np.clip(np.array(C12), 0, 1))


def rug(p):
    kk, kb = float(p['rug']), float(p['rug_shape']); n, a, b = form_of(p)
    th = np.linspace(0, 2 * pi, 721); r = np.concatenate([np.linspace(0, .965, 76), [.975, .984, .992, .997, 1.0, 1.0]])
    ct, st = np.round(np.cos(th), 9), np.round(np.sin(th), 9); S = np.stack([np.sign(ct) * np.abs(ct) ** (2 / n), np.sign(st) * np.abs(st) ** (2 / n)], 1)
    P = r[:, None, None] * S[None] * [a, b]; q = P.reshape(-1, 2)
    z = (height_at(q, kb, a, b)).reshape(P.shape[:2]); kv = curled(q, kb, a, b).reshape(P.shape[:2])
    z[-4] *= .96; z[-3] *= .85; z[-2] *= .62; z[-1] = .0004
    nrm = unit_vec(np.stack([np.sign(S[:, 0]) * np.abs(S[:, 0]) ** (n - 1) / a, np.sign(S[:, 1]) * np.abs(S[:, 1]) ** (n - 1) / b], 1))
    Pd = P + (r ** 8)[:, None, None] * (nrm * wave(th, kb)[:, None])[None]
    V = np.dstack([Pd + CENTER, z + kv])

    c = weave_design(kk, kb, n, a, b)
    sm = M('rug'); uv = sm.uv(); t = sm.tex(_picture('flatweave', c), uv, uz='EXTEND'); u = sm.d('SeparateXYZ', {'Vector': sm.scaled(uv, (W, H, 1))})
    near = sm.near(); g = sm.noise_at(near, 140., 3, .6); g2 = sm.noise_at(near, 34., 3, .6)
    # weave: horizontal cord ridges and loop knots along the ridge (kilim); only grain in the pile state
    vy = sm.mat('MULTIPLY_ADD', g2, 9., sm.mat('MULTIPLY', u.outputs[1], 2 * pi / .0085)); backrest = sm.mat('ABSOLUTE', sm.mat('SINE', sm.mat('MULTIPLY', vy, .5)))
    nth = sm.mat('FLOOR', sm.mat('MULTIPLY', vy, 1 / (2 * pi)))
    vx = sm.mat('MULTIPLY_ADD', nth, 2.4, sm.mat('MULTIPLY', u.outputs[0], 2 * pi / .0125)); loop_mat = sm.mat('ABSOLUTE', sm.mat('SINE', sm.mat('MULTIPLY', vx, .5)))
    texel_map = sm.mat('MULTIPLY', backrest, sm.mat('MULTIPLY_ADD', loop_mat, .5, .5))
    h = sm.mat('ADD', sm.mat('MULTIPLY', texel_map, 1. - .85 * kk), sm.mat('MULTIPLY', g, .5))
    paint_color = sm.blend(sm.mat('MULTIPLY', sm.mat('SUBTRACT', 1., texel_map), .32 * (1 - kk)), t.outputs[0], (0., 0., 0.))
    sm.adjust(paint_color=paint_color, rough=.93, velvet=.18 + .2 * kk, velvet_p=.45, reflect=.07, normal=sm.bump(h, .85, .0030))
    surface('rug', V, sm.m, P / [W, H] + .5, reverse=False)

    tm = fur_material('rug_fuzz')
    pile(c, kk, kb, n, a, b, tm); stitch(c, kk, kb, n, a, b, tm); fringe(kk, kb, n, a, b, tm)
