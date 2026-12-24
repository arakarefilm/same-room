"""SAME ROOM: velvet wing chair (first state) → low bouclé armchair (last state) and the knit blanket on its arm.

Each part is a parametric grid changing continuously with `p['armchair']`; the topology is fixed. Textures, creases and wear
are tied to the part's position in its end states (`'ref'`: first state, `'ref2'`: last state): they do not slide over the
fabric while the chair changes shape.
Chair axes: x right, y back (front is -y), z up.
"""
from kit import *
from wood import wood

DEPTH = .8
FRONT = -.395                      # y of the arm fronts
RECLINED = .158                    # backward lean of the back
_S = {}                         # fields independent of the parameter, computed once


def stash(label, f):
    if label not in _S: _S[label] = f()
    return _S[label]


def dimensions(kk):
    return dict(W=float(mix(.84, .9, kk)), arm=float(mix(.155, .115, kk)), hk=float(mix(.5, .47, kk)), ht=float(mix(1.1, .84, kk)), hs=float(mix(.45, .43, kk)))


# ---------------------------------------------------------------- grid helpers
def normal(P, wrap=False):
    """Unit normals of the grid. `wrap`: the second axis is a closed ring."""
    if wrap: b = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    else: b = np.gradient(P, axis=1)
    return unit_vec(np.cross(np.gradient(P, axis=0), b))


def sample_frame(P, i, j):
    """Reads from the grid with a fractional index (i, j); j wraps."""
    i = np.clip(np.asarray(i, float), 0, P.shape[0] - 1.0001); j = np.asarray(j, float) % P.shape[1]; a, b = np.floor(i).astype(int), np.floor(j).astype(int); u, v = (i - a)[:, None], (j - b)[:, None]; b2 = (b + 1) % P.shape[1]
    return (P[a, b] * (1 - v) + P[a, b2] * v) * (1 - u) + (P[a + 1, b] * (1 - v) + P[a + 1, b2] * v) * u


def texel_map(label, P, m, ref, wrap=False, reverse=False, asin=None, es=None, ref2=None):
    """Puts the grid in place on the chair. `ref`: coordinate stuck to the fabric, `asin`: wear 0..1, `es`: indices of the vertices to weld."""
    M_, N = P.shape[:2]; i = np.arange(M_ * N).reshape(M_, N)
    if es is not None: i = es[i]
    if wrap: i = np.c_[i, i[:, :1]]
    F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return weave_verts(label, P.reshape(-1, 3), F[:, ::-1] if reverse else F, m, ref.reshape(-1, 3), None if asin is None else asin.ravel(), ref2=ref2)


def weave_verts(label, V, F, m, ref=None, asin=None, paint_color=None, ref2=None):
    roughness_noise = {} if asin is None else {'asin': asin}
    o = net(label, V, F, m, R=CHAIR['R'], near=CHAIR['near'], roughness_noise=roughness_noise)
    for a, r in (('ref', ref), ('ref2', ref if ref2 is None else ref2)):
        if r is not None: o.data.attributes.new(a, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.ascontiguousarray(r, 'f4').ravel())
    if paint_color is not None: o.data.attributes.new('paint_color', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[paint_color, np.ones(len(paint_color))].astype('f4').ravel())
    return o


def welt(P, n, r, m, closed=False, sink=.35, segments=10, seed=0):
    """Fabric piping that follows the surface. n: surface normal."""
    P = P + n * (r * sink)
    T = unit_vec(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit_vec(np.gradient(P, axis=0))
    n = unit_vec(n - T * (n * T).sum(1, keepdims=True)); b = np.cross(T, n); a = np.linspace(0, 2 * pi, segments, endpoint=False)
    Q = P[:, None] + r * (np.cos(a)[None, :, None] * n[:, None] + np.sin(a)[None, :, None] * b[:, None])
    s = np.arange(len(P)) * .004 + seed; ref = np.stack(np.broadcast_arrays(s[:, None], np.cos(a)[None] * .005, np.sin(a)[None] * .005 + seed), -1)
    if closed: Q = np.concatenate([Q, Q[:1]]); ref = np.concatenate([ref, ref[:1]])
    texel_map('welt', Q, m, ref, wrap=True, reverse=True, asin=np.full(Q.shape[:2], .35))


def resample_even(P, n, closed=False):
    """Splits a many-point curve into n equally spaced points."""
    Q = np.concatenate([P, P[:1]]) if closed else P; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); s = np.linspace(0, L[-1], n, endpoint=not closed)
    return np.stack([np.interp(s, L, Q[:, e]) for e in range(Q.shape[1])], 1)


def domes(label, C, n, r, h, m, ref=None):
    """Small domes sitting on the surface (buttons, nails)."""
    f = np.linspace(0, pi / 2, 6); a = np.linspace(0, 2 * pi, 14, endpoint=False); n = unit_vec(n); u = unit_vec(np.cross(n, [0.03, 0.02, 1.])); v = np.cross(n, u)
    ra = np.r_[np.cos(f[:-1]), .02]; yu = np.sin(f); k = len(C); r = np.broadcast_to(r, (k,)); h = np.broadcast_to(h, (k,))
    Q = C[:, None, None] + (r[:, None, None] * ra[None, :, None])[..., None] * (np.cos(a)[None, None, :, None] * u[:, None, None] + np.sin(a)[None, None, :, None] * v[:, None, None]) + (h[:, None] * yu[None])[:, :, None, None] * n[:, None, None]
    q, w = len(ra), len(a); i = np.arange(k * q * w).reshape(k, q, w); i = np.concatenate([i, i[:, :, :1]], 2)
    F = np.stack([i[:, :-1, :-1], i[:, :-1, 1:], i[:, 1:, 1:], i[:, 1:, :-1]], -1).reshape(-1, 4)
    rf = None if ref is None else np.broadcast_to(ref[:, None, None], Q.shape) + np.stack(np.broadcast_arrays(ra[:, None] * np.cos(a), ra[:, None] * np.sin(a), yu[:, None]), -1)[None] * .012
    weave_verts(label, Q.reshape(-1, 3), F, m, rf, np.full(Q.size // 3, .15))


# ---------------------------------------------------------------- fabric: velvet → bouclé
def upholstery(kr):
    s = M('upholstery'); ref = s.roughness_noise('ref').outputs['Vector']; ref2 = s.roughness_noise('ref2').outputs['Vector']; asin = s.roughness_noise('asin').outputs['Fac']
    # velvet: pile marks smoothed by hand, fine pile grain
    iz = s.noise_at(s.scaled(ref, (1., 1., .5)), 7., 4, .55, .35); iz = s.between(iz, .36, .64); fine = s.noise_at(s.scaled(ref, (1., 1., .35)), 620., 2, .6); tone = s.noise_at(ref, 3.2, 3, .5)
    wear_mix = s.between(s.mat('ADD', asin, s.mat('MULTIPLY', s.mat('SUBTRACT', s.noise_at(ref, 34., 4, .65), .5), .7)), .35, .95)
    dim_mix = s.d('LayerWeight', {'Blend': .42}).outputs['Facing']
    g = srgb('#182f22'); f = s.mat('MULTIPLY_ADD', iz, .62, s.mat('MULTIPLY', tone, .4)); f = s.mat('ADD', f, s.mat('MULTIPLY', s.mat('SUBTRACT', fine, .5), .7))
    paper_tone = s.blend(f, g * .30, g * 1.45); paper_tone = s.blend(s.mat('MULTIPLY', dim_mix, .55), paper_tone, g * 2.8 + .008); paper_tone = s.blend(s.mat('MULTIPLY', wear_mix, .30), paper_tone, srgb('#4d6549'))
    # bouclé: irregular loops, heathered yarn
    shift = s.d('VectorMath', {0: ref2, 1: s.d('VectorMath', {0: s.d('TexNoise', {'Vector': ref2, 'Scale': 210., 'Detail': 2.}).outputs['Color'], 'Scale': .0045}, operation='SCALE').outputs[0]}, operation='ADD').outputs[0]
    v = s.d('TexVoronoi', {'Vector': shift, 'Scale': 290.}, feature='SMOOTH_F1'); loop_mat = s.between(v.outputs['Distance'], .05, .75, 1, 0); t = srgb('#8c3b22')
    grizzle = s.d('SeparateColor', {0: v.outputs['Color']}).outputs[0]; bend = s.blend(s.mat('MULTIPLY_ADD', grizzle, .55, s.mat('MULTIPLY', tone, .45)), t * .68, t * 1.36); bend = s.blend(s.mat('MULTIPLY', s.mat('SUBTRACT', 1., loop_mat), .75), bend, t * .22)
    paint_color = s.blend(float(kr), paper_tone, bend); rise = s.mat('ADD', s.mat('MULTIPLY', fine, .28 * (1 - float(kr))), s.mat('MULTIPLY', loop_mat, 1.6 * float(kr)))
    pile = s.mat('MULTIPLY_ADD', iz, .55 * (1 - float(kr)), float(mix(.16, .2, kr))); pile = s.mat('MULTIPLY', pile, s.mat('SUBTRACT', 1., s.mat('MULTIPLY', wear_mix, .5)))
    return s.adjust(paint_color=paint_color, rough=.88, reflect=.12, velvet=pile, velvet_p=float(mix(.3, .5, kr)), velvet_r=mix((.50, .80, .60), (1., .74, .58), kr), normal=s.bump(rise, .75, .0011)).m


# ---------------------------------------------------------------- arm
def _section0():
    """Wing chair arm: outward roll, neck, side flaring downward. (outward X, Z from the base), starts at top center, goes down the inside."""
    c = np.array([.018, .43]); r = .07; inner = [c + r * np.array([cos(q), sin(q)]) for q in np.radians(np.arange(90, 196, 8))]; outer = [c + r * np.array([cos(q), sin(q)]) for q in np.radians(np.arange(-52, 90, 8))]
    P = np.array(inner + [(-.0665, .35), (-.0765, .27), (-.0775, .15), (-.0765, .03), (-.066, .0), (-.01, 0), (.043, 0), (.056, .012), (.053, .1), (.045, .2), (.042, .29), (.047, .345)] + outer)
    return P


def _section1():
    a, h, r = .0575, .47, .020; P = [(0, h)]
    for cx, cz, q0 in ((-a + r, h - r, 90), (-a + r, r, 180), (a - r, r, 270), (a - r, h - r, 0)): P += [(cx + r * cos(q), cz + r * sin(q)) for q in np.radians(np.linspace(q0, q0 + 90, 9))]
    return np.array(P)


def _even(P, n):
    """Smooths the closed section; divides the two halves from top center to bottom center evenly and separately."""
    Q = resample_even(P, 1200, True); k = np.exp(-(np.arange(-14, 15) / 6.) ** 2); k /= k.sum()
    Q = np.stack([np.convolve(np.r_[Q[-14:, e], Q[:, e], Q[:14, e]], k, 'valid') for e in range(2)], 1)
    lower = np.argmin(np.abs(Q[300:900, 0] - 0.) + 10 * Q[300:900, 1]) + 300; h = n // 2
    return np.concatenate([resample_even(Q[:lower + 1], h + 1)[:-1], resample_even(np.concatenate([Q[lower:], Q[:1]]), h + 1)[:-1]])


KN = 360
def cross_section(kk):
    """Front view section of the arm (`KN` points), its outward normal and spine."""
    A, B = stash('cross_section', lambda: (_even(_section0(), KN), _even(_section1(), KN))); O = A * (1 - kk) + B * kk; T = unit_vec(np.roll(O, -1, 0) - np.roll(O, 1, 0)); n = np.stack([T[:, 1], -T[:, 0]], 1)
    n = -n if (n[0] @ np.array([0, 1.])) < 0 else n
    r = mix(.07, .05, kk); cx = mix(.018, 0, kk); h = mix(.5, .47, kk); z = np.clip(O[:, 1], r, h - r); w = soft_step(.27, .42, z) * (1 - kk); return O, n, np.stack([cx * w + (-.012) * (1 - kk) * (1 - w), z], 1)


def _arm_surface(kk):
    O, n, S = cross_section(kk); re = float(mix(.014, .009, kk)); L = [];
    for q in np.linspace(0, 1, 23) ** .8: L.append((S + (O - n * re - S) * q, FRONT - .007 * (1 - q ** 3)))
    for f in np.linspace(0, pi / 2, 7)[1:]: L.append((O - n * re * (1 - sin(f)), FRONT + re * (1 - cos(f))))
    for y in np.r_[np.linspace(FRONT + re, .06, 118)[1:], np.linspace(.06, .34, 24)[1:]]: L.append((O, y))
    X = np.stack([q for q, _ in L]); Y = np.array([y for _, y in L])[:, None] * np.ones(KN)
    return np.dstack([X[..., 0], Y, X[..., 1] + .14])


def arm(kk, m, brass):
    o = dimensions(kk); P0 = _arm_surface(kk); ref, ref2 = stash('arm_ref', lambda: (_arm_surface(0.), _arm_surface(1.))); n0 = normal(P0, True); n0 = n0 if n0[70, 0, 2] > 0 else -n0; cx = (o['W'] - o['arm']) / 2
    for sg in (-1, 1):
        def field():
            r = ref.reshape(-1, 3); y, z = r[:, 1], r[:, 2]; b = fbm(r * [1, 1, 1.2], 7, 4, 5 + sg); kr = np.exp(-(fbm(r * [1.4, .7, 1.4], 6, 3, 40 + sg) / .06) ** 2); on = soft_step(FRONT + .004, FRONT + .05, y)
            ice = noise_at(np.c_[y * 0, r[:, 0] * 45, z * 45], 1., 8) * np.exp(-np.abs(y - FRONT - .012) / .016) * .0011      # stitch gathering at the base of the piping
            d = .0026 * b * (.35 + .65 * on) - .0016 * kr * on + ice; upper = soft_step(.54, .6, z) * soft_step(FRONT - .02, FRONT + .02, y) * soft_step(.12, -.12, y); return d.reshape(ref.shape[:2]), np.clip(upper * .75 + .5 * np.exp(-((z - .6) / .03) ** 2) * (y < FRONT + .02), 0, 1).reshape(ref.shape[:2])
        d, wear_mix = stash(f'arm{sg}', field); P = P0 + n0 * (d * (1 - .45 * kk))[..., None]; P[..., 2] -= .006 * (1 - kk) * np.exp(-((P[..., 1] + .1) / .13) ** 2) * soft_step(.45, .6, P[..., 2])
        Q = P * [sg, 1, 1] + [sg * cx, 0, 0]; texel_map('arm', Q, m, ref + [sg * 3., 0, 0], wrap=True, reverse=sg > 0, asin=wear_mix, ref2=ref2 + [sg * 3., 0, 0])
        nn = normal(Q, True); nn = nn * np.sign(nn[70, 0, 2]); row = 25.; j = np.linspace(0, KN, 520, endpoint=False); C, N_ = sample_frame(Q, np.full(520, row), j), unit_vec(sample_frame(nn, np.full(520, row), j)); welt(C, N_, float(mix(.0042, .0032, kk)), m, True, .55, seed=2 + sg)
        # upholstery nails: one row inside the piping; they shrink into the fabric during the transition
        q = 1 - float(soft_step(.0, .72, kk)); j = np.linspace(0, KN, 87, endpoint=False) + 1 + rs(5 + sg).uniform(-.45, .45, 87); C, N_ = sample_frame(Q, np.full(87, 18.6), j), unit_vec(sample_frame(nn, np.full(87, 18.6), j))
        if q > .01: domes('stud', C + N_ * (-.0004 - .0035 * (1 - q)), N_, .0056 * (.55 + .45 * q), .0036, brass)


# ---------------------------------------------------------------- back and wings: a single shell
SB, SK, SV = 160, 48, 330       # half back, one wing, height
DX, DZ, Z0 = .094, .112, .752     # button spacing and center (in the first state)


def _shell(kk):
    """Mid surface and half thickness: (`Nv`, `Ns`, 3), (`Nv`, `Ns`), inner normal. A wing is the end of the back plane curled forward."""
    o = dimensions(kk); ht = o['ht']; v = np.linspace(0, 1, SV); v = np.where(v < .1, v * 1.8, .18 + (v - .1) / .9 * .82); v = v - .12 * np.clip(v - .82, 0, 1) * (1 - v) / .18 * 2
    t = np.linspace(0, 1, SK + 1)[1:]; t = 1 - (1 - t) ** 1.9; A0 = float(mix(.40, .36, kk)); zn = .28 + v * (ht - .28); z0 = .28 + v * .82
    L0 = np.interp(z0, [.28, .56, .60, .64, .67, .70, .74, .80, .87, .94, 1.0, 1.05, 1.08, 1.1], [.45, .45, .42, .355, .30, .268, .25, .25, .268, .276, .262, .226, .19, .16]); q = np.exp(-(np.arange(-9, 10) / 4.) ** 2); q /= q.sum(); L0 = np.convolve(np.pad(L0, 9, 'edge'), q, 'valid')
    Lu = mix(L0 - .076, .04, 1 - (1 - kk) ** 1.35)[:, None]; a = np.concatenate([np.broadcast_to(np.linspace(0, 1, SB) * A0, (SV, SB)), A0 + t * Lu], 1)
    aci = radians(1) * (90 - 12 * np.exp(-((z0 - .9) / .16) ** 2)) * (1 - kk ** 1.8); psi = aci[:, None] * soft_step(.28, .40, a / A0 * .40); da = np.diff(a, axis=1); c = (psi[:, 1:] + psi[:, :-1]) / 2
    x = np.c_[np.zeros(SV), np.cumsum(np.cos(c) * da, 1)]; f = np.c_[np.zeros(SV), np.cumsum(np.sin(c) * da, 1)]; u = np.clip((a - A0) / Lu, 0, 1)
    if kk > 0: x = x * (mix(stash('tip0', lambda: _shell(0.)[0][:, -1:, 0]), .40, kk) / x[:, -1:])        # the chair does not widen as the wing opens
    upper = ht - (1 - kk) * (.045 * np.clip(a / A0, 0, 1) ** 2.2 + .035 * u ** 2 + .05 * u ** 6) - kk * .004 * np.clip(a / .4, 0, 1) ** 2; z = .28 + v[:, None] * (upper - .28)
    T = mix(mix(.070, .031, soft_step(.62, 1.02, a / A0)), .075, kk); r = float(mix(.034, .036, kk)); e = float(mix(2., 3.2, kk)); falloff = lambda d, r: (1 - (1 - np.clip(d / r, 0, 1)) ** e) ** (1 / e)
    h = T * falloff(a[:, -1:] - a, r) * falloff(upper - z, float(mix(.05, .036, kk)))
    y = .30 + RECLINED * (z - .30) - f; C = np.dstack([x, y, z]); n = np.dstack([-np.sin(psi), -np.cos(psi), np.zeros_like(psi)])
    return C, h, n, a / A0, zn


def _loop_ring(X, sx):
    """Builds the closed ring from the right half: inner face (left to right), outer face (right to left)."""
    inner, outer = X; ay = lambda q: q * ([-1, 1, 1] if sx else 1) if q.ndim == 3 else q
    return np.concatenate([ay(inner[:, :0:-1]), inner, outer[:, -2::-1], ay(outer[:, 1:-1])], 1)


def quilting(x, z):
    """Diamond tufting height (0..1 puffed) and button dimple. x: arc length, z: height in the first state."""
    X, Z = x / DX, (z - Z0) / DZ; g = lambda t: np.clip(4 * t * (1 - t), 0, 1); fr = lambda t: t - np.floor(t); us = .62
    A, B = fr((X + Z) / 2), fr((X - Z) / 2); A, B = A ** 1.08, 1 - (1 - B) ** 1.08; p = np.sqrt(g(A) * g(B) + .004) - .06; p = p ** (2 * us)
    uz = lambda t, d: (g(t) + .004) ** (1 - (1 - us) * soft_step(0, .5, d))                                          # edge pleat: drops straight from the button to the edge
    upper = uz(fr(X / 2), Z - 2); side = uz(fr((Z - 1) / 2), np.abs(X) - 3); p = np.where(np.abs(X) > 3, np.where(Z > 2, np.minimum(side, upper), side), np.where(Z > 2, upper, p))
    d = np.full(x.shape, 9.); th = np.zeros(x.shape)
    for i, j in BUTTON: r = np.hypot(x - i * DX, z - Z0 - j * DZ); y = r < d; d = np.where(y, r, d); th = np.where(y, np.arctan2(z - Z0 - j * DZ, x - i * DX), th)
    return p, d, th


BUTTON = [(i, j) for i in range(-3, 4) for j in range(-3, 3) if (i + j) % 2 == 0]


def _back_ref():
    """Unrolled (flat) form of the shell: arc length, thickness, height."""
    L = []
    for kk in (0., 1.):
        C, h, n, u, zn = _shell(kk); a = np.cumsum(np.linalg.norm(np.diff(C[..., :2], axis=1, prepend=C[:, :1, :2]), axis=2), 1); L += [_loop_ring((np.dstack([a, -h, C[..., 2]]), np.dstack([a, h, C[..., 2]])), True)]
        if kk == 0: u0, z0 = u, zn
    return u0, z0, L[0], L[1]


def backrest(kk, m):
    C, h, n, u, zn = _shell(kk); ur, zr, ref, ref2 = stash('back_ref_key', _back_ref); P = _loop_ring((C + n * h[..., None], C - n * h[..., None]), True); Ns = SB + SK
    nn = normal(P, True); nn = nn * np.sign(-nn[120, Ns - 1, 1])
    def field():
        z0 = .28 + (zr - .28); u_ = np.concatenate([-ur[:, :0:-1], ur], 1); x0 = u_ * .40; z0 = z0[:, None] * np.ones(x0.shape); p, d, th = quilting(x0, z0)
        s = soft_step(.335, .285, np.abs(x0)) * soft_step(1.075, 1.0, z0); pit = np.exp(-(d / .021) ** 1.5); isin = (.5 + .5 * np.cos(th * 9 + 2 * noise_at(np.c_[x0.ravel(), z0.ravel()] * 9).reshape(x0.shape))) * np.exp(-((d - .02) / .014) ** 2)
        r = ref.reshape(-1, 3); g = fbm(r, 7, 4, 9).reshape(ref.shape[:2]); kr = np.exp(-(fbm(r * [1.5, 1, .8], 5, 3, 60) / .05) ** 2).reshape(ref.shape[:2])
        T = np.zeros(ref.shape[:2]); T[:, :x0.shape[1]] = s * (.046 * p * soft_step(.002, .042, d) - .013 * pit - .003 * isin * (1 - pit)) - .008 * s
        corner = np.zeros_like(T); corner[:, :x0.shape[1]] = np.exp(-((np.abs(x0) - .336) / .007) ** 2)           # seam between back and wing
        fill_ch = np.zeros_like(T); fill_ch[:, :x0.shape[1]] = np.clip(1 - (x0 / .36) ** 2, 0, 1) * np.clip(np.sin(pi * np.clip((z0 - .38) / .7, 0, 1)), 0, 1) ** .7
        wear_mix = np.zeros_like(T); wear_mix[:, :x0.shape[1]] = .55 * np.clip(p, 0, 1) ** 3 * s * soft_step(.9, .98, z0) + .45 * soft_step(.37, .399, np.abs(x0))
        return T, g, kr, corner, fill_ch, wear_mix
    T, g, kr, corner, fill_ch, wear_mix = stash('backrest', field); kw = 1 - kk; extra = kw ** 1.1 * T + .0024 * g - .0007 * kk * kr - .007 * kw * corner + .016 * kk * fill_ch; last = soft_step(0, .012, np.concatenate([h[:, :0:-1], h, h[:, -2::-1], h[:, 1:-1]], 1)); P = P + nn * (extra * (.3 + .7 * last))[..., None]
    N = P.shape[1]; es = np.arange(SV * N); j = np.arange(1, Ns - 1); us = (SV - 1) * N; inner = lambda s: Ns - 1 + s                 # inner and outer faces weld on the top row
    outer = np.arange(2 * Ns - 1, N); k = outer - (2 * Ns - 2); s_ = np.where(k < Ns, Ns - 1 - k, 0); s_ = Ns - 1 - k; es[us + outer] = us + Ns - 1 + s_; texel_map('backrest', P, m, ref + [0, 5, 0], wrap=True, asin=wear_mix, es=es, reverse=True, ref2=ref2 + [0, 5, 0])
    nn = normal(P, True); nn = nn * np.sign(-nn[120, Ns - 1, 1])
    # buttons
    i = np.array([[np.interp(.28 + (Z0 + j * DZ - .28) / .82 * (dimensions(kk)['ht'] - .28), zn, np.arange(SV)), Ns - 1 + i_ * DX / .40 * (SB - 1)] for i_, j in BUTTON]); C_, N_ = sample_frame(P, i[:, 0], i[:, 1]), unit_vec(sample_frame(nn, i[:, 0], i[:, 1]) + [0, -.8, .1]); domes('button', C_ + N_ * (.0050 * kw - .0085 * kk), N_, 0.0145 * (.6 + .4 * kw), .0085, m, C_ * 0 + np.arange(len(C_))[:, None])
    # two pipings running from the front of the wing to the top: at the edge of the inner face and of the outer face
    sat = SV - 9.; tip = 2 * Ns - 2; ke = float(mix(7, 24, kk)); q = np.linspace(0, pi / 2, 14)[1:-1]
    I = np.r_[np.linspace(75, sat - 14, 150), sat - 14 + 14 * np.sin(q)]; J = np.r_[np.full(150, ke), ke + 14 * (1 - np.cos(q))]; I, J = np.r_[I, np.full(330, sat), I[::-1]], np.r_[J, np.linspace(ke + 14, tip - ke - 14, 330), tip - J[::-1]]
    for face, u_coord in ((0, J), (1, 2 * tip - J)): welt(sample_frame(P, I, u_coord), unit_vec(sample_frame(nn, I, u_coord)), float(mix(.0040, .0030, kk)), m, False, .4, seed=6 + face)


# ---------------------------------------------------------------- cushion
MN = 620
def _cushion(kk):
    """Rings around the plan outline: top face (center to seam), band, bottom face."""
    o = dimensions(kk); a = (o['W'] - 2 * o['arm']) / 2 + .003; b = .335; r = float(mix(.05, .034, kk)); hs = o['hs']; ku = []
    for cx, cy, q0 in ((a - r, -b + r, -90), (a - r, b - r, 0), (-a + r, b - r, 90), (-a + r, -b + r, 180)): ku += [(cx + r * cos(q), cy + r * sin(q)) for q in np.radians(np.linspace(q0, q0 + 90, 12))]
    Q = resample_even(np.array([(0, -b)] + ku), 4000, True); s = np.linspace(0, 1, 4001); w = np.interp(s, [0, .22, .30, .70, .78, 1], [3.2, 3.2, 1, 1, 3.2, 3.2]); k = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)]; k /= k[-1]; j = np.interp(np.linspace(0, 1, MN, endpoint=False), k, s) * 4000
    Q = np.stack([np.interp(j, np.arange(4001), np.r_[Q[:, e], Q[:1, e]]) for e in (0, 1)], 1); n2 = unit_vec(np.stack([(np.roll(Q, -1, 0) - np.roll(Q, 1, 0))[:, 1], -(np.roll(Q, -1, 0) - np.roll(Q, 1, 0))[:, 0]], 1))
    zs = hs - .036; hb = .100; pu = lambda X: (np.clip(1 - np.abs(X[:, 0] / a) ** 2.4, 0, 1) * np.clip(1 - np.abs(X[:, 1] / b) ** 2.4, 0, 1)); S = []
    pit = lambda X: .013 * np.exp(-(X[:, 0] ** 2 / .035 + (X[:, 1] + .02) ** 2 / .03)); X0 = np.array([[0, -.02]]); C = (.036 + pit(X0)[0]) / pu(X0)[0] ** .42
    for l in 1 - (1 - np.linspace(.0, 1, 100)) ** 1.8: X = Q * max(l, .004); S.append(np.c_[X, zs + C * pu(X) ** .42 - pit(X)])
    padding = .012 + .008 * (1 - kk)
    for t in np.linspace(0, 1, 34)[1:]: S.append(np.c_[Q + n2 * (padding * np.sin(pi * t) ** .8)[..., None], np.full(MN, zs - hb * t)])
    for l in np.linspace(1, .6, 9)[1:]: X = Q * l; S.append(np.c_[X, np.full(MN, zs - hb - .02 * (1 - l) ** .5)])
    P = np.stack(S); P[..., 1] -= .05; return P


def seat_cushion(kk, m):
    P = _cushion(kk); ref, ref2 = stash('cushion_ref', lambda: (_cushion(0.), _cushion(1.))); nn = normal(P, True); nn = nn * np.sign(nn[20, 0, 2])
    def field():
        r = ref.reshape(-1, 3); sh = ref.shape[:2]; x, y, z = r.T; sat = np.repeat(np.arange(sh[0]), sh[1]); upright = lambda k: np.linalg.norm(ref - ref[k][None], axis=-1).ravel(); d1, d2 = upright(99), upright(132)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ref[99], axis=0), axis=1))]); L = np.tile(L, sh[0]); bz = lambda s: fbm(np.c_[x, y] * 40, 1., 2, s)
        ice = .0019 * (bz(3) * np.exp(-d1 / .013) + bz(4) * np.exp(-d2 / .013)) * soft_step(0, .004, np.minimum(d1, d2)); b = fbm(r * [1, 1, 1.4], 5.5, 4, 3); kr = np.exp(-(fbm(r * [.8, 1.5, 1.2], 4, 2, 53) / .11) ** 2); kv = 0
        for sx in (-1, 1):                  # pull creases at the front corners
            kx, ky = sx * .245, -.372; rr = np.hypot(x - kx, y - ky); th = np.arctan2(y - ky, x - kx); kv = kv + .0030 * np.sin(th * 11 + 1.4 * b + sx) * np.exp(-((rr - .05) / .035) ** 2) * (sat < 99); bk = (sat >= 99); kv = kv + .0024 * bk * np.sin((L if sx > 0 else L + .01) * 2 * pi / .031 + 1.7 * b) * np.exp(-(rr / .05) ** 2)
        seated = np.exp(-(x ** 2 / .05 + (y + .1) ** 2 / .05)) * (sat < 99); d = .0042 * b * (1 - .75 * seated) - .0013 * kr * (1 - .5 * seated) + ice + kv; d = d - .003 * bk * fbm(r * [9, 9, 4], 1., 3, 71)
        wear_mix = np.clip(.85 * np.exp(-d1 / .022) * soft_step(-.3, -.36, y) + .30 * seated + .25 * np.exp(-d2 / .01), 0, 1); return d.reshape(sh), wear_mix.reshape(sh)
    d, wear_mix = stash('seat_cushion', field); P = P + nn * (d * (1 - .4 * kk))[..., None]; texel_map('seat_cushion', P, m, ref + [0, -4, 0], wrap=True, asin=wear_mix, ref2=ref2 + [0, -4, 0]); nn = normal(P, True); nn = nn * np.sign(nn[20, 0, 2])
    for k in (99, 132): outer = unit_vec(nn[k] + unit_vec((P[k] - P[k].mean(0)) * [1, 1, 0]) * .9); welt(P[k], outer, float(mix(.0050, .0036, kk)), m, True, .45, seed=9 + k * .1)


def base(kk, m):
    o = dimensions(kk); build_ = lambda W: rounded_box(W - .10, DEPTH - .09, .165, .016, 70); V, n, F, _ = build_(o['W']); r = stash('base_ref', lambda: build_(.84)[0]); r2 = stash('base_ref2', lambda: build_(.9)[0]); d = stash('base', lambda: .003 * fbm(r, 6, 4, 0) - .0014 * np.exp(-(fbm(r * [1.6, 1, .5], 7, 3, 5) / .06) ** 2) + .006 * np.cos(np.clip(r[:, 2] / .0825, -1, 1) * pi / 2))
    weave_verts('base', V + n * d[:, None] + [0, 0, .14 + .0825], F, m, r + [0, 0, 6], np.zeros(len(V)), ref2=r2 + [0, 0, 6])
    x = np.linspace(-o['W'] / 2 + .06, o['W'] / 2 - .06, 160); welt(np.c_[x, np.full(160, -(DEPTH - .09) / 2 - .001), np.full(160, .147)], np.tile([0, -1., -.3], (160, 1)), .0042, m, seed=14)


def legs(kk):
    o = dimensions(kk); ay = wood('foot', mix(srgb('#3a2014'), srgb('#c39a68'), kk), mix(srgb('#1b0e08'), srgb('#8a6238'), kk), .3)
    p0 = curve_profile((0, 0), (.012, 0), (.0155, .006), (.0165, .02), (.0125, .032), (.014, .040), (.0245, .058), (.0285, .078), (.0235, .098), (.0165, .108), (.0215, .113), (.0215, .119), (.0175, .124), (.026, .134), (.028, .150), (0, .1501), n=6); s = np.linspace(0, 1, len(p0)); z = p0[:, 1]; p1 = np.c_[np.interp(z, [0, .004, .15], [.0085, .0095, .0165]) * np.clip(p0[:, 0] / .006, 0, 1), z]; pr = mix(p0, p1, kk)
    for x in (-1, 1):
        for y in (-1, 1): eg = turn(radians(7) * kk * y, 'x') @ turn(radians(-7) * kk * x, 'y'); upper = np.array([x * (o['W'] / 2 - .075), y * (DEPTH / 2 - .085), .15]); lathe('foot', pr, ay, 28, CHAIR['R'] @ (upper - eg @ [0, 0, .15]) + CHAIR['near'], R=CHAIR['R'] @ eg)


def armchair(p):
    kk, kr = float(p['armchair']), float(p['chair_color']); m = upholstery(kr)
    s = M('stud'); n = s.noise_at(s.near(), 90., 4, .6); brass = s.adjust(paint_color=s.blend(s.between(n, .45, .75), srgb('#b98a45'), srgb('#4a2f14')), metal=1., rough=s.mat('MULTIPLY_ADD', n, .3, .2)).m
    base(kk, m); arm(kk, m, brass); backrest(kk, m); seat_cushion(kk, m); legs(kk)


# ---------------------------------------------------------------- knit blanket
FRAMES = .108; NU, NV = 5, 5              # granny square size; number of squares going over the arm and along the arm
MARGIN = .024                              # allowance for the edging


def _arm_field():
    """Signed distance grid of the arm section (`kk` = 0) and its gradient."""
    O, _, _ = cross_section(0.); O = resample_even(O, 900, True); x = np.arange(-.24, .30, .003); z = np.arange(-.05, .66, .003); X, Z = np.meshgrid(x, z, indexing='ij'); q = np.stack([X.ravel(), Z.ravel()], 1)
    d = np.sqrt(np.concatenate([((b[:, None] - O[None]) ** 2).sum(-1).min(1) for b in np.array_split(q, 40)])); a, b = O, np.roll(O, -1, 0); inner = np.zeros(len(q), bool)
    for (x0, z0), (x1, z1) in zip(a, b):
        if z0 != z1: inner ^= ((z0 > q[:, 1]) != (z1 > q[:, 1])) & (q[:, 0] < (x1 - x0) * (q[:, 1] - z0) / (z1 - z0) + x0)
    d = np.where(inner, -d, d).reshape(X.shape); g = np.stack(np.gradient(d, .003), -1); return np.dstack([d, g])


def _weave_solve():
    """The blanket draping onto the arm: a small cloth solve with weight, friction and distance constraints (position based). Once, with the arm of the first state."""
    A = _arm_field(); label = .0135; W, H = NU * FRAMES + 2 * MARGIN, NV * FRAMES + 2 * MARGIN; nu, nv = int(W / label) + 1, int(H / label) + 1; u = np.linspace(-W / 2, W / 2, nu); v = np.linspace(-H / 2, H / 2, nv); U, V = np.meshgrid(u, v, indexing='ij'); f = radians(7)
    X = np.stack([.088 + U * cos(f) - V * sin(f), -.225 + U * sin(f) + V * cos(f), .53 - .10 * np.abs(U) + .004 * np.sin(U * 31 + 1) * np.cos(V * 23)], -1); X0 = X.copy(); thickness = .0125
    bond = []
    for du, dv, k in ((1, 0, 1.), (0, 1, 1.), (1, 1, .45), (1, -1, .45), (2, 0, .16), (0, 2, .16), (4, 0, .05), (0, 4, .05)):
        L = np.hypot(du * (u[1] - u[0]), dv * (v[1] - v[0])); step_len = max(du, abs(dv))
        for p in range(2):
            i = np.arange(nu - du); i = i[(i // max(du, 1)) % 2 == p] if du else i; j = np.arange(max(0, -dv), nv - max(dv, 0)); j = j[(j // abs(dv)) % 2 == p] if not du else j
            if len(i) and len(j): I, J = np.meshgrid(i, j, indexing='ij'); bond.append((I, J, I + du, J + dv, L, k))
    def contact(X, X0):
        q = X.reshape(-1, 3); a = (q[:, 0] + .24) / .003; b = (q[:, 2] + .05) / .003; a = np.clip(a, 0, A.shape[0] - 1.01); b = np.clip(b, 0, A.shape[1] - 1.01); i, j = a.astype(int), b.astype(int); s, t = (a - i)[:, None], (b - j)[:, None]
        w = (A[i, j] * (1 - s) + A[i + 1, j] * s) * (1 - t) + (A[i, j + 1] * (1 - s) + A[i + 1, j + 1] * s) * t; r = .016; dx, dy = w[:, 0] + r, FRONT + r - q[:, 1]; mx, my = np.maximum(dx, 0), np.maximum(dy, 0); L = np.hypot(mx, my); d = L + np.minimum(np.maximum(dx, dy), 0) - r
        cx = np.where(L > 1e-6, mx / np.maximum(L, 1e-6), dx > dy); cy = np.where(L > 1e-6, my / np.maximum(L, 1e-6), dx <= dy); n = unit_vec(np.stack([w[:, 1] * cx, -cy, w[:, 2] * cx], 1)); de = np.maximum(thickness - d, 0)
        q = q + n * de[:, None]; shift = q - X0.reshape(-1, 3); shift = shift - n * (shift * n).sum(1, keepdims=True); q = q - shift * (.85 * (de > 0))[:, None]
        yk, ong = .302 - q[:, 2], q[:, 1] - FRONT + .012; inner = (q[:, 0] < -.066) & (yk > 0) & (ong > 0); q[:, 2] += np.where(inner & (yk <= ong), yk, 0); q[:, 1] -= np.where(inner & (yk > ong), ong, 0); return q.reshape(X.shape)      # seat cushion
    for step_len in range(170):
        speed = (X - X0) * (.965 if step_len < 120 else .8); X0 = X.copy(); X = X + speed; X[..., 2] -= .0018
        for _ in range(6):
            for i, j, k, l, L, g in bond:
                e = X[k, l] - X[i, j]; m_ = np.sqrt((e * e).sum(-1, keepdims=True)); e = e * (.5 * g * (1 - L / m_)); X[i, j] += e; X[k, l] -= e
            X = contact(X, X0)
    return X, u, v


def _solve_weave():
    """Result of `_weave_solve`; read from disk as long as the script is unchanged."""
    import inspect
    an = hashlib.blake2b(''.join(map(inspect.getsource, (_weave_solve, _arm_field, _section0, _even, cross_section))).encode() + repr((FRAMES, NU, NV, MARGIN, FRONT)).encode(), digest_size=10).hexdigest(); pathway = os.path.join(CACHE_DIR, f'cover_{an}.npz')
    try: z = np.load(pathway); return z['X'], z['u'], z['v']
    except Exception: X, u, v = _weave_solve()
    try: os.makedirs(CACHE_DIR, exist_ok=True); g = f'{pathway}.{os.getpid()}.npz'; np.savez(g, X=X, u=u, v=v); os.replace(g, pathway)
    except OSError: pass
    return X, u, v


def _raise_loops(X, k):
    """Refines the grid k times in both directions with Catmull-Rom."""
    for e in (0, 1):
        X = np.moveaxis(X, e, 0); n = len(X); s = np.linspace(0, n - 1, (n - 1) * k + 1); i = np.minimum(s.astype(int), n - 2); t = (s - i).reshape(-1, *[1] * (X.ndim - 1)); Y = np.concatenate([2 * X[:1] - X[1:2], X, 2 * X[-1:] - X[-2:-1]]); a, b, c, d = Y[i], Y[i + 1], Y[i + 2], Y[i + 3]
        X = np.moveaxis(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t ** 3), 0, e)
    return X


def _wire_up():
    """Binds every point of the fabric to the arm section: nearest section point and, if outside, the distance, if inside, the ratio to the spine."""
    X, u, v = _solve_weave(); X = _raise_loops(X, 4); q = X.reshape(-1, 3)[:, [0, 2]]; O, n, S = cross_section(0.); k = np.concatenate([((b[:, None] - O[None]) ** 2).sum(-1).argmin(1) for b in np.array_split(q, 16)])
    d = ((q - O[k]) * n[k]).sum(1); side = q - O[k] - n[k] * d[:, None]; lam = np.clip(-d / np.linalg.norm(O[k] - S[k], axis=1), 0, 1); return X, k, np.maximum(d, 0), lam, side, u, v


def wrap_arm(kk):
    """Blanket surface in the `kk` state of the arm (in the arm section axes)."""
    X, k, d, lam, side, u, v = stash('sinks', _wire_up); A = [cross_section(q) for q in (0., kk)]; near = [O[k] + n[k] * d[:, None] + (S[k] - O[k]) * lam[:, None] + side for O, n, S in A]; D = (near[1] - near[0]).reshape(X.shape[:2] + (2,))
    for _ in range(4):                  # differences between neighboring bindings are smoothed
        for e in (0, 1): Y = np.concatenate([np.take(D, [0], e), D, np.take(D, [-1], e)], e); D = (np.take(Y, range(0, D.shape[e]), e) + 2 * D + np.take(Y, range(2, D.shape[e] + 2), e)) / 4
    P = X.copy(); P[..., 0] += D[..., 0]; P[..., 2] += D[..., 1]; return P, u, v


def _tube(C, r, u, segments=6, swirl=0., coat=0.):
    """Yarn tubes from (n, k, 3) curves: radius (k,) or (n, k); `swirl`: ply twist."""
    n, k = C.shape[:2]; T = unit_vec(np.gradient(C, axis=1)); b = unit_vec(np.cross(T, np.broadcast_to(u, C.shape))); w = np.cross(b, T); a = np.linspace(0, 2 * pi, segments, endpoint=False); r = np.broadcast_to(r, (n, k))[..., None] * (1 + coat * np.cos(2 * a[None, None] + swirl * np.arange(k)[None, :, None]))
    V = C[:, :, None] + (r * np.cos(a))[..., None] * b[:, :, None] + (r * np.sin(a))[..., None] * w[:, :, None]; i = np.arange(n * k * segments).reshape(n, k, segments); i = np.concatenate([i, i[:, :, :1]], 2)
    return V.reshape(-1, 3), np.stack([i[:, :-1, :-1], i[:, :-1, 1:], i[:, 1:, 1:], i[:, 1:, :-1]], -1).reshape(-1, 4)


def _post(tb, rb, tt, rt, r, z=0.):
    """Double crochet posts: from base to top in the (t, r) plane."""
    s = np.linspace(0, 1, 8); C = np.stack([tb[:, None] * (1 - s) + tt[:, None] * s, rb + (rt - rb) * s[None] * np.ones((len(tb), 1)), z + .0010 + .0020 * np.sin(pi * s)[None] * np.ones((len(tb), 1))], -1)
    return _tube(C, r * np.interp(s, [0, .12, .5, .68, .9, 1], [.72, .92, 1., 1.16, .95, .8]), np.array([0, 0, 1.]), 6, .9, .13)


def _chain(P, r, stride, z):
    """Top chain: two-legged V loops; P is a closed or open planar curve."""
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = int(round(L[-1] / stride)); k = 5; s = np.linspace(0, L[-1], n * k + 1); Q = np.stack([np.interp(s, L, P[:, e]) for e in (0, 1)], 1); T = unit_vec(np.gradient(Q, axis=0)); N_ = np.stack([-T[:, 1], T[:, 0]], 1); f = (np.arange(len(s)) % k) / k; V, F = [], []
    for side in (-1, 1):
        o = side * (.0007 + .0014 * f); C = np.c_[Q + N_ * o[:, None], z + .0010 * np.sin(pi * f)]; v, g = _tube(C[None], r * (.72 + .40 * np.sin(pi * (f * .8 + .15))), np.array([0, 0, 1.]), 5); F.append(g + sum(map(len, V))); V.append(v)
    return np.concatenate(V), np.concatenate(F)


def _square_template():
    """One granny square: ring in the middle, four rounds of three-post clusters and the top chain of each round. (V, F, round no, post no)"""
    yc = np.array([.0085, .0205, .0320, .0432, .0528]); V, F, kind, no = [], [], [], []; tally = 0
    def add_on(v, g, t, d): nonlocal tally; V.append(v); F.append(g + tally); tally += len(v); kind.append(np.full(len(v), t)); no.append(d)
    a = np.linspace(0, 2 * pi, 40); v, g = _chain(np.c_[.0062 * np.cos(a), .0062 * np.sin(a)], .0022, .0048, .0016); add_on(v, g, 0, np.zeros(len(v)))
    for t in range(1, 5):
        i, o = yc[t - 1], yc[t]; adm = 2 * (o - .001) / t; tb, tt = [], []
        for c in range(t):
            m = (c - (t - 1) / 2) * adm; tb += [m * i / o * .98 + q * .0031 for q in (-1, 0, 1)]; tt += [m + q * min(.0060, adm * .30) for q in (-1, 0, 1)]
        tb, tt = np.array(tb), np.array(tt)
        for k in range(4):
            v, g = _post(tb, i - .0012, tt, o - .0006, .00235); R = turn(k * pi / 2); add_on(v @ R.T, g, t, np.repeat(np.arange(len(tb)) + k * 20 + t * 100, 48))
        q = o; ko = .004; h = [(-q + ko, q), (q - ko, q), (q, q - ko), (q, -q + ko), (q - ko, -q), (-q + ko, -q), (-q, -q + ko), (-q, q - ko), (-q + ko, q)]; v, g = _chain(np.array(h), .0019, .0052, .0026); add_on(v, g, t, np.zeros(len(v)))
    return np.concatenate(V), np.concatenate(F), np.concatenate(kind), np.concatenate(no)


WOOL = [('#d9a441', '#b8452c', '#efe2c4', '#2f6f73'), ('#efe2c4', '#7a2742', '#d98c3a', '#4d7a4a'), ('#c4532f', '#e6c25c', '#3c6f86', '#efe2c4'), ('#3b7a74', '#efe2c4', '#a8324a', '#dba53f'), ('#e3b94f', '#4f6d93', '#efe2c4', '#b4472b'), ('#a8324a', '#dfa148', '#5b8a5a', '#efe2c4')]
EDGE_COL = '#30262a'


def _plain_weave():
    """The whole blanket laid flat: (V, F, color). The first two columns of V are fabric coordinates (m), the third is thickness."""
    Vs, Fs, kind, no = _square_template(); r = rs(11); V, F, R = [], [], []; tally = 0; previous = {}
    for i in range(NU):
        for j in range(NV):
            uy = [k for k in range(len(WOOL)) if k not in (previous.get((i - 1, j)), previous.get((i, j - 1)), previous.get((i - 1, j - 1)))]; k = uy[r.randint(len(uy))]; previous[i, j] = k; pal = np.array([srgb(WOOL[k][0])] + [srgb(c) for c in WOOL[k][:1]] + [srgb(c) for c in WOOL[k][1:3]] + [srgb(EDGE_COL)])
            pal[0] = srgb(WOOL[k][3]); d = turn(r.randint(4) * pi / 2); v = Vs @ d.T + [(i - (NU - 1) / 2) * FRAMES, (j - (NV - 1) / 2) * FRAMES, 0]; tone = r.normal(1, .07, 600)[no.astype(int)]
            V.append(v); F.append(Fs + tally); tally += len(v); R.append(pal[kind.astype(int)] * tone[:, None])
    faded = lambda c: (c * .84 + .16 * (c @ [.2126, .7152, .0722])[:, None]) * [.95, .93, .90]      # aged wool
    # crochet edging: five shells on each square, chain on top
    for k in range(4):
        n = (NU if k % 2 == 0 else NV) * 5; extent = (NU if k % 2 == 0 else NV) * FRAMES; outer = (NV if k % 2 == 0 else NU) * FRAMES / 2; adm = extent / n; D = turn(k * pi / 2); f = np.linspace(-1.1, 1.1, 6)
        for c in range(n):
            m = (c - (n - 1) / 2) * adm; s = np.linspace(0, 1, 6)[None]; q = f[:, None]; C = np.stack([m + .0016 * q * (1 - s) + .0100 * np.sin(q) * s, outer - .0015 + (.0015 + .0125 * np.cos(q)) * s, .0012 + .0016 * np.sin(pi * s) * np.ones_like(q)], -1); v, g = _tube(C, .0020, np.array([0, 0, 1.]), 5); R.append(np.tile(srgb('#b4472b') * r.normal(1, .06), (len(v), 1))); V.append(v @ D.T); F.append(g + tally); tally += len(v)
            y = np.linspace(-1.45, 1.45, 24); v, g = _chain(np.c_[m + .0108 * np.sin(y), outer + .0128 * np.cos(y)], .0017, .0050, .0022); V.append(v @ D.T); F.append(g + tally); tally += len(v); R.append(np.tile(srgb('#b4472b') * 1.08, (len(v), 1)))
    return np.concatenate(V), np.concatenate(F), np.clip(faded(np.concatenate(R)), 0, 1)


def blanket(p):
    """Granny square blanket thrown over the left arm: every loop is separate yarn, the whole laid on the cloth draped on the arm."""
    kk = float(p['armchair']); o = dimensions(kk); V, F, paint_color = stash('weave_mat', _plain_weave); P, u, v = wrap_arm(kk); P = np.dstack([-P[..., 0] - (o['W'] - o['arm']) / 2, P[..., 1], P[..., 2] + .14])
    n = normal(P); middle = P.shape[0] // 2; n = n * np.sign(n[middle, P.shape[1] - 12, 2]); I = (V[:, 0] - u[0]) / (u[-1] - u[0]) * (P.shape[0] - 1); J = (V[:, 1] - v[0]) / (v[-1] - v[0]) * (P.shape[1] - 1.001)
    a, b = np.clip(I, 0, P.shape[0] - 1.001), np.clip(J, 0, P.shape[1] - 1.001); i, j = a.astype(int), b.astype(int); s, t = (a - i)[:, None], (b - j)[:, None]; read_at = lambda Q: (Q[i, j] * (1 - s) + Q[i + 1, j] * s) * (1 - t) + (Q[i, j + 1] * (1 - s) + Q[i + 1, j + 1] * s) * t
    Q = read_at(P) + unit_vec(read_at(n)) * (V[:, 2:] - .0015)
    s = M('weave_mat'); ref = s.roughness_noise('ref').outputs['Vector']; fiber = s.noise_at(s.scaled(ref, (1., 1., 1.)), 900., 3, .65); coat = s.noise_at(ref, 330., 2, .5); c = s.roughness_noise('paint_color').outputs['Color']; c = s.blend(s.between(fiber, .3, .7), s.blend(1., c, (.62, .60, .60), 'MULTIPLY'), s.blend(1., c, (1.18, 1.16, 1.14), 'MULTIPLY'))
    s.adjust(paint_color=c, rough=.95, reflect=.05, velvet=.35, velvet_p=.5, velvet_r=c, normal=s.bump(s.mat('ADD', fiber, s.mat('MULTIPLY', coat, .8)), .8, .0009)); weave_verts('weave_mat', Q, F, s.m, V, None, paint_color)
