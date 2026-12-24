"""SAME ROOM: the sleeping ginger cat and the fur cushion that takes its place.

The cat is made of parts: body, tail, two front paws, head, two ears. Each part is a grid surface; hairs are planted on the
grid once, with a fixed seed (cell + position in cell), and stay there. As `p['cat']` grows, the surface walks toward the
cushion surface, and the length, direction, color and wave of the same hair change. Everything expensive (ray marching,
planting, paint) is computed once per process; per frame only the strand curves are built.

Coordinates: the middle of the cat is (0, 0, 0), the surface it sits on is z = `FLOOR_Y`; -y faces the viewer, x points right.
The head and ears are built in their own coordinates (the face looks toward -y), `_stance`() puts them in place.
"""
import kit
from kit import *
from kit import _sm, _ellipsoid, _capsule

FLOOR_Y = -.088
CENTER = np.array([0, -.012, -.022])            # body and cushion surface are a single piece when seen from this point
S = np.linspace(0, 1, 7)                        # points along a strand
A_, K_, B_ = srgb('#db8f4b'), srgb('#964c20'), srgb('#f5e8d3')      # yellow base, tabby stripe, cream
MIDTONE = mix(A_, K_, .22).astype('f4')             # common color reached while the pattern is erased
MN = srgb('#e2c094')                            # fur cushion
F4 = np.float32


# ---------------------------------------------------------------- shape: cat
def _torso(P):
    d = _ellipsoid(P, (0, .0, -.02), (.13, .11, .066))
    # back: arch turning from shoulder to hip (x, y, z, radius)
    backrest = [(-.135, -.03, -.012, .076), (-.128, .045, -.004, .084), (-.06, .088, .004, .088), (.03, .095, .008, .092), (.105, .055, .006, .094), (.128, -.02, .0, .09)]
    for a, b in zip(backrest[:-1], backrest[1:]): d = _sm(d, _capsule(P, a[:3], b[:3], a[3], b[3]), .03)
    d = _sm(d, _ellipsoid(P, (.112, -.072, -.012), (.088, .078, .079)), .022)          # hip and thigh
    d = _sm(d, _capsule(P, (.09, -.115, -.04), (.02, -.15, -.058), .042, .027), .02)     # knee, shin
    d = _sm(d, _ellipsoid(P, (-.148, -.075, -.028), (.062, .075, .058)), .03)          # shoulder
    return d

def _head(P):
    ax = np.abs(P[:, 0]); Q = np.c_[ax, P[:, 1:]]
    d = _ellipsoid(P, (0, .010, .006), (.050, .050, .041))                             # skull
    d = _sm(d, _ellipsoid(Q, (.031, -.008, -.013), (.028, .030, .0255)), .016)          # cheek
    d = _sm(d, _ellipsoid(Q, (.019, -.027, .013), (.018, .016, .012)), .012)           # brow ridge
    d = _sm(d, _capsule(P, (0, -.032, .016), (0, -.056, -.009), .0125, .0088), .010)   # nose bridge
    d = _sm(d, _ellipsoid(Q, (.0245, -.0315, -.001), (.0125, .0105, .0095)), .005)     # closed eye bulge
    d = _sm(d, _ellipsoid(P, (0, -.045, -.031), (.0135, .014, .0095)), .008)           # chin
    d = _sm(d, _ellipsoid(Q, (.0112, -.0500, -.0205), (.0155, .0140, .0112)), .005)    # whisker pad
    return d

def _head_flat(P):
    """Shape left when the face sinks into the fur: only skull and cheeks."""
    ax = np.abs(P[:, 0]); d = _ellipsoid(P, (0, .004, .002), (.052, .053, .044)); return _sm(d, _ellipsoid(np.c_[ax, P[:, 1:]], (.026, -.010, -.010), (.032, .034, .030)), .03)

def _paw(P):
    d = _capsule(P, (-.07, .004, .002), (.022, 0, 0), .021, .0165); d = _sm(d, _ellipsoid(P, (.024, 0, 0), (.023, .0205, .0155)), .012)
    for y, x in ((-.0155, .040), (-.0053, .0465), (.0053, .0465), (.0155, .040)): d = _sm(d, _ellipsoid(P, (x, y, -.002), (.0135, .0060, .0115)), .0014)
    return d

def _march(f, O, d_, R0, stride=90):
    """Marches from outside inward along fixed directions to find the surface; returns the distances."""
    t = np.full(len(d_), float(R0)); ak = np.arange(len(d_))
    for _ in range(stride):
        h = f(O + d_[ak] * t[ak, None]) * .7; t[ak] = np.maximum(t[ak] - np.maximum(h, 0), .002); ak = ak[(h > 1e-4) & (t[ak] > .0025)]
        if not len(ak): break
    return t

def _directions(m, n, axes_list, last=1.):
    """Sphere grid with poles on the axis (the last column is not a copy of the first, the grid is cyclic)."""
    v = np.linspace(.004, pi * last, m)[:, None]; u = np.linspace(0, 2 * pi, n, endpoint=False)[None]; a, b, c = np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.broadcast_to(np.cos(v), (m, n))
    return np.stack({'z': (a, b, c), '-y': (a, -c, b), 'x': (c, a, b)}[axes_list], -1)

def _bend(point, n):
    p = np.asarray(point, float); q = curve_profile(*p, n=24); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.linspace(0, L[-1], n); return np.stack([np.interp(u, L, q[:, i]) for i in range(q.shape[1])], 1)

TAIL = [(.150, .02, -.045, .034), (.193, -.075, -.054, .028), (.160, -.158, -.058, .0235), (.085, -.2, -.061, .021), (.005, -.214, -.062, .019), (-.05, -.213, -.06, .0145), (-.072, -.207, -.058, .008)]

def _tube(point, m, n):
    """Tail: rings along a curve, closed at the tip."""
    q = _bend(point, m); T = unit_vec(np.gradient(q[:, :3], axis=0)); u = unit_vec(np.cross(T, [0, 0, 1.])); v = np.cross(u, T); r = q[:, 3] * np.sqrt(np.clip(1 - np.linspace(0, 1, m) ** 14, 0, 1)); a = np.linspace(0, 2 * pi, n, endpoint=False)
    return q[:, None, :3] + r[:, None, None] * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None]), T

EAR = dict(base=(.0325, .012, .032), extent=.047, width=.0265)

def _ear(side, m=30, n=48):
    """Ear cup: a closed shell, hollow in front, domed behind, rounded tip. The first half of the columns is the front (inner) face."""
    v = np.linspace(-.22, 1, m)[:, None]; v0 = np.clip(v, 0, 1); w = EAR['width'] * (1 - .70 * v0 - .10 * v0 ** 2) * np.sqrt(np.clip(1 - v0 ** 9, 0, 1)); a = np.linspace(0, 2 * pi, n, endpoint=False)[None]
    x = np.cos(a) * w; on = np.sin(a); hollow = .012 * (1 - np.cos(a) ** 2) * np.sqrt(np.clip(1.02 - np.clip(v, 0, 1) ** 1.6, 0, 1)); y = hollow + np.where(on > 0, -.0011, .0011) * np.abs(on) ** .5
    P = np.stack([x, y, v * EAR['extent'] * np.ones_like(a)], -1); P[..., 1] += .006 * np.clip(v, 0, 1) ** 2
    R = turn(radians(17 * side), 'y') @ turn(radians(-20 * side * -1), 'z') @ turn(radians(7), 'x'); return P @ R.T + np.array(EAR['base']) * [side, 1, 1], R


# ---------------------------------------------------------------- shape: cushion
def _cushion(d_):
    """Soft-cornered cushion settled under its own weight: radius in the given directions."""
    x, y, z = np.moveaxis(d_, -1, 0); e = 3.5; R = (np.abs(x / .190) ** e + np.abs(y / .176) ** e) ** (1 / e); c = np.where(z > 0, .099, .066); g = np.where(z > 0, 1.95, 2.2)
    return 1 / np.maximum((R ** g + np.abs(z / c) ** g) ** (1 / g), 1e-6)

def _to_cushion(P, inner=0.):
    d = unit_vec(P - CENTER); return CENTER + d * (_cushion(d) - inner)[..., None]


# ---------------------------------------------------------------- paint
def _stroke(U, V, pathway, thickness):
    """Closeness to a polyline in the (U, V) plane, 0..1."""
    P = np.stack([U, V, 0 * U], 1); d = np.min([_capsule(P, (*a, 0), (*b, 0), 0, 0) for a, b in zip(pathway[:-1], pathway[1:])], axis=0); return soft_step(thickness, thickness * .35, d)

def _paint_body(P):
    f = np.arctan2(P[:, 1] + .01, P[:, 0]); w = fbm(P, 16, 3, 4); w2 = fbm(P, 7, 2, 41); hp = np.linalg.norm((P - [.125, -.07, -.02]) * [1, 1, 1.1], axis=1)
    ser = np.sin(f * 17 + 1.7 * w2 + .7 * w + 6 * P[:, 2]); thickness = np.sin(hp * 225 + 1.0 * w + 1.3 * w2); kb = soft_step(.115, .08, hp) * soft_step(.03, -.03, P[:, 1])
    k = soft_step(-.05, .4, ser * (1 - kb) + thickness * kb) * (.86 + .25 * w); backrest = soft_step(.035, .012, np.abs(np.hypot(P[:, 0] * .95, P[:, 1] - .01) - .085)) * soft_step(.05, .08, P[:, 2]); k = np.maximum(k, .8 * backrest)
    k = np.clip(k, 0, 1) * soft_step(-.085, -.03, P[:, 2]); c = mix(A_ * (1 + .2 * w[:, None]), K_, k[:, None]); chest = soft_step(.085, .05, np.linalg.norm(P - [-.105, -.125, -.045], axis=1)); return mix(c, B_, np.clip(np.maximum(chest, .55 * soft_step(-.045, -.08, P[:, 2])), 0, 1)[:, None])

def _paint_tail(P, u):
    w = fbm(P, 30, 3, 6); k = soft_step(-.15, .5, np.sin(u * 47 + 1.2 * w)) * .95; k = np.maximum(k, soft_step(.93, .97, u)); return mix(A_ * (1 + .15 * w[:, None]), K_, k[:, None])

def _paint_paw(P):
    w = fbm(P, 40, 2, 8); c = mix(A_, K_, (soft_step(.1, .7, np.sin(P[:, 0] * 260 + w)) * .7)[:, None]); return mix(c, B_ * 1.0, soft_step(-.045, -.012, P[:, 0] + .006 * w)[:, None])

def _face_coords(P):
    """Unwraps the face onto a plane: |x|, angle toward the top and angle toward the side (in meters)."""
    return np.abs(P[:, 0]), .05 * np.arctan2(P[:, 2], -P[:, 1] + .01), .05 * np.arctan2(np.abs(P[:, 0]), -P[:, 1] + .01)

def _paint_head(P, eye=None, mouth_pt=None):
    x, h, a = _face_coords(P); z = P[:, 2]; w = fbm(P, 60, 3, 4); X = x + .0016 * w; H = h + .002 * w; on = P[:, 1] < .03
    k = np.max([_stroke(X, H, y, g) for y, g in (([(.031, .016), (.026, .030)], .0050), ([(.026, .030), (.013, .020)], .0046), ([(.013, .020), (.0055, .034)], .0046), ([(.0055, .034), (.007, .09)], .0052), ([(.026, .030), (.0195, .052), (.021, .1)], .0054), ([(.036, .034), (.034, .1)], .0052), ([(.0, .05), (.0, .1)], .0025))], axis=0)
    side = np.max([_stroke(a + .002 * w, z + .0015 * w, y, g) for y, g in (([(.050, .004), (.068, .001), (.1, -.008)], .0046), ([(.052, -.011), (.070, -.016), (.095, -.026)], .0046), ([(.058, .017), (.085, .014)], .003))], axis=0)
    c = mix(A_ * (1 + .14 * w[:, None]), K_, np.clip(np.maximum(k, side) * .95, 0, 1)[:, None])
    if eye is None: return c
    # cream: whisker pads, chin, under the nose bridge, around the eyes
    net_ = np.linalg.norm((P - [0, -.050, -.026]) / [.029, .03, .0165], axis=1); c = mix(c, B_, soft_step(1.15, .8, net_ + .1 * w)[:, None]); c = mix(c, B_, (.45 * soft_step(.011, .004, x) * soft_step(.03, .0, h) * on)[:, None])
    c = mix(c, B_, (.8 * soft_step(.0085, .0035, eye) * on)[:, None]); c = mix(c, srgb('#3b2213'), soft_step(.0021, .0009, eye)[:, None]); return mix(c, srgb('#6b3f2c'), (.8 * soft_step(.0014, .0005, mouth_pt))[:, None])

def _paint_cushion(P): return MN * (1 + .07 * fbm(P, 9, 3, 6)[:, None]) * mix([1, 1, 1], [.93, .86, .74], soft_step(-.02, -.085, P[:, 2])[:, None])


# ---------------------------------------------------------------- parts: built once
def _normal(P):
    """Outward unit normals of the cyclic grid."""
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1); dv = np.gradient(P, axis=0); n = np.cross(dv, du); n[0] = n[1].mean(0); n[-1] = n[-2].mean(0); return unit_vec(n)

class Piece:
    """Grid surface + the unchanging data of the hairs planted on it."""
    def __init__(s, label, P, n, seed, target=None, dense_fn=None, outward=None):
        s.label, s.P, s.n = label, P, int(n * kit.FUR); r = rs(seed); m, k = P.shape[:2]; s.r = r
        X = [P] if target is None else [P, target]; field = 0
        for q in X:
            a = np.linalg.norm(np.cross(q[1:] - q[:-1], np.roll(q, -1, 1)[:-1] - q[:-1]), axis=-1); field = np.maximum(field, a / a.sum())
        if dense_fn is not None: field = field * dense_fn[:-1]
        c = np.cumsum(field.ravel()); h = np.searchsorted(c, r.rand(s.n) * c[-1]).clip(0, len(c) - 1); s.i, s.j = h // k, h % k; s.j2 = (s.j + 1) % k; u, v = r.rand(2, s.n); s.w = [((1 - u) * (1 - v)), (u * (1 - v)), ((1 - u) * v), (u * v)]; s.w = [q[:, None].astype(F4) for q in s.w]
        N = _normal(P); s.yn = np.sign(((P - P.mean((0, 1)) if outward is None else outward) * N).sum()); s.root = s.al(P); s.nk = unit_vec(s.al(N * s.yn))
        s.rast = r.rand(s.n, 4).astype(F4); s.direction = r.normal(0, 1, (s.n, 3)).astype(F4)
    def al(s, G):
        """Carries grid values to the hair roots."""
        G = G.astype(F4); return G[s.i, s.j] * s.w[0] + G[s.i + 1, s.j] * s.w[1] + G[s.i, s.j2] * s.w[2] + G[s.i + 1, s.j2] * s.w[3]
    def bundle_up(s, P, scaled, seed, separate=0):
        """Gives each hair the index of a guide hair in the same small region."""
        q = np.floor((P + .45 * scaled * np.stack([noise_at(P, .9 / scaled, seed + e) for e in range(3)], 1)) / scaled).astype(np.int64) + 4096; _, first, reverse = np.unique(q[:, 0] << 27 | q[:, 1] << 14 | q[:, 2] << 1 | separate, return_index=True, return_inverse=True); return first[reverse.ravel()]

_READY = {}
def _prepare():
    if _READY.get('fur') == kit.FUR: return _READY
    _READY.clear(); _READY['fur'] = kit.FUR; L = []
    # body
    d = _directions(190, 380, 'z', .93); P = CENTER + d * _march(_torso, CENTER, d.reshape(-1, 3), .3).reshape(190, 380, 1); H = CENTER + d * _cushion(d)[..., None]; g = Piece('body', P, 210000, 11, H); k = g.root; f = np.arctan2(k[:, 1] + .01, k[:, 0])
    g.take = np.stack([np.sin(f), -np.cos(f), -.35 - .9 * soft_step(.06, -.04, k[:, 2])], 1); g.take += .35 * np.stack([np.cos(f), np.sin(f), 0 * f], 1); g.extent = .0165 + .012 * soft_step(.12, .05, np.linalg.norm(k - [-.10, -.12, -.03], axis=1)) + .006 * soft_step(.0, -.07, k[:, 2]); g.lift = .30; g.paint_color = _paint_body(k); g.skin = _paint_body(P.reshape(-1, 3)); g.melt = (.12, .93); g.bundle = .0065; L.append(g)
    # tail
    P, T = _tube(TAIL, 110, 40); g = Piece('tail', P, 46000, 12); u = (g.i + g.w[1][:, 0] + g.w[3][:, 0]) / 109; g.take = T[g.i] + [0, 0, -.12]; g.extent = .021 - .006 * soft_step(.85, 1, u); g.lift = .36; g.paint_color = _paint_tail(g.root, u); g.skin = _paint_tail(P.reshape(-1, 3), np.repeat(np.linspace(0, 1, 110), 40)); g.melt = (.08, .75); g.bundle = .006; L.append(g)
    # front paws
    d = _directions(110, 110, 'x'); Y = d * _march(_paw, np.zeros(3), d.reshape(-1, 3), .12).reshape(110, 110, 1)
    for e, (R, near) in enumerate(((turn(radians(-24), 'z') @ turn(radians(4), 'y'), (-.107, -.183, -.066)), (turn(radians(-47), 'z') @ turn(radians(3), 'y') @ turn(radians(-6), 'x'), (-.158, -.168, -.067)))):
        g = Piece(f'paw{e}', Y @ R.T + near, 26000, 13 + e); q = (g.root - np.asarray(near)) @ R; g.take = np.broadcast_to(R[:, 0], q.shape) + 0.; g.extent = mix(.0045, .011, soft_step(.02, -.04, q[:, 0])); g.lift = .22; g.paint_color = _paint_paw(q); g.skin = _paint_paw(Y.reshape(-1, 3)); g.melt = (.06, .62); g.bundle = .004; L.append(g)
    # head
    O = np.array([0, -.004, -.004]); d = _directions(200, 260, '-y'); P = O + d * _march(_head, O, d.reshape(-1, 3), .12).reshape(200, 260, 1)
    PD = O + d * _march(_head_flat, O, d.reshape(-1, 3), .12).reshape(200, 260, 1)
    def on_front(x, z, outer=0.):
        """Position of the (x, z) point of the face on the skin."""
        o = np.stack([np.asarray(x, float), np.full(len(x), -.12), np.asarray(z, float)], 1); t = np.zeros(len(o))
        for _ in range(80): t += np.maximum(_head(o + t[:, None] * [0, 1, 0]), 0) * .7
        return o + t[:, None] * [0, 1, 0] + [0, -outer, 0]
    u = np.linspace(0, 1, 26); gx, gz = .0135 + .0225 * u, -.0065 + .0085 * u - .0135 * u * (1 - u); _READY['eye'] = [on_front(s_ * gx, gz) for s_ in (-1, 1)]; u = np.linspace(0, 1, 14)
    _READY['mouth'] = [on_front(0 * u, -.0165 - .0065 * u)] + [on_front(s_ * .0145 * u, -.023 - .0062 * np.sin(u * pi * .62)) for s_ in (-1, 1)]
    _READY['nose'] = on_front([0], [-.0112])[0]; nearest = lambda Q, X: np.sqrt(np.min([((Q - q) ** 2).sum(1) for q in np.concatenate(X)[::2]], axis=0))
    g = Piece('head', P, 130000, 15, dense_fn=1 + 1.6 * soft_step(.03, -.03, P[..., 1])); k = g.root; gz_, net_ = nearest(k, _READY['eye']), nearest(k, _READY['mouth']); x = np.abs(k[:, 0]); g.paint_color = _paint_head(k, gz_, net_); dp = P.reshape(-1, 3); g.skin = _paint_head(dp, nearest(dp, _READY['eye']), nearest(dp, _READY['mouth']))
    a = unit_vec(k - [0, -.066, -.010]) + [0, .35, 0] + soft_step(.02, .045, x)[:, None] * [0, .3, -.45] * [1, 1, 1]; g.take = a; yn = soft_step(-.045, .015, k[:, 1]); g.extent = .0042 + .0085 * yn + .013 * soft_step(.03, .052, x) * soft_step(.012, -.008, k[:, 2]) * soft_step(-.035, 0, k[:, 1]) + .005 * soft_step(-.03, -.042, k[:, 2]); g.extent *= .45 + .55 * soft_step(.001, .008, np.minimum(gz_, net_ + .001)); g.extent *= .3 + .7 * soft_step(.006, .010, np.linalg.norm(k - _READY['nose'], axis=1)); g.lift = .2; g.melt = (.14, .8); g.bundle = .0045; g.P2 = PD; g.color2 = _paint_head(k); g.skin2 = _paint_head(dp); L.append(g)
    # ears
    for e, side in enumerate((-1, 1)):
        P, R = _ear(side); yz_ = np.where(np.arange(P.shape[1]) < P.shape[1] // 2, 1., -1.)[None, :, None] * (R @ [0, -1., 0]); g = Piece(f'ear{e}', P, 15000, 17 + e, outward=yz_); inner = g.inner = g.j < P.shape[1] // 2; q = (g.root - np.array(EAR['base']) * [side, 1, 1]) @ R; kn = np.abs(q[:, 0]) / EAR['width']; vv = np.clip(q[:, 2] / EAR['extent'], 0, 1)
        g.take = np.where(inner[:, None], (R @ np.array([0, -.25, 1.])) - np.sign(q[:, :1]) * R[:, 0] * (.9 * kn[:, None]), R[:, 2] + 0.); g.extent = np.where(inner, .0045 + .016 * soft_step(.85, .05, vv) * soft_step(.05, .7, kn), .0052); g.extent = np.maximum(g.extent, .009 * soft_step(.12, -.1, q[:, 2] / EAR['extent'])); g.lift = np.where(inner, .3, .2)[:, None]
        w = fbm(g.root, 60, 2, 9)[:, None]; exterior_col = mix(A_ * .92, K_, .35 + .3 * w); g.paint_color = np.where(inner[:, None], mix(B_, srgb('#f2b79f'), .5), mix(exterior_col, K_ * .8, (.25 * soft_step(.8, 1, vv))[:, None])); on = np.zeros(P.shape[:2]); on[:, :P.shape[1] // 2] = 1; g.skin = np.where(on.reshape(-1, 1) > 0, srgb('#f0b8a2') * 2., A_); g.color2 = exterior_col; g.skin2 = np.zeros((on.size, 3)) + A_; g.melt = (.14, .8); g.bundle = .004; g.base = np.array(EAR['base']) * [side, 1, .75]; L.append(g)
    for g in L:
        g.start = g.label == 'head' or g.label.startswith('ear'); g.post = (.1, .95) if g.label == 'body' else (.0, .46) if g.start else (.05, .62); k = g.root; g.take = np.broadcast_to(g.take, k.shape); g.take = unit_vec(g.take - g.nk * (g.take * g.nk).sum(1, keepdims=True)).astype(F4); g.extent = np.asarray(g.extent, F4); g.paint_color = np.clip(g.paint_color, .004, 1).astype(F4)
        g.brew = .35 if g.label == 'head' else .45 if g.label.startswith('paw') else 1.; ay = g.inner.astype(np.int64) if hasattr(g, 'inner') else 0; g.g1 = g.bundle_up(k, g.bundle, 60, ay); bs = g.start; h = _to_cushion(k @ HEAD_ROT.T + HEAD_POS if bs else k); g.g2 = g.bundle_up(h if g.label == 'body' else k, .012 if g.label == 'body' else .009, 70, ay); g.rm = np.clip(_paint_cushion(h), .004, 1).astype(F4)
        lower = soft_step(-.03, -.07, h[:, 2])[:, None]; g.bm = (.033 * (1 - .3 * lower[:, 0])).astype(F4); g.gather = (1 - .75 * lower).astype(F4); d = h - CENTER; dd = unit_vec(d * [1, 1, 0]); keep = np.stack([noise_at(h, 22, 80 + e) for e in range(3)], 1); g.am = (dd * .3 + 1.2 * keep * (1 - .75 * lower) + [0, 0, -.2]).astype(F4); g.phase = (g.rast[g.g2, 0] * 6.283 + .7 * g.rast[:, 0])[:, None]
    _READY['piece'] = L; return _READY


# ---------------------------------------------------------------- pose and material
HEAD_ROT = turn(radians(17), 'z') @ turn(radians(-15), 'y') @ turn(radians(9), 'x')
HEAD_POS = np.array([-.106, -.130, -.001])

def _stance(kk):
    """The head buries its nose in its paws while the face lines are erased: in-between states show the back, not the face."""
    e = float(soft_step(.02, .26, kk)); return HEAD_ROT @ turn(radians(50 * e), 'x'), HEAD_POS + np.array([-.004, .010, -.008]) * e

def _fur_material(er):
    h = M('fur'); t = h.d('HairInfo'); extent = h.between(t.outputs['Intercept'], 0., .85, .5 + .3 * er, 1.12); c = h.d('VectorMath', {0: h.roughness_noise('paint_color').outputs['Color']}, operation='SCALE'); h.bond(extent, c.inputs['Scale'])
    b = h.d('BsdfHairPrincipled', {'Color': c.outputs[0], 'Roughness': .36, 'Radial Roughness': .62, 'IOR': 1.5, 'Coat': 0.}); h.t.links.new(b.outputs[0], h.o.inputs[0]); return h.m


# ---------------------------------------------------------------- setup
def cat(p):
    """Sleeping ginger → fur cushion."""
    kk = float(p['cat']); hs = mix(.45, .43, p['armchair']); C = np.array([0, -.07, hs - FLOOR_Y]); T = CHAIR; to_world = lambda P: (P + C) @ T['R'].T + T['near']; on = _prepare(); R, by = _stance(kk)
    dr = M('skin'); dr.adjust(paint_color=dr.roughness_noise('r').outputs['Color'], rough=.95, reflect=.05); s = S.astype(F4)[None, :, None]; er = float(soft_step(.12, .8, kk)); hm = _fur_material(er)      # `er`: color lightens; per part `e`: surface walks to the cushion, `em`: hair turns into fur
    for g in on['piece']:
        if g.label != 'body' and kk > .97: continue
        G = g.P; e = float(soft_step(*g.melt, kk)); em = float(soft_step(*g.post, kk))
        raw, hd, y2 = g.paint_color, g.skin, float(soft_step(.03, .22, kk) if g.label == 'head' else soft_step(.08, .36, kk))      # head: first the face lines blend into the fur, the tabby pattern fades with the body
        if g.start: raw, hd = raw * (1 - y2) + g.color2.astype(F4) * y2, hd * (1 - y2) + g.skin2 * y2
        if g.label == 'head': G = G * (1 - y2) + g.P2 * y2
        if g.label.startswith('ear'): G = g.base + (G - g.base) * (1 - .35 * float(soft_step(.10, .36, kk))) + np.array([0, .004, -.050]) * float(soft_step(.10, .36, kk))
        if g.start: G = G @ R.T + by
        if e > 0: G = G * (1 - e) + _to_cushion(G, 0. if g.label == 'body' else .012) * e
        Nz = _normal(G) * g.yn; V = G if g.label == 'body' else G - Nz * (.014 * float(soft_step(.25, .6, kk))); V = np.concatenate([V, V[:, :1]], 1);      # the skin of a melting part is pulled under the fur
        m, n = G.shape[:2]; dc = mix(hd, MN, er).reshape(m, n, 3) * (.42 + .3 * er); dc = np.concatenate([dc, dc[:, :1]], 1).reshape(-1, 3)
        o = surface('cat_' + g.label, to_world(V.reshape(-1, 3)).reshape(m, n + 1, 3), dr.m); o.data.attributes.new('r', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[dc, np.ones(len(dc))].astype('f4').ravel())
        # strand curve: root + lift + flow + weight + wave, then gathering toward its guide
        P = g.al(G); N = unit_vec(g.al(Nz)); a = g.take @ R.T.astype(F4) if g.start else g.take; a = a * (1 - em) + g.am * em + .2 * g.direction; a = (a - N * (a * N).sum(1, keepdims=True)).astype(F4); u = g.rast; overhang = (u[:, 2] > .95)[:, None]      # stray: thin strands escaping the clump
        Lb = (g.extent * (1 - em) + g.bm * em)[:, None] * (.7 + .5 * u[:, 1:2]) * (1 + .25 * overhang); kl = (g.lift * (1 - em) + .72 * em) * (1 + .5 * overhang); left = 1.
        if g.label != 'body': left = 1 - soft_step(0, .3, float(soft_step(.5, .93, kk)) * 1.3 - u[:, 3:4]); Lb = Lb * (.4 + .6 * left)
        Lb = Lb.astype(F4)[:, None]; recline = (1.02 - .35 * kl); Q = P[:, None] + Lb * (s * (N * kl)[:, None] + s ** 1.3 * (a * recline)[:, None]); Q[..., 2] -= Lb[..., 0] * (.10 + .22 * em) * s[..., 0] ** 2
        b = np.cross(N, a); sway = (.035 + .085 * em) * Lb * s ** .8; f = g.phase[:, None] + s * (5. + 9. * em); Q += sway * (np.sin(f) * b[:, None] + np.cos(f * .83) * N[:, None]); Q = Q.astype(F4)
        dm = (np.where(overhang, .1, .35 + .45 * u[:, 1:2]))[:, None] * s ** 1.4; Q += (Q[g.g1] - Q) * dm * (g.brew * (1 - em) + (.5 if g.label == 'body' else .25) * em * g.gather[:, None]); Q += (Q[g.g2] - Q) * dm * (.12 + (.8 if g.label == 'body' else .15) * em * g.gather[:, None])
        Q[..., 2] = np.maximum(Q[..., 2], FLOOR_Y + .001 + .004 * u[:, :1])
        dz = float(soft_step(.12, .48, kk)); tint = ((raw * (1 - dz) + MIDTONE * dz) * (1 - er) + g.rm * er) * (.84 + .32 * u[:, 1:2]) ; thickness = 1.25 if g.extent.mean() > .012 else 1.; r = np.array([.000085, .00009, .000085, .000078, .000066, .000048, .00002]) * thickness * (1 + .15 * em) * kit.FUR ** -.5
        strand('fur_' + g.label, to_world(Q.reshape(-1, 3)).reshape(Q.shape), (r[None] * (np.ones((g.n, 1)) * left)).astype(F4), hm, np.clip(tint, .004, 1))
    yz = 1 - float(soft_step(.03, .2, kk))
    if yz > .02: _face(on, yz, lambda P: to_world(P @ R.T + by))


def _face(on, yz, near):
    """Eye slits, nose, mouth line and whiskers. `yz`: 1 distinct, 0 buried in fur."""
    dark = paint('eye', srgb('#24130b'), .4); lip = paint('lip', srgb('#5a3024'), .6); of = np.array([0, -.0012 * yz + .003 * (1 - yz), 0]); thin_mix = lambda n, a: a * yz * np.sin(np.linspace(.12, pi - .12, n)) ** .6
    for q in on['eye']: pipe('eye', near(q + of), thin_mix(len(q), .00085), dark, 8)
    for q in on['mouth']: pipe('mouth', near(q + of), thin_mix(len(q), .00045), lip, 6)
    # nose: rounded triangular dome, a nostril on each side
    ko = np.array([(0, .0034), (.0036, .0037), (.0064, .0024), (.0062, .0003), (.0036, -.0022), (.0011, -.0046), (0, -.0050)]); ko = np.concatenate([ko, ko[-2:0:-1] * [-1, 1], ko[:1]]); ko = curve_profile(*ko, n=6); r = np.linspace(0, 1, 12)[:, None]; a = ko[:, 0]; x, z = r * ko[None, :, 0], r * ko[None, :, 1]
    y = -.0036 * np.sqrt(np.clip(1 - r ** 2.6, 0, 1)) * np.ones_like(a); P = np.stack([x, y, z], -1); P = (P * (.35 + .65 * yz) + on['nose'] + [0, .0012 + .004 * (1 - yz), 0]); s = M('nose'); n = s.noise_at(s.near(), 900., 3)
    s.adjust(paint_color=s.blend(s.between(s.noise_at(s.near(), 260., 3), .4, .7), srgb('#c98077'), srgb('#b56a62')), rough=.42, normal=s.bump(n, .35, .0004), six_fold=.3, six_amount=.002, six_color=(1, .4, .3)); surface('nose', near(P.reshape(-1, 3)).reshape(P.shape), s.m)
    for sg in (-1, 1): u = np.linspace(0, 1, 7); q = on['nose'] + np.stack([sg * (.0020 + .0034 * u), -.0024 + .0022 * u, -.0014 - .0006 * u + .0024 * u * u], 1) + [0, .004 * (1 - yz), 0]; pipe('hole', near(q), thin_mix(7, .0006), dark, 6)
    r = rs(8); W = []; q = np.linspace(0, 1, 7)[:, None]
    for sg in (-1, 1):
        for i in range(13): k0 = np.array([sg * (.012 + .008 * r.rand()), -.0585 + .010 * r.rand(), -.0145 - .012 * r.rand()]); y = unit_vec(np.array([sg, -.12 - .3 * r.rand(), -.1 + .30 * r.normal()])); b = (.036 + .03 * r.rand()) * yz; W.append(k0 + q * y * b + q ** 2 * b * np.array([0, .28, -.2 - .2 * r.rand()]))
    W = np.array(W); strand('whisker', near(W.reshape(-1, 3)).reshape(W.shape), np.array([.00011, .00011, .0001, .00008, .00006, .00004, .00001]) * yz, paint('whisker', (.92, .9, .86), .3))
