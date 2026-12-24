"""SAME ROOM: the view from the window. numpy only; `room.py` takes the picture and `film.py` the sea mask from here.
The land is a height field, scanned in perspective from eye level; air comes in between with distance. Water reflects what is above it.
To view it alone:  `python landscape.py 0 .25 .5 .75 1`   ->  `trial/landscape.png`
"""
import os, sys, math, hashlib
import numpy as np

UZ, EYE_Z, EYE_DIST = 17.2, 1.5, 14.              # picture plane distance from the camera, eye level, eye height above the sea (m)
W, H = 1100, 977; PX = 9. / W                # texture 9 x 8 m; only the part visible through the window is computed, the rest extends from the edge
I0, I1, J0, J1 = 110, 870, 236, 778
A = ((np.arange(I0, I1) + .5) * PX / UZ).astype('f4'); B = ((6. - (np.arange(J0, J1) + .5) * 8. / H - EYE_Z) / UZ).astype('f4')     # tan(azimuth), tan(elevation)
HORIZON = int(np.argmax(B < 0)); SEA = (float(A[0] - PX / UZ / 2), float(A[-1] + PX / UZ / 2), 0., float(B[-1] - 4. / H / UZ))      # area covered by the live sea in `film.py`
SCALE_F = 2.                                   # texture is stored at 1/`SCALE_F` brightness; light intensity rises by the same ratio

def soft_step(a, b, x): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def mix(a, b, k): return a * (1 - k) + b * k
def srgb(h): c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]); return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype('f4')
def enc(c): c = np.clip(c, 0, 1); return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)

_G = np.stack([np.cos(np.arange(64) * math.pi / 32), np.sin(np.arange(64) * math.pi / 32)], 1).astype('f4')
def _summary(x, y, s):
    n = x * np.uint32(374761393) + y * np.uint32(668265263) + np.uint32((s * 1442695041) & 0xffffffff); n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177); return n ^ (n >> np.uint32(16))
def noise_at(x, y, s=0):
    """Gradient noise, about -1..1."""
    x, y = np.asarray(x, 'f4'), np.asarray(y, 'f4'); i, j = np.floor(x), np.floor(y); u, v = x - i, y - j; i, j = i.astype(np.int32).astype(np.uint32), j.astype(np.int32).astype(np.uint32); U = u * u * u * (u * (u * 6 - 15) + 10); V = v * v * v * (v * (v * 6 - 15) + 10)
    def k(a, b): g = _G[_summary(i + np.uint32(a), j + np.uint32(b), s) & np.uint32(63)]; return g[..., 0] * (u - a) + g[..., 1] * (v - b)
    p = k(0, 0); p += (k(1, 0) - p) * U; q = k(0, 1); q += (k(1, 1) - q) * U; p += (q - p) * V; return p * np.float32(1.5)
def fbm(x, y, n=5, s=0): return sum(noise_at(x * 2.03 ** i, y * 2.03 ** i, s + 7 * i) * np.float32(.5 ** i) for i in range(n))
def backrest(x, y, n=6, s=0):
    """Ridged noise 0..1: sharp crests, hollow gullies."""
    r, g, a, t = 0, 1., .5, 0
    for i in range(n): v = (1 - np.abs(noise_at(x * 2.07 ** i, y * 2.07 ** i, s + 5 * i))) ** 2; v = v * g; g = np.clip(v * 1.7, 0, 1); r = r + v * a; t += a; a *= .5
    return r / t
def cell(x, y, s=0):
    """Treetops: distance to the nearest trunk and that tree's own number."""
    i, j = np.floor(x), np.floor(y); width, who = np.full(x.shape, 9., 'f4'), np.zeros(x.shape, 'f4')
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            h = _summary((i + a).astype(np.int32).astype(np.uint32), (j + b).astype(np.int32).astype(np.uint32), s); px, py, r = (h & np.uint32(1023)) / np.float32(1023), ((h >> np.uint32(10)) & np.uint32(1023)) / np.float32(1023), ((h >> np.uint32(20)) & np.uint32(1023)) / np.float32(1023)
            d = np.hypot(x - i - a - .15 - .7 * px, y - j - b - .15 - .7 * py) / (.75 + .4 * r); m = d < width; width = np.where(m, d, width); who = np.where(m, r, who)
    return width, who

_K = {}
def field():
    """Everything independent of `kk` is computed once."""
    if _K: return _K
    pathway = os.path.join(os.environ.get('CACHE_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trial', 'cache_dir')), 'landscape_' + hashlib.blake2b(open(os.path.abspath(__file__), 'rb').read().split(b'# --- field ' + b'end_mark')[0], digest_size=8).hexdigest() + '.npz')
    if os.path.exists(pathway):
        try: _K.update(np.load(pathway)); return _K
        except Exception: _K.clear()
    D = np.r_[np.geomspace(98, 2600, 800), np.linspace(2606, 7000, 330)[1:], np.linspace(7000, 15000, 400)[1:]].astype('f4')[:, None]; X, Y = A[None] * D, D + 0 * A[None]; n1, n2 = 800, 800 + 329
    uz = np.zeros(X.shape, 'f4'); x, y = X[n2 - 40:], Y[n2 - 40:]; r = backrest(x / 3900 + 3.3, y / 3900 + .7, 8, 11); formant = sum(h * np.exp(-(((x - c * d) / w) ** 2 + ((y - d) / w) ** 2) ** .52) for c, d, h, w in ((.150, 10800, 1500, 1500), (.305, 11600, 1290, 1350), (.236, 12800, 620, 1200), (.43, 11000, 1100, 1500), (.03, 12500, 900, 1500)))
    uz[n2 - 40:] = (formant * (.33 + .36 * r) + 125 * r) * soft_step(6700, 9000, y) * (1 - .6 * soft_step(13200, 15000, y))
    tp = ((uz - EYE_DIST) / D).max(0); tp = np.convolve(np.pad(tp, 60, mode='edge'), np.hanning(121) / np.hanning(121).sum(), 'valid'); peak_fn = lambda c, w: np.exp(-(np.hypot(A - c, .007) - .007) / w)
    uz *= ((.054 + .060 * peak_fn(.187, .036) + .048 * peak_fn(.293, .033) + .022 * peak_fn(.10, .03) + .020 * peak_fn(.385, .03)) / tp).astype('f4')[None]        # two pointed peaks with a saddle between: the silhouette reads in the window
    middle = np.zeros(X.shape, 'f4'); x, y = X[n1 - 160:n2 + 60], Y[n1 - 160:n2 + 60]; e = soft_step(1700, 3000, y) * (1 - soft_step(6600, 7400, y)); middle[n1 - 160:n2 + 60] = e * (backrest(x / 1500 + 1.4, y / 1900 + 4.2, 5, 31) * (118 + 66 * soft_step(2800, 6200, y)) + 24 * fbm(x / 210, y / 210, 4, 37) + 5.5 * np.abs(noise_at(x / 17, y / 26, 41)))
    x, y = X[:n1], Y[:n1]; collar_area = np.zeros(X.shape, 'f4'); ridge = 13 * fbm(x / 420 + 5.2, y / 520, 3, 51) + 20 * soft_step(500, 2300, y); collar_area[:n1] = 2.2 + 1.1 * fbm(x / 60 + 1.7, y / 90, 3, 53) * soft_step(120, 260, y) + ridge * soft_step(260, 900, y)
    e = -12. / y; outside = np.ones(X.shape, 'f4'); outside[:n1] = np.clip(.95 - .74 * np.where(e < -.052, (-.052 - e) / .050, (e + .052) / .046) + .13 * fbm(x / 70 + 3.1, y / 130, 4, 57) * soft_step(100, 170, y) - .10 * (x / y - .23) / .17, .03, .972)
    clump = np.zeros(X.shape, 'f4'); clump[:n1] = soft_step(-.16, .10, fbm(x / 95 + 2.2, y / 150, 3, 61) + .10 + .25 * soft_step(1200, 2400, y)); d, who = cell(x / 9.5, y / 9.5, 71); d2, who2 = cell(x / 4.1, y / 4.1, 73)
    tree = np.zeros(X.shape, 'f4'); tree[:n1] = clump[:n1] * soft_step(400, 520, y) * ((6.5 + 5 * who) * np.sqrt(np.clip(1 - d * d, 0, 1)) + 1.6 * np.sqrt(np.clip(1 - d2 * d2, 0, 1)))
    tone = np.zeros(X.shape, 'f4'); tone[:n1] = who * .7 + who2 * .3; tone[n1:] = .5 + .5 * noise_at(X[n1:] / 60, Y[n1:] / 90, 81); cloud = soft_step(-.30, .22, fbm(X / 900 + .4, Y / 1500 + 2.1, 3, 91)); speckle = fbm(X / 340, Y / 340, 4, 95); grass = np.zeros(X.shape, 'f4'); grass[:n1] = .5 * fbm(x / 9, y / 22, 4, 97) + .35 * fbm(x / 45, y / 60, 3, 98)
    BB, AA = np.meshgrid(B, A, indexing='ij'); bx, by = AA * 9, np.maximum(BB, 0) ** .8 * 30; bu = fbm(bx, by, 6, 3); bu2 = fbm(bx - .12, by + .20, 6, 3)
    _K.update(bu=bu, bu2=bu2, fine=fbm(AA * 9, BB * 95, 4, 21), D=D, X=X, uz=uz, middle=middle, collar_area=collar_area, drawn_out=outside, tree=tree, clump=clump, tone=tone, cloud=cloud, speckle=speckle, grass=grass); os.makedirs(os.path.dirname(pathway), exist_ok=True); g = pathway[:-4] + f'.{os.getpid()}.npz'; np.savez(g, **_K)
    try: os.replace(g, pathway)
    except OSError: pass
    return _K
# --- end of field

SUN_DIR = np.array([-.66, -.42, .50], 'f4'); SUN_DIR /= np.linalg.norm(SUN_DIR)          # toward the sun for the land: from the left, as in the room
BUILD_RNG = np.random.default_rng(12); _d = np.arange(512) / 512
def _trees():
    """Near trees: (azimuth, distance, height, radius, type, seed). Sorted far to near."""
    r = np.random.default_rng(8); L = []
    for i in range(84):                      # clumps on both sides in front, open in the middle
        d = 128 + 330 * r.random() ** 1.5; a = r.uniform(.035, .44); ac = math.exp(-((a - .245) / .055) ** 2)
        if d < 230 and r.random() < ac * 1.25: continue
        b = r.uniform(6.5, 11.) * (1 - .25 * ac); L.append((a, d, b, b * r.uniform(.44, .60), 0, i))
    for i in range(46): d = 122 + 240 * r.random() ** 1.3; b = r.uniform(1.6, 3.6); L.append((r.uniform(.035, .44), d, b, b * r.uniform(.7, 1.1), 0, 200 + i))      # shrub
    for a, d, b in ((.1535, 262, 16.5), (.1715, 238, 19.5), (.289, 300, 13.), (.3115, 252, 17.5), (.3265, 272, 14.5)): L.append((a, d, b, 1.75, 1, int(a * 1e4)))
    return sorted(L, key=lambda q: -q[1])
TREES = _trees(); STAINS = None

def evened(kk):
    """Equalizes the speed of change: a curve measured so the picture changes by the same amount per second throughout."""
    return float(np.interp(kk, PACE[0], PACE[1]))
PACE = ([0, .061, .107, .149, .191, .246, .279, .319, .372, .431, .504, .579, .661, .736, .798, .851, .894, .928, .954, .975, .989, 1],
       [0, .182, .303, .394, .455, .515, .545, .576, .606, .636, .667, .697, .727, .758, .788, .818, .848, .879, .909, .939, .970, 1])

MASK = SKY_MASK = None
def mask():
    """Where the sea shows in the last drawn picture; half resolution."""
    m = MASK[HORIZON:]; m = m[:len(m) // 2 * 2]; m = (m[::2] + m[1::2]) / 2; m = (m[:, ::2] + m[:, 1::2]) / 2; return np.repeat(m[..., None], 3, 2).astype('f2')

def sky_mask():
    """Where the sky shows in the last drawn picture. Same axes as `film.py`: x `SEA` bounds, y = 0.5 - tan(elevation) / 0.36"""
    y = np.linspace(.18, -.18, 540); j = np.interp(-y, -B, np.arange(len(B))); i0 = np.clip(j.astype(int), 0, len(B) - 2); f = (j - i0)[:, None]; m = (SKY_MASK[i0] * (1 - f) + SKY_MASK[i0 + 1] * f) * (y >= B[-1])[:, None]; return np.repeat(m[..., None], 3, 2).astype('f2')

def haze(kk): return .25 + (.046 - .25) * float(soft_step(0, .85, evened(kk)))      # per km

def landscape(kk, whole=True, q=None):
    """HDR picture and sea mask. `kk`: 0 open sea ... 1 snowy mountains and forest."""
    global STAINS, MASK, SKY_MASK
    K = field(); q = evened(kk) if q is None else q; D, X = K['D'], K['X']; nx, ny = len(A), len(B); g1, g2, g3 = float(soft_step(0, .80, q)), float(soft_step(.10, .95, q)), float(soft_step(.12, 1., q)); right = (.41 - A[None]) / .35
    z = K['uz'] * (.30 + .70 * g1) - (1 - g1) * 420 * (D > 6600); z = np.where(D > 6600, np.maximum(z, -30), 0) + K['middle'] * (.25 + .75 * g2) - (1 - g2) * (95 + 95 * right) * soft_step(1500, 2400, D) * (1 - soft_step(7000, 7600, D))
    near = np.maximum(K['collar_area'], .5) * (1 - (1 - g3) / (1 - np.minimum(K['drawn_out'], .98))) * (D < 2600); z = z + near + K['tree'] * float(soft_step(.0, .9, g3)) * soft_step(.1, 1.6, near) - 4 * (D >= 2600) * (1 - g2)
    black_mask = z > 0; zz = np.maximum(z, 0); b = (zz - EYE_DIST) / D; m = np.maximum.accumulate(b, 0); of = np.arange(nx, dtype='f8') * 4
    nth = np.searchsorted((m.astype('f8') + of).T.ravel(), (B[::-1, None].astype('f8') + of).T.ravel()).reshape(nx, ny).T[::-1] - np.arange(nx) * len(D); sky = nth >= len(D); i = np.clip(nth, 1, len(D) - 1); J = np.broadcast_to(np.arange(nx), i.shape); b0, b1 = b[i - 1, J], b[i, J]; f = np.clip((B[:, None] - b0) / np.maximum(b1 - b0, 1e-9), 0, 1)
    al = lambda T: T[i - 1, J] * (1 - f) + T[i, J] * f; Dp = D[:, 0][i - 1] * (1 - f) + D[:, 0][i] * f; zx = np.gradient(z, axis=1) / np.gradient(A)[None] / D; zy = np.gradient(z, D[:, 0], axis=0) - A[None] * zx; Z, zx, zy = al(z), al(zx), al(zy); su = (Z <= .05) & ~sky; n = np.sqrt(1 + zx * zx + zy * zy); ndl = np.clip((-zx * SUN_DIR[0] - zy * SUN_DIR[1] + SUN_DIR[2]) / n, 0, 1); is_far = Dp > 6000; ndl = np.where(is_far, np.clip((zx * .88 + zy * .30 + .36) / n, 0, 1) ** 1.15 * 1.12, ndl); eg = np.sqrt(zx * zx + zy * zy)
    # sky: color opening toward the horizon, clouds flattening when low
    BB, AA = np.meshgrid(B, A, indexing='ij'); uf = mix(srgb('#efdcbc'), srgb('#dfe6ea'), q) * .80; upper = mix(srgb('#5c9dcb'), srgb('#4f86ba'), q) * .84; c = uf + soft_step(-.01, .165, BB)[..., None] * (upper - uf); shine = np.exp(-(((AA - .10) / .17) ** 2 + ((BB - .16) / .13) ** 2)); c = c * (1 + .30 * shine[..., None] * mix(np.array([1., .85, .6], 'f4'), np.array([.5, .5, .5], 'f4'), q))
    bu, bu2 = K['bu'], K['bu2']; pure_col = c; d = soft_step(-.10, .75, bu + .06) * soft_step(.004, .05, BB); light_up = np.clip(.80 + .75 * (bu - bu2), .55, 1.2)[..., None]; c = c + d[..., None] * .62 * (1 - .80 * float(soft_step(.30, .80, q))) * (.86 * mix(np.array([1.06, .99, .88], 'f4'), np.array([1.03, 1.03, 1.04], 'f4'), q) * light_up - c)
    # land
    T, KU, BL, BE = al(K['tone']), al(K['clump']), al(K['cloud']), al(K['speckle']); gk = (T - .5)[..., None]; forest = mix(srgb('#3f5a2c'), srgb('#5d7434'), np.clip(T, 0, 1)[..., None]) * (1 + .5 * gk); meadow = mix(srgb('#5f7f38'), srgb('#a3a653'), soft_step(-.45, .60, BE + .8 * (T - .5) * (Dp < 2600))[..., None]); rock = srgb('#8b857c') * (1 + .22 * BE[..., None]); blend = np.array([.86, .89, .95], 'f4')
    nearest = Dp < 2600; r = np.where(nearest[..., None], mix(meadow * (.86 + .5 * al(K['grass']))[..., None], forest, (KU * soft_step(380, 520, Dp))[..., None]), forest * .92); yk = Z + 120 * BE; r = mix(r, rock, (soft_step(210, 330, yk) * (Dp > 6000) + .55 * soft_step(.8, 1.3, eg) * (Dp > 6000)).clip(0, 1)[..., None]); r = mix(r, blend, (soft_step(300, 520, yk + 160 * (ndl - .5)) * soft_step(1.25, .62, eg) * (Dp > 6000))[..., None]); r = mix(r, srgb('#d3c39a'), ((1 - soft_step(.10, .75, Z)) * soft_step(900, 300, Dp) * .75)[..., None])
    sunlight_col = np.array([1.95, 1.70, 1.32], 'f4'); chest_pt = np.array([.34, .44, .58], 'f4'); shadows = (.24 + .76 * BL); L = r * (sunlight_col * (ndl * shadows)[..., None] + chest_pt * ((.55 + .45 / n) * np.where(is_far, .62, .8))[..., None])
    be = (mix(np.array([.22, .25, .30]), np.array([.034, .046, .068]), soft_step(0, .85, q)) / 1000).astype('f4'); air = mix(uf, pure_col, .72) * mix(.98, .93, q); FADE = lambda dd: np.exp(-be * dd[..., None]); t = FADE(Dp); kr = L * t + air * (1 - t); c = np.where((sky | su)[..., None], c, kr)
    # water: broken reflection of the picture above and the color below. Waves and glints are live in `film.py`.
    horizon = int(np.argmin(np.abs(B))); side = 0
    for s_, w in ((.5, .22), (1., .24), (1.7, .2), (2.8, .18), (4.4, .16)): side = side + w * c[np.clip((horizon - (np.arange(ny) - horizon) * s_ - 2).astype(int), 0, horizon - 1)]
    cs = np.cumsum(np.pad(np.pad(side, ((0, 0), (20, 20), (0, 0)), mode='edge'), ((0, 0), (1, 0), (0, 0))), 1, dtype='f8'); side = ((cs[:, 41:] - cs[:, :-41]) / 41).astype('f4')
    R = EYE_DIST / np.maximum(-BB, 1e-4); fr = .07 + .50 * np.exp(-(-BB / .034)); sea_map = mix(srgb('#1c6d94'), srgb('#3f7672'), soft_step(.3, .8, q)) * .92 * (1 + .10 * K['fine'])[..., None]; sr = side * np.array([.62, .78, .92], 'f4') * fr[..., None] + sea_map * (1 - fr)[..., None]; t = FADE(np.minimum(R, 20000)); sr = sr * t + air * (1 - t); c = np.where(su[..., None], sr, c); mas = su.astype('f4'); gm = sky.astype('f4')
    # near trees: leaf clumps one by one, far to near
    if STAINS is None: u = np.arange(512, dtype='f4'); STAINS = fbm(u[None] / 9., u[:, None] / 9., 3, 5)
    if g3 > .02:
        sg = np.array([-.70, .52, .49]); br = _d_compute = None
        for a, dd, extent, yr, kind, seed_i in TREES:
            ki = int(np.clip(np.searchsorted(A, a), 1, nx - 1)); kd = int(np.searchsorted(D[:, 0], dd)); zy_in = float(near[kd, ki]); growth = float(soft_step(.1, 2.0, zy_in)) * float(soft_step(.10, 1., g3))
            if growth < .03: continue
            r_ = np.random.default_rng(seed_i); scaled = UZ / dd / PX; cx = (a * UZ) / PX - I0; tb = ((6. - EYE_Z) - (zy_in - EYE_DIST) / dd * UZ) / (8. / H) - J0; N = 46 if kind == 0 else 58; tt = np.exp(-be * dd); re = srgb('#465f33') * r_.uniform(.70, 1.12) * np.array([r_.uniform(.85, 1.25), 1, .9], 'f4') if kind == 0 else srgb('#2f4a2c') * r_.uniform(.85, 1.1)
            u = r_.normal(size=(N, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); de = r_.uniform(.55, .95, N) if kind == 0 else r_.uniform(.3, .9, N); px_, py_, pz_ = u[:, 0] * de, u[:, 1] * de, -np.abs(u[:, 2]) * de; ro = r_.uniform(.28, .44, N); o = np.argsort(-pz_ if False else pz_ * -1)[::1]
            if kind == 1: h_ = r_.uniform(0, 1, N); vary = np.sin(np.clip(h_ * .93 + .07, 0, 1) ** .62 * math.pi) ** .75; fi = r_.uniform(0, 2 * math.pi, N); px_, pz_ = np.cos(fi) * vary * .62, np.sin(fi) * vary * .62; ro = r_.uniform(.42, .62, N) * (.35 + .65 * vary)
            for mx, my, rx, ry, al0, L0 in ((cx + extent * .62 * growth * scaled, tb + .3 * growth * scaled, extent * .85 * growth * scaled, .85 * yr * growth * scaled * EYE_DIST / dd + 1.2, .62, srgb('#2c3a22') * .8), (cx, tb - extent * .2 * growth * scaled, .30 * growth * scaled + .4, extent * .24 * growth * scaled + .4, .9, srgb('#3a2c20'))):
                x0, x1, y0, y1 = max(int(mx - 1.4 * rx - 1), 0), min(int(mx + 1.4 * rx + 2), nx), max(int(my - 1.4 * ry - 1), 0), min(int(my + 1.4 * ry + 2), ny)
                if x1 > x0 and y1 > y0: alpha_part = al0 * soft_step(1.35, .45, np.sqrt((((np.arange(x0, x1) - mx) / rx) ** 2)[None] + (((np.arange(y0, y1) - my) / ry) ** 2)[:, None])).astype('f4'); P = c[y0:y1, x0:x1]; P += (L0 * tt + air[y0:y1, x0:x1] * (1 - tt) - P) * alpha_part[..., None]
            for k in np.argsort(pz_):
                if kind == 0: X_, Y_, rr = px_[k] * yr, extent * .56 + py_[k] * extent * .47, ro[k] * yr; nu = np.array([px_[k], py_[k], abs(pz_[k])])
                else: X_, Y_, rr = px_[k] * yr, h_[k] * extent, ro[k] * yr; nu = np.array([px_[k] * 1.3, .12, abs(pz_[k])])
                ex, ey = (1., .92) if kind == 0 else (.8, 1.9); mx, my, rx, ry = cx + X_ * growth * scaled, tb - Y_ * growth * scaled, max(rr * growth * scaled * ex, .6), max(rr * growth * scaled * ey, .6); x0, x1, y0, y1 = int(mx - 1.3 * rx - 1), int(mx + 1.3 * rx + 2), int(my - 1.3 * ry - 1), int(my + 1.3 * ry + 2); x0, x1, y0, y1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
                if x1 <= x0 or y1 <= y0: continue
                sx, sy = int(r_.integers(0, 300)), int(r_.integers(0, 300)); uu = (np.arange(x0, x1, dtype='f4') - mx)[None] / rx; vv = -(np.arange(y0, y1, dtype='f4') - my)[:, None] / ry; le = STAINS[sy:sy + y1 - y0, sx:sx + x1 - x0]
                if le.shape != (y1 - y0, x1 - x0): continue
                rr2 = uu * uu + vv * vv; alpha_part = soft_step(1.08, .62, np.sqrt(rr2) + .42 * le); w_ = np.sqrt(np.clip(1 - rr2, 0, 1)); la = np.clip((uu * .55 + nu[0] * .8) * sg[0] + (vv * .55 + nu[1] * .8) * sg[1] + (w_ * .5 + nu[2] * .55) * sg[2] + .30 * le, 0, 1.3); ka = .42 + .58 * np.clip(.55 + .5 * nu[1] + .25 * vv, 0, 1)
                L = re * (sunlight_col * (la * .92)[..., None] + chest_pt * ka[..., None] * .62); L = L * tt + air[y0:y1, x0:x1] * (1 - tt); P = c[y0:y1, x0:x1]; P += (L - P) * alpha_part[..., None]; mas[y0:y1, x0:x1] *= 1 - alpha_part; gm[y0:y1, x0:x1] *= 1 - alpha_part
    # sailboat: slowly sails away, shrinks, ends up behind the growing headland
    s_ = 1 - float(soft_step(.0, .44, kk))
    if s_ > .02:
        bo = .052 * (.30 + .70 * s_); far_blur = 900 + 5200 * (1 - s_); front_mask = np.where(sky | su, 1., Dp > far_blur); xx, yy = AA - .176 - .034 * (1 - s_), BB + .0040 * (.35 + .65 * s_); yy = yy / bo; xx = xx / bo; ke = .035 / (.4 + .6 * s_); inner = lambda v: soft_step(-ke, ke, v)
        vest = inner(xx + .02) * inner(.40 * np.clip(1 - yy / .98, 0, 1) ** .8 - xx - 9 * (yy >= .98)) * inner(yy - .07); on = inner(-.05 - xx) * inner(xx + .30 * np.clip(1 - yy / .8, 0, 1)) * inner(yy - .08) * (yy < .8); trunk_fade = inner(.34 - np.abs(xx + .02) + .45 * yy) * inner(yy + .035) * inner(.06 - yy); t = FADE(np.full(AA.shape, far_blur, 'f4')) * (.25 + .75 * min(s_ * 2.2, 1))
        for alpha_part, L in ((np.maximum(vest, on), srgb('#c9552c')[None, None] * (1.12 - .85 * np.clip(xx + .15, 0, .5) + .12 * np.sin(yy * 30))[..., None]), (trunk_fade, srgb('#5b3524')[None, None] * np.ones(AA.shape + (1,), 'f4'))): c = c + (L * t + air * (1 - t) - c) * (alpha_part * front_mask * (.35 + .65 * min(s_ * 2, 1)))[..., None]; mas = mas * (1 - alpha_part)
        ya = np.exp(-((xx + .0 - .05 * np.sin(yy * 26)) / .22) ** 2) * soft_step(-1.1, -.05, yy) * (yy < -.03) * .34 * s_; c = c + (srgb('#a8482a') * .75 - c) * ya[..., None]
    # far, out of focus: the circle of light of a lens not focused on the window
    c = circle(c, 2.3); mas = MASK = circle(mas[..., None], 2.3)[..., 0]; SKY_MASK = circle(gm[..., None], 2.3)[..., 0]
    if not whole: return c, mas
    c = enc(np.maximum(c, 0) / SCALE_F); return np.pad(c, ((J0, H - J1), (I0, W - I1), (0, 0)), mode='edge')

def circle(c, r):
    n = int(math.ceil(r)); g = np.pad(c, ((n, n), (n, n), (0, 0)), mode='edge'); y = 0; t = 0
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            w = min(max(r + .5 - math.hypot(i, j), 0), 1)
            if w > 0: y = y + g[n + i:n + i + c.shape[0], n + j:n + j + c.shape[1]] * np.float32(w); t += w
    return y / t

if __name__ == '__main__':
    import cv2, time
    ks = [float(x) for x in sys.argv[1:]] or [0, .25, .5, .75, 1]; L = []; t0 = time.time(); field(); print(f'field {time.time() - t0:.1f} s')
    for k in ks: t0 = time.time(); c, m = landscape(k, False); print(f'{k:.2f}  {time.time() - t0:.2f} s  brightness {c.mean():.2f}  sea {m.mean():.2f}'); L.append(enc(1 - np.exp(-1.35 * c)))
    D_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trial'); os.makedirs(D_, exist_ok=True); s = min(3, len(L)); L += [L[0] * 0] * (-len(L) % s); cv2.imwrite(os.path.join(D_, 'landscape.png'), (np.vstack([np.hstack(L[i:i + s]) for i in range(0, len(L), s)])[..., ::-1] * 255).astype(np.uint8))
