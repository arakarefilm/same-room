"""SAME ROOM: parquet, coffee table and what is on it, console and what is on it, plant, geranium, slippers, calendar."""
from kit import *
from kit import _sm, _ellipsoid, _capsule
from wood import wood

# ---------------------------------------------------------------- small helpers
def meshes_net(label, pieces, m, **k):
    """Merges (V, F, uv) parts into a single mesh; quad faces."""
    V, F, U, n = [], [], [], 0
    for v, f, u in pieces: V.append(v); F.append(f + n); U.append(u); n += len(v)
    return net(label, np.concatenate(V), np.concatenate(F), m, uv=np.concatenate(U), **k)

def round_frame(cx, cz, w, h, r, y, n=8):
    """Rounded rectangle line in the x-z plane."""
    P = []
    for i, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = np.linspace(0, pi / 2, n) + i * pi / 2; P += [[cx + sx * (w / 2 - r) + r * cos(q), y, cz + sz * (h / 2 - r) + r * sin(q)] for q in a]
    P = np.array(P); Q = []
    for i in range(len(P)):                       # subdivide straight edges too: keeps tube tangents from breaking
        a, b = P[i], P[(i + 1) % len(P)]; k = max(int(np.linalg.norm(b - a) / .012), 1); Q += [a + (b - a) * j / k for j in range(k)]
    return np.array(Q)

# ---------------------------------------------------------------- lace: real thread
_LACE = None
def lace_paths():
    """Thread paths (xy) of a crochet motif of unit radius."""
    global _LACE
    if _LACE is not None: return _LACE
    Y = []
    def hoop(r, n=400, wave=0., k=0): a = np.linspace(0, 2 * pi, n); R = r + wave * np.abs(np.sin(a * k / 2)); Y.append(np.stack([R * np.cos(a), R * np.sin(a)], 1))
    def droplet(r0, r1, a0, vary, n=40):
        q = np.linspace(0, 2 * pi, n); r = r0 + (r1 - r0) * (1 - np.cos(q)) / 2; a = a0 + vary * np.sin(q) * (.35 + .65 * (1 - np.cos(q)) / 2); Y.append(np.stack([r * np.cos(a), r * np.sin(a)], 1))
    hoop(.06, 80); hoop(.09, 120)
    for i in range(8): droplet(.085, .25, i * pi / 4, .28)
    hoop(.255, 260); hoop(.278, 260); hoop(.278, 500, .095, 18); hoop(.385, 400)
    for i in range(36): a = i * pi / 18; Y.append(np.array([[cos(a), sin(a)]]) * np.linspace(.39, .52, 12)[:, None]); droplet(.41, .5, a + pi / 36, .022, 24)
    hoop(.525, 500); hoop(.55, 500)
    for i in range(14): a = i * 2 * pi / 14; droplet(.56, .8, a, .17, 60); droplet(.6, .74, a, .085, 40); droplet(.55, .66, a + pi / 14, .06, 30)
    hoop(.77, 700, .045, 28); hoop(.82, 700)
    for r, g in ((.82, .17), (.82, .125), (.82, .075)): hoop(r, 900, g, 28)
    for i in range(28): a = i * pi / 14; Y.append(np.array([[cos(a), sin(a)]]) * np.linspace(.82, .99, 16)[:, None])
    _LACE = Y; return Y

def lace_thread(label, R, pair_up, m, thick=.0009):
    """Builds the paths as two-ply twisted thread. `pair_up`: (n,2) meters -> (n,3)."""
    K, pieces = 64, []
    for i, pathway in enumerate(lace_paths()):
        p = pathway * R; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); s = np.arange(0, L[-1], .0013)
        p = np.stack([np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])], 1); c = pair_up(p)
        T = unit_vec(np.gradient(c, axis=0)); B = unit_vec(np.cross([0, 0, 1.], T)); N = np.cross(T, B)
        for coat in (0, pi):
            fz = s / .0068 * 2 * pi + coat + i; q = c + .00075 * (np.cos(fz)[:, None] * B + np.sin(fz)[:, None] * N)
            for j in range(0, len(q) - 1, K - 1):
                d = q[j:j + K]; pieces.append(np.concatenate([d, np.repeat(d[-1:], K - len(d), 0)]))
    strand(label, np.array(pieces), thick, m)

def cotton():
    s = M('cotton', paint_color=srgb('#f0e7d2'), rough=.85, velvet=.25, reflect=.2); return s.m

# ---------------------------------------------------------------- parquet
_PARQUET = None
def parquet_net():
    global _PARQUET
    if _PARQUET is not None: return _PARQUET
    r = rs(5); V, F, P, U, T = [], [], [], [], []; b, x = .108, -2.8
    while x < 2.8:
        y = -6.5 - r.rand() * .9
        while y < 0:
            L = .75 + .55 * r.rand(); y1 = min(y + L, 0); a, c, i = .0007, .0013, len(V) * 8; q = np.array([[x, y, -c], [x + b, y, -c], [x + b, y1, -c], [x, y1, -c], [x + a, y + a, 0], [x + b - a, y + a, 0], [x + b - a, y1 - a, 0], [x + a, y1 - a, 0]]); m = q.mean(0)
            q[:, 2] += (q[:, 0] - m[0]) * r.normal(0, .0032) + (q[:, 1] - m[1]) * r.normal(0, .0005) + r.normal(0, .00012); V.append(q); of = r.rand(2) * 40
            F.append([i + 4, i + 5, i + 6, i + 7]); P += [[i, i + 1, i + 5, i + 4], [i + 1, i + 2, i + 6, i + 5], [i + 2, i + 3, i + 7, i + 6], [i + 3, i, i + 4, i + 7]]
            U.append(np.stack([q[:, 1] + of[0], q[:, 0] + of[1]], 1)); T.append(np.full(8, r.rand() * 2 - 1)); y = y1
        x += b
    _PARQUET = (np.concatenate(V), F, P, np.concatenate(U), np.concatenate(T)); return _PARQUET

def parquet(p):
    kk = p['parquet']; V, F, P, U, T = parquet_net()
    iz = ((-1.2, -1.85, .55), (-.55, -2.15, .5), (.55, -2.5, .8), (1.15, -.85, .5), (-.3, -3.2, .9), (1.9, -1.9, .6))
    m = wood('parquet', mix(srgb('#bd864c'), srgb('#6a4a35'), kk), mix(srgb('#6e3f1c'), srgb('#2a1b12'), kk), .34, coat=.14, roughness_noise='tone', dirty=.3, wear=iz)
    net('parquet', V, F, m, uv=U, flat=True, roughness_noise={'tone': T})
    chamfer = M('chamfer', paint_color=mix(srgb('#4a2a14'), srgb('#1c120b'), kk), rough=.8, reflect=.04).m          # matte joint chamfer: must not catch light and turn into a white line
    net('chamfer', V, P, chamfer, flat=True)
    net('lower', [[-3, -7, -.004], [3, -7, -.004], [3, .1, -.004], [-3, .1, -.004]], [[0, 1, 2, 3]], paint('seam', (.012, .008, .005), reflect=.05), flat=True)

# ---------------------------------------------------------------- plant
def leaf_material(kk):
    s = M('leaf'); uv = s.d('SeparateXYZ', {'Vector': s.uv()}); tip = s.roughness_noise('tip').outputs['Fac']; dry = s.roughness_noise('dry').outputs['Fac']
    n1 = s.noise_at(s.scaled(s.uv(), (2.5, 16, 1)), 1.6, 4, .6, .8); band = s.between(s.mat('SINE', s.mat('MULTIPLY_ADD', uv.outputs[1], 42., s.mat('MULTIPLY', n1, 9.))), -.2, .5)
    ko, ac = mix(srgb('#2c4a2f'), srgb('#24522b'), kk), mix(srgb('#7f9a6a'), srgb('#3f7a3c'), kk); c = s.blend(band, ko, ac)
    middle = s.mat('ABSOLUTE', s.mat('SUBTRACT', uv.outputs[0], .5))
    vein = s.between(s.mat('SINE', s.mat('MULTIPLY', uv.outputs[0], 88.)), .75, 1.)                            # fine longitudinal veins
    c = s.blend(s.mat('MULTIPLY', vein, .1 + .05 * kk), c, srgb('#93ab72'))
    ke = s.between(middle, .4, .47); c = s.blend(s.mat('MULTIPLY', ke, 1 - .85 * kk), c, srgb('#c9b860'))
    da = s.between(middle, .035, .0); c = s.blend(s.mat('MULTIPLY', da, .2 + .6 * kk), c, srgb('#9bb877'))
    dust = s.between(s.noise_at(s.near(), 24., 5, .65), .45, .72); c = s.blend(s.mat('MULTIPLY', dust, .14), c, srgb('#a9a58e'))
    nk = s.noise_at(s.near(), 75., 4, .65)                                                                       # dried tips
    start = s.mat('ADD', tip, s.mat('MULTIPLY', s.mat('SUBTRACT', nk, .5), .22)); ku = s.mat('MULTIPLY', s.between(start, .9, .93), dry)
    brass_yellow = s.mat('MULTIPLY', s.between(start, .84, .9), dry); c = s.blend(brass_yellow, c, srgb('#a89a3c')); c = s.blend(ku, c, s.blend(s.between(nk, .4, .65), srgb('#5e3f22'), srgb('#a8865a')))
    s.adjust(paint_color=c, rough=s.mat('MULTIPLY_ADD', dust, .2, .32), reflect=.45, normal=s.bump(s.mat('ADD', n1, s.mat('MULTIPLY', vein, .6)), .2, .0016))
    t = s.d('BsdfTranslucent', {'Color': c}); q = s.d('MixShader'); s.bond(.22, q.inputs[0]); s.t.links.new(s.b.outputs[0], q.inputs[1]); s.t.links.new(t.outputs[0], q.inputs[2]); s.t.links.new(q.outputs[0], s.o.inputs[0]); return s.m

def herb(p):
    kk = p['herb']; x, y = 2.33, -.62; ah = wood('stool', srgb('#8a5e36'), srgb('#43260f'), .42, 1.6); lathe('stool', curve_profile((0, .4), (.15, .4), (.158, .39), (.158, .372), (.15, .365), (0, .365)), ah, 48, (x, y, 0))
    for a in (.6, 2.7, 4.8): pipe('t_leg', [[x + .09 * cos(a), y + .09 * sin(a), .37], [x + .155 * cos(a), y + .155 * sin(a), 0]], [.016, .011], ah, 12)
    s = M('flowerpot'); e = s.noise_at(s.near(), 11., 6, .65); c = s.blend(s.between(e, .48, .72, 0, .55), srgb('#a85b37'), srgb('#cbb09a')); s.adjust(paint_color=c, rough=.88, normal=s.bump(s.noise_at(s.near(), 90., 4), .3, .002)); lathe('flowerpot', curve_profile((0, .0), (.075, 0), (.08, .01), (.1, .13), (.103, .15), n=6).tolist() + [[.115, .152], [.117, .185], [.108, .188], [.1, .165], [0, .162]], s.m, 64, (x, y, .4)); s = M('soil'); g = s.noise_at(s.near(), 130., 6, .7); s.adjust(paint_color=s.blend(g, (.012, .008, .005), (.07, .045, .028)), rough=1., normal=s.bump(g, 1., .008)); lathe('soil', [[0, .17], [.05, .172], [.104, .166]], s.m, 40, (x, y, .4))
    ym = leaf_material(kk); r = rs(21)
    for i in range(17):
        a = i * 2.39996 + r.normal(0, .15); q = i / 16; r0 = .015 + .045 * q; L = mix(.24 + .26 * (1 - q) + .08 * r.rand(), .5 + .34 * (1 - q) + .12 * r.rand(), kk); width = mix(.027 + .008 * r.rand(), .062 + .022 * r.rand(), kk); recline = mix(.08 + .16 * q, .22 + .42 * q, kk); fall_amt = mix(.05, 1.15 + .5 * r.rand(), kk); swirl = mix(.55, .15, kk) * r.normal(); m = 40; u = np.linspace(0, 1, m); aci = recline + fall_amt * u ** 1.7; du = L / (m - 1); R = r0 + np.cumsum(np.sin(aci)) * du; Z = .565 + np.cumsum(np.cos(aci)) * du; g0 = np.maximum(np.sin(np.clip(u, 0, 1) ** .55 * pi * .97), 0) ** .7; g1 = np.where(u < .6, .72 + .28 * u / .6, 1 - np.maximum((u - .6) / .4, 0) ** 2.2); w = width * mix(g1, g0 * (.18 + .82 * soft_step(0, .22, u)), kk); v = np.linspace(-1, 1, 13); X = np.zeros((m, 13, 3))
        for j in range(m):
            rad = np.array([cos(a), sin(a), 0]); tan = np.array([-sin(a), cos(a), 0]); b = swirl * u[j]; yn = tan * cos(b) + rad * sin(b); nn = np.array([cos(a) * cos(aci[j]), sin(a) * cos(aci[j]), -sin(aci[j])])
            ripple = .0075 * v ** 4 * np.sin(u[j] * 19 + i * 1.7 + v * 1.5)                                  # wavy, curled edge
            X[j] = np.array([x, y, 0]) + rad * R[j] + [0, 0, Z[j]] + np.outer(v * w[j], yn) - np.outer((1 - v ** 2) * w[j] * mix(.35, .22, kk), nn) + np.outer(.006 * kk * np.sin(u[j] * 15 + i) * np.abs(v) + ripple, nn)
        uvv = np.dstack(np.broadcast_arrays((v * .5 + .5)[None], (u * L + i)[:, None])); surface('leaf', X, ym, uvv, roughness_noise={'tip': np.repeat(u, 13), 'dry': np.full(m * 13, 1. if i % 5 in (1, 3) else 0.)})
    geranium(p)

# ---------------------------------------------------------------- geranium by the window (same throughout the film)
def geranium(p):
    o = np.array([1.57, .08, .992]); r = rs(33)
    s = M('tin'); P = s.d('SeparateXYZ', {'Vector': s.near()}); z = s.mat('SUBTRACT', P.outputs[2], float(o[2]))
    n = s.noise_at(s.near(), 34., 6, .68); n2 = s.noise_at(s.near(), 190., 4, .7)
    label_mat = s.mat('MULTIPLY', s.between(z, .033, .035), s.between(z, .083, .085, 1., 0.)); line = s.mat('MULTIPLY', s.between(z, .040, .041), s.between(z, .046, .047, 1., 0.))
    c = s.blend(label_mat, srgb('#5d8985'), srgb('#d5c49c')); c = s.blend(line, c, srgb('#9a4a32'))
    c = s.blend(s.mat('MULTIPLY', s.between(s.noise_at(s.near(), 14., 5, .6), .45, .68), .55), c, srgb('#b9b8a8'))                   # faded in the sun
    border = s.mat('MAXIMUM', s.between(z, .022, .0), s.between(z, .098, .12))
    rust = s.between(s.mat('MULTIPLY_ADD', border, .17, s.mat('MULTIPLY_ADD', n2, .25, n)), .72, .79)
    c = s.blend(rust, c, s.blend(n2, srgb('#4a230f'), srgb('#a05a28')))
    s.adjust(paint_color=c, rough=s.mat('MULTIPLY_ADD', rust, .45, .36), metal=s.mat('MULTIPLY_ADD', rust, -.3, .35), normal=s.bump(s.mat('MULTIPLY', rust, n2), .5, .0012))
    pr = [[0, 0], [.051, 0], [.0565, .003], [.0565, .008], [.0538, .012]]
    for h in (.026, .093): pr += [[.0538, h - .005], [.0556, h - .002], [.0538, h + .001], [.0556, h + .004], [.0538, h + .007]]
    pr += [[.0538, .112], [.0575, .115], [.0575, .12], [.0545, .12], [.0525, .114], [.052, .1], [0, .1]]
    lathe('tin', pr, s.m, 72, o)
    t = M('s_soil'); g = t.noise_at(t.near(), 140., 6, .7); t.adjust(paint_color=t.blend(g, (.012, .008, .005), (.075, .048, .03)), rough=1., normal=t.bump(g, 1., .007)); lathe('s_soil', [[0, .111], [.025, .109], [.0525, .105]], t.m, 40, o)

    def transparent_mat(label, paint_color, rough, ratio, vein=False):
        s = M(label); c = paint_color
        if vein:
            x, y = [s.d('SeparateXYZ', {'Vector': s.uv()}).outputs[i] for i in (0, 1)]                              # uv: radius (0..1), angle
            c = s.blend(s.noise_at(s.near(), 30., 4, .6), np.asarray(paint_color) * .75, np.asarray(paint_color) * 1.35)
            ring = s.mat('MULTIPLY', s.between(x, .4, .55), s.between(x, .62, .76, 1., 0.)); c = s.blend(s.mat('MULTIPLY', ring, .55), c, srgb('#3d3a1c'))
            d = s.between(s.mat('SINE', s.mat('MULTIPLY', y, 11.)), .93, 1.); c = s.blend(s.mat('MULTIPLY', d, .35), c, srgb('#a9bd6a'))
        s.adjust(paint_color=c, rough=rough, velvet=.2, reflect=.3)
        tr = s.d('BsdfTranslucent', {'Color': c}); q = s.d('MixShader'); s.bond(ratio, q.inputs[0]); s.t.links.new(s.b.outputs[0], q.inputs[1]); s.t.links.new(tr.outputs[0], q.inputs[2]); s.t.links.new(q.outputs[0], s.o.inputs[0]); return s.m
    make_mat = transparent_mat('s_leaf', srgb('#4f7d2c'), .6, .42, True); stem = M('s_stem', paint_color=srgb('#6f8440'), rough=.7).m
    flower_mats = [transparent_mat('s_flower%d' % i, srgb(h), .55, .3) for i, h in enumerate(('#c4141c', '#a80c17', '#d8262a'))]

    def leaf(c, R, n_, turning):
        """Round, lobed leaf notched at the stem; `n_` is the direction the face looks."""
        nn = unit_vec(np.asarray(n_, float)); e1 = unit_vec(np.cross(nn, [0, .2, 1.])); e2 = np.cross(nn, e1)
        th = np.linspace(-pi, pi, 57) ; q = np.linspace(0, 1, 7)[:, None]
        kr = R * (1 + .075 * np.abs(np.cos((th) * 4.5)) - .06) * (1 - .62 * np.exp(-((np.abs(th) - pi) / .28) ** 2))
        rr = q * kr[None]; a = th[None] + turning
        rise = R * (.3 * q ** 2 + .07 * q ** 2 * np.sin(th * 7)[None] + .03 * q * np.sin(th * 14)[None])
        X = c + (rr * np.cos(a))[..., None] * e1 + (rr * np.sin(a))[..., None] * e2 + rise[..., None] * nn
        surface('s_make', X, make_mat, np.dstack(np.broadcast_arrays(q, th[None])))

    def body(a, b, k):
        middle = (a + b) / 2 + [(b - a)[0] * k, (b - a)[1] * k, .025]
        pipe('s_body', curve_profile(a, middle, b, n=8), np.linspace(.0028, .0015, 17), stem, 7)

    root = o + [0, 0, .105]
    for i in range(19):
        a = i * 2.39996 + r.normal(0, .2); d = .025 + .055 * r.rand(); h = .125 + .09 * r.rand() + (.025 if d < .045 else 0)
        c = o + [d * cos(a) * 1.15, d * sin(a) * .65 - .008, h]
        body(root + [.018 * cos(a), .018 * sin(a), 0], c, .12)
        leaf(c, .025 + .012 * r.rand(), [.6 * cos(a) + r.normal(0, .2), -.55 + .4 * sin(a), .75], r.rand() * 2 * pi)
    for k, (bx, by, bz, br) in enumerate(((-.035, -.02, .29, .03), (.045, -.005, .262, .026), (.008, .012, .312, .022))):
        m = o + [bx, by, bz]; body(root + [bx * .25, by * .25, 0], m - [0, 0, br * .55], .2)
        for j in range(30):
            d = unit_vec(r.normal(size=3) + [0, -.45, .5]); c = m + d * br * (.75 + .3 * r.rand()) * [1, 1, .72]
            pipe('s_stalk', [m - [0, 0, br * .5], c - d * .002], [.0009, .0006], stem, 4)
            e1 = unit_vec(np.cross(d, [.1, .3, 1.])); e2 = np.cross(d, e1); a0 = r.rand() * 7; rp = .0078 + .0022 * r.rand()
            for t_ in range(5):
                a = a0 + t_ * 2 * pi / 5; u1 = e1 * cos(a) + e2 * sin(a); u2 = -e1 * sin(a) + e2 * cos(a)
                q = np.linspace(0, 1, 5); vary = rp * .62 * np.sin(q * pi * .78 + .12)
                X = c + (q * rp)[:, None, None] * u1 + np.linspace(-1, 1, 3)[None, :, None] * vary[:, None, None] * u2 + (q ** 2 * rp * .28)[:, None, None] * d
                surface('s_petal_part', X, flower_mats[(k + j) % 3])

# ---------------------------------------------------------------- coffee table and top
def side_table(p):
    kk, kb = p['side_table'], p['glass_cup']; X = SIDE_TABLE; m = wood('side_table', mix(srgb('#86522a'), srgb('#bd8e58'), kk), mix(srgb('#31170a'), srgb('#6e4a26'), kk), .25, 1.1, .4); n = float(np.exp(mix(math.log(2), math.log(9), kk))); a = mix(.29, .255, kk); th = np.linspace(0, 2 * pi, 161); c, s = np.round(np.cos(th), 9), np.round(np.sin(th), 9); S = np.stack([np.sign(c) * np.abs(c) ** (2 / n), np.sign(s) * np.abs(s) ** (2 / n)], 1) @ turn(.35)[:2, :2].T; h = .5
    pr = np.array([[0, 0], [.5, 0], [.93, 0], [.975, -.002], [1, -.009], [.995, -.018], [.965, -.026], [.5, -.026], [0, -.026]]); P = np.array([np.c_[S * a * r, np.full(161, h + z)] for r, z in pr]); surface('side_table', P + X, m, np.array([np.c_[S * a * r, np.zeros(161)][:, :2] for r, z in pr]), reverse=False)
    ac = [mix(q0, q1, kk) for q0, q1 in ((90, 45), (90, 135), (210, 225), (330, 315))]; ay = curve_profile((.011, 0), (.016, .02), (.012, .06), (.02, .2), (.024, .3), (.015, .34), (.023, .37), (.018, .4), (.021, .475), n=8)
    for q in ac: q = radians(q) + .35; e = a * mix(.68, .98, kk); pp = ay.copy(); pp[:, 0] = mix(pp[:, 0], .013 + .012 * pp[:, 1] / .475, kk); lathe('s_leg', pp, m, 28, X + [e * cos(q), e * sin(q), 0])
    ip = cotton(); lace_thread('cover', .188, lambda q: np.c_[q + X[:2], h + .0017 + .0005 * np.sin(q[:, 0] * 190) * np.sin(q[:, 1] * 170)], ip)
    B = X + [.02, -.015, h + .003]; f = 1.12; tb = curve_profile((0, .004), (.03, .005), (.046, .009), (.06, .017), (.0625, .019), (.06, .0195), (.045, .012), (0, .0085)); s = M('plate'); s.adjust(paint_color=mix(srgb('#f1ece2'), srgb('#efe9dd'), kb), rough=.1, coat=.6); lathe('plate', tb * f, s.m, 64, B); al = M('line', paint_color=srgb('#a8322a'), rough=.2); t = np.linspace(0, 2 * pi, 80, endpoint=False); pipe('stripe', np.c_[B[0] + .0545 * f * np.cos(t), B[1] + .0545 * f * np.sin(t), np.full(80, B[2] + .0156 * f)], .0011, al.m, 6, True)
    d0 = curve_profile((.0, .0), (.021, .0), (.0235, .008), (.0215, .03), (.0205, .045), (.0235, .068), (.0285, .092), n=9); d1 = curve_profile((.0, .0), (.02, .0), (.0265, .008), (.034, .03), (.0365, .045), (.0375, .056), (.038, .066), n=9); ds = mix(d0, d1, kb) * f; inner = ds[8:].copy(); inner[:, 0] -= mix(.0013, .003, kb); inner = np.r_[inner[::-1], [[0, inner[0, 1]]]]; inner[-1, 1] = .007 * f; pr = np.r_[ds, inner]; g = M('glass_cup'); g.adjust(paint_color=(1, 1, 1), rough=mix(.0, .12, kb).item(), translucency=1., ior=1.48); frame_mat = g.d('BsdfPrincipled', {'Base Color': srgb('#eee7da'), 'Roughness': .14}); q = g.d('MixShader'); g.bond(float(soft_step(.05, .8, kb)), q.inputs[0]); g.t.links.new(g.b.outputs[0], q.inputs[1]); g.t.links.new(frame_mat.outputs[0], q.inputs[2]); g.t.links.new(q.outputs[0], g.o.inputs[0]); lathe('glass_cup', pr, g.m, 72, B + [0, 0, .009 * f])
    lower = M('gilt_b', paint_color=srgb('#c89b45'), metal=1., rough=.22).m; rim = ds[-1]; t = np.linspace(0, 2 * pi, 72, endpoint=False)          # gilding on the rim, thins while turning into the cup
    pipe('mouth', np.c_[B[0] + (rim[0] - .0006) * np.cos(t), B[1] + (rim[0] - .0006) * np.sin(t), np.full(72, B[2] + .009 * f + rim[1])], .0009 * (1 - float(soft_step(0, .7, kb))) + 1e-6, lower, 8, True)
    dz = mix(.074, .05, kb) * f; inside = ds[(ds[:, 1] < dz) & (np.arange(len(ds)) > 7)]; tea = np.r_[[[0, .0072 * f]], inside - [mix(.0011, .0028, kb), 0], [[np.interp(dz, ds[8:, 1], ds[8:, 0]) - .0011, dz], [0, dz]]]; c = M('tea'); c.adjust(paint_color=mix(srgb('#94200a'), srgb('#3a1a0a'), kb), rough=.0, translucency=mix(1., .3, kb).item(), ior=1.33); lathe('tea', tea, c.m, 60, B + [0, 0, .009 * f])
    sk = M('sugar'); g_ = sk.noise_at(sk.near(), 900., 3, .7); sk.adjust(paint_color=sk.blend(g_, srgb('#dcd6c8'), srgb('#fbf7ee')), rough=.45, six_fold=.4, six_amount=.004, normal=sk.bump(g_, .9, .0012))
    for (sx, sy, a_, dz_) in ((-.047, -.014, .4, 0.), (-.043, .0045, -.25, .0004)):
        box_shape('sugar', .0145, .0145, .013, sk.m, B + [sx, sy, .0138 + .0064 + dz_], .0022, turn(a_), 10, spoil=.0006)
    km = metal('spoon', srgb('#d2cec4'), .16)                                                                                 # teaspoon: bowl and handle
    q = np.linspace(0, 1, 9); a = np.linspace(0, 2 * pi, 33); Xk = np.stack([q[:, None] * .0125 * np.cos(a), q[:, None] * .0078 * np.sin(a), np.repeat((.0035 * q ** 2)[:, None], 33, 1)], -1)
    surface('ladle', Xk, km, R=turn(radians(20)), near=B + [.008, -.051, .0158], reverse=True)
    pipe('k_stem', curve_profile((.0195, -.0468, .0192), (.032, -.042, .0225), (.052, -.035, .0245), (.072, -.028, .0285), n=10) + B, np.linspace(.0013, .0024, 31), km, 8)
    return B + [0, 0, dz + .01]

# ---------------------------------------------------------------- console, radio, books
def dial():
    """The dial print is made in `prints.py` with our own letters; if the file is missing (quick preview elsewhere), a blank cream surface."""
    f = os.path.join(D, 'data', 'dial.npy'); return np.load(f) / 255. if os.path.exists(f) else np.ones((8, 8, 3)) * [.93, .82, .60]

def cloth():
    """Woven speaker cloth of the radio: two colors of thread, basket weave."""
    s = M('cloth'); u = s.d('SeparateXYZ', {'Vector': s.uv()}); k = pi / .0042
    a = s.mat('SINE', s.mat('MULTIPLY', u.outputs[0], k)); b = s.mat('SINE', s.mat('MULTIPLY', u.outputs[1], k)); pick = s.between(s.mat('MULTIPLY', a, b), -.1, .1)
    ta = s.mat('ABSOLUTE', s.mat('SINE', s.mat('MULTIPLY', u.outputs[0], k * 3))); tb = s.mat('ABSOLUTE', s.mat('SINE', s.mat('MULTIPLY', u.outputs[1], k * 3)))
    n1 = s.noise_at(s.scaled(s.uv(), (14, 420, 1)), 1., 2); n2 = s.noise_at(s.scaled(s.uv(), (420, 14, 1)), 1., 2)
    c = s.blend(pick, s.blend(s.between(n1, .35, .65), srgb('#6a4a2c'), srgb('#9a7646')), s.blend(s.between(n2, .35, .65), srgb('#b89a64'), srgb('#d8c08c')))
    h = s.mat('ADD', s.mat('MULTIPLY', pick, s.mat('SUBTRACT', ta, tb)), s.mat('ABSOLUTE', s.mat('MULTIPLY', a, b)))
    shadows = s.between(s.mat('ABSOLUTE', s.mat('MULTIPLY', a, b)), 0., .35, .55, 1.); c = s.blend(shadows, s.blend(.0, (.03, .02, .012), (.03, .02, .012)), c)
    return s.adjust(paint_color=c, rough=.85, velvet=.3, reflect=.15, normal=s.bump(h, .7, .0011)).m

def radio(y, h):
    rx, yc = .9, y + .02; on = yc - .095; zc = h + .118
    ra = wood('radio', srgb('#8a5128'), srgb('#321708'), .2, 1.7, .55); V, n, F, U = rounded_box(.36, .19, .225, .03, 26); net('radio', V, F, ra, uvl=U, near=(rx, yc, zc))
    brass = M('brass', paint_color=srgb('#c6a15c'), metal=1., rough=.26).m; copper = M('bakelite', paint_color=srgb('#24140c'), rough=.2, coat=.4).m
    dark_wood = wood('r_edge', srgb('#4a2712'), srgb('#1d0d05'), .2, 2.2, .5)
    for x_ in (-.135, .135):
        for y_ in (-.06, .06): lathe('r_leg', [[0, -.0005], [.011, 0], [.013, .006], [0, .006]], copper, 20, (rx + x_, yc + y_, h))
    # speaker: woven cloth, wooden surround, brass slats
    hx, hz = rx - .062, h + .12
    box_shape('speaker', .184, .004, .164, cloth(), (hx, on - .001, hz), .0015)
    pipe('casing_trim', round_frame(hx, hz, .194, .174, .022, on - .003), .0058, dark_wood, 12, True)
    pipe('speaker_frame', round_frame(hx, hz, .181, .161, .018, on - .0065), .0016, brass, 8, True)
    for dz_ in (-.042, -.028, -.014): pipe('slat', [[hx - .09, on - .0058, hz + dz_], [hx + .09, on - .0058, hz + dz_]], .0013, brass, 8)
    # glazed dial
    kx, kz = rx + .1, h + .16
    s = M('dial'); t = s.tex(picture('dial', dial()), s.uv(), uz='EXTEND'); s.adjust(paint_color=t.outputs[0], rough=.06, coat=1., coat_rough=.03, heat_emit=t.outputs[0], heat_gain=.04)
    w_, h_ = .1, .07; net('dial_scale', [[-w_ / 2, 0, -h_ / 2], [w_ / 2, 0, -h_ / 2], [w_ / 2, 0, h_ / 2], [-w_ / 2, 0, h_ / 2]], [[0, 1, 2, 3]], s.m, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], flat=True, near=(kx, on - .0022, kz))
    pipe('k_frame', round_frame(kx, kz, .106, .076, .007, on - .004), .0035, brass, 10, True)
    box_shape('needle', .0011, .001, .058, M('needle', paint_color=srgb('#a5140e'), rough=.3).m, (kx + .025, on - .0038, kz + .004), .0004, N=4)
    # notched bakelite knobs
    for q in (-.027, .027):
        bx, bz_ = kx + q, h + .075
        pr = np.array([[0, .02], [.0105, .0195], [.0145, .017], [.0152, .007], [.018, .004], [.018, 0]]); a = np.linspace(0, 2 * pi, 181)
        outer = 1 + .06 * np.sign(np.sin(a * 22)) * np.array([0, 0, 1, 1, 0, 0])[:, None]; rr = pr[:, :1] * outer
        Xd = np.stack([bx + rr * np.cos(a), on - np.repeat(pr[:, 1:], 181, 1), bz_ + rr * np.sin(a)], -1); surface('button', Xd, copper, flat=True)
        lathe('d_eye', [[0, .0212], [.0055, .021], [.0068, .0196]], brass, 24, (bx, on, bz_), R=turn(pi / 2, 'x'))
        box_shape('d_sign', .0012, .001, .006, brass, (bx, on - .0205, bz_ + .008), .0004, N=4)
    pipe('bottom_slat', [[rx - .15, on - .0008, h + .029], [rx + .15, on - .0008, h + .029]], .0022, brass, 10)
    # small lace on top: the front and side edges hang slightly over the rounded corner
    def pair_up(q):
        def swirl(v, flat_amt):
            a = np.abs(v); upper = np.maximum(a - flat_amt, 0); ang = np.minimum(upper / .031, pi / 2); remaining = np.maximum(upper - .031 * pi / 2, 0)
            return np.sign(v) * (np.minimum(a, flat_amt) + .0315 * np.sin(ang)), .031 * (1 - np.cos(ang)) + remaining
        x_, dx = swirl(q[:, 0], .15); y_, dy = swirl(q[:, 1] * .78, .065)
        return np.c_[rx + x_, yc + y_, h + .2318 - dx - dy + .0004 * np.sin(q[:, 0] * 160)]
    lace_thread('r_lace', .118, pair_up, cotton(), .00085)

def console_table(p):
    kk = p['book']; ah = wood('console_table', srgb('#84532d'), srgb('#371d0b'), .3, 1., .3); x, w, d, h = 1.25, 1.24, .37, .6; y = -.215; box_shape('k_top', w, d, .024, ah, (x, y, h - .012), .004); box_shape('k_bottom', w - .03, d - .02, .02, ah, (x, y, .15), .003); box_shape('k_backrest', w - .04, .01, h - .17, ah, (x, y + d / 2 - .012, (h + .14) / 2), .002)
    for sg in (-1, 1): box_shape('k_side', .02, d - .015, h - .16, ah, (x + sg * (w / 2 - .012), y, (h + .13) / 2), .003, uvd=True)
    walnut = wood('lid', srgb('#8e5a31'), srgb('#321908'), .25, .85, .4, .4); slat = wood('slat', srgb('#a06a3a'), srgb('#4a2a12'), .25, 2.5, .4)
    pr_ = M('handle', paint_color=srgb('#b8924f'), metal=1., rough=.3).m
    dw, dh, dz = (w - .06) / 3 - .006, h - .2, (h + .13) / 2; yk = y - d / 2 + .012
    for i in range(3):
        cx = x + (i - 1) * (w - .05) / 3
        V, n, F, U = rounded_box(dw, .018, dh, .003, 9); U = np.stack([V[:, 2] + i * 1.93 + .4, np.abs(V[:, 0]) + .047 + .006 * i], 1)[F.ravel()]       # mirrored cut: the pattern is matched from the middle to both sides
        net('lid', V, F, walnut, uvl=U, near=(cx, yk, dz))
        fy = yk - .0095
        for sg in (-1, 1):
            box_shape('slat_horiz', dw - .022, .004, .0065, slat, (cx, fy, dz + sg * (dh / 2 - .014)), .0018)
            box_shape('slat_vert', .0065, .004, dh - .022, slat, (cx + sg * (dw / 2 - .014), fy, dz), .0018, uvd=True)
        hx = cx + (.13 if i < 2 else -.13)
        for q in (-.028, .028):
            lathe('rosette', [[0, .004], [.007, .003], [.0085, 0]], pr_, 20, (hx, fy + .001, .4 + q), R=turn(pi / 2, 'x'))
            pipe('handle_foot', [[hx, fy, .4 + q], [hx, fy - .016, .4 + q]], .0028, pr_, 10)
        pipe('handle', curve_profile((hx, fy - .014, .4 - .042), (hx, fy - .017, .4 - .026), (hx, fy - .019, .4), (hx, fy - .017, .4 + .026), (hx, fy - .014, .4 + .042), n=6), .0042, pr_, 12)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a_, b_ = np.array([x + sx * .53, y + sy * .12, .145]), np.array([x + sx * .56, y + sy * .14, 0])
            pipe('k_leg', [a_, b_], [.019, .011], ah, 16); pipe('k_shoe', [a_ + (b_ - a_) * .82, b_ + [0, 0, .001]], [.0135, .0119], pr_, 16)
    radio(y, h)
    r = rs(4); z = h; K = [('#7c2f22', .036, 0, '#2c4a5e'), ('#2f4a3d', .026, 0, '#8a6a2c'), ('#b08d4c', .03, 0, '#5b2a24'), ('#38405e', .034, 1, '#d8cfb8'), ('#6b4a2a', .022, 1, '#6b7a4c'), ('#8a2f35', .028, 1, '#2b2f38')]     # new books arrive by thickening
    gilt_mat = M('gilt_mat', paint_color=srgb('#c9a35a'), metal=1., rough=.34).m; page = M('page'); u = page.d('SeparateXYZ', {'Vector': page.near()}); fine = page.noise_at(page.d('CombineXYZ', {'X': page.mat('MULTIPLY', u.outputs[0], 9.), 'Y': page.mat('MULTIPLY', u.outputs[1], 9.), 'Z': page.mat('MULTIPLY', u.outputs[2], 1100.)}).outputs[0], 1., 2)
    page.adjust(paint_color=page.blend(page.between(fine, .38, .62), srgb('#b7a37c'), srgb('#e6d9b8')), rough=.9, normal=page.bump(fine, .6, .001))
    for i, (c, t, fresh, c2) in enumerate(K):
        t = t * (kk if fresh else 1); w0, d0, e = .235 - .012 * i + .02 * r.rand(), .165 - .006 * i, radians(r.normal(0, 7))
        if t < .0015: continue
        R = turn(e); mark_col = mix(srgb(c), srgb(c2), kk); falloff = fabric('book%d' % i, mark_col, .0022, .1, .72, .2, .7); yp = np.array([1.52 + r.normal(0, .008), y - .01 + r.normal(0, .006), z])
        box_shape('page', w0 - .008, d0 - .007, t - .006, page.m, yp + [0, .001, t / 2], .001, R, 6)
        for q in (.0012, t - .0012): box_shape('lid', w0, d0, .0024, falloff, yp + [0, 0, q], .001, R, 6)
        a = np.linspace(-pi / 2, pi / 2, 12); P = np.stack([np.stack([np.full(12, sx * w0 / 2), -d0 / 2 - .007 * np.cos(a), t / 2 + t / 2 * np.sin(a)], 1) for sx in (-1, 1)]); surface('backrest', P, falloff, np.dstack(np.broadcast_arrays(np.array([0, w0])[:, None], (a * t)[None])), R=R, near=yp, reverse=True)
        def back_strip(x0, x1, spread=1.04):
            """Thin gilt stripe following the curve of the spine."""
            a = np.linspace(-1.15, 1.15, 10); Q = np.stack([np.stack([np.full(10, sx), -d0 / 2 - .0074 * np.cos(a), t / 2 + t / 2 * np.sin(a) * spread], 1) for sx in (x0, x1)]); surface('gilt', Q, gilt_mat, R=R, near=yp, reverse=True)
        for q in (-.4, -.365, .365, .4): back_strip(q * w0 - .0011, q * w0 + .0011)
        et = fabric('label_mat%d' % i, mix(mark_col * .35, srgb('#1d1512'), .4), .001, .0, .5, .1, .2)
        a = np.linspace(-.62, .62, 8); Q = np.stack([np.stack([np.full(8, sx), -d0 / 2 - .0075 * np.cos(a), t / 2 + t / 2 * np.sin(a)], 1) for sx in (-.036, .036)]); surface('label_mat', Q, et, R=R, near=yp, reverse=True)
        xx = -.028
        while xx < .025:
            g = .003 + .004 * ((xx * 977 + i * .37) % 1); box_shape('typeface', g, .0008, t * .17, gilt_mat, R @ np.array([xx + g / 2, -d0 / 2 - .0078, t / 2]) + yp, .0003, R, 4); xx += g + .0022
        z += t + .0006
    bl = M('bottle', paint_color=srgb('#6f9a86'), rough=.03, translucency=1., ior=1.5); lathe('bottle', np.r_[curve_profile((0, 0), (.026, 0), (.031, .01), (.031, .075), (.024, .1), (.011, .12), (.0105, .155), (.0125, .16)), curve_profile((.0095, .16), (.0085, .12), (.022, .098), (.0285, .075), (.0285, .012), (0, .008))], bl.m, 48, (1.76, y + .02, h))

# ---------------------------------------------------------------- slippers, glasses, calendar
_HEIGHT = np.array([-.135, -.129, -.114, -.08, -.04, .005, .045, .085, .112, .128, .135])
_WIDTHS = np.array([0, .026, .042, .0525, .0505, .043, .0415, .0455, .042, .028, 0.])
def _half_width(y):
    """Half width of the slipper sole: round toe, waist in the middle, round heel."""
    q = np.linspace(-.135, .135, 541); e = np.interp(q, _HEIGHT, _WIDTHS); e = np.convolve(np.pad(e, 20, 'edge'), np.ones(41) / 41, 'valid'); y = np.asarray(y); e = np.interp(y, q, e)
    nose = .052 * np.sqrt(np.clip(1 - ((y + .078) / .057) ** 2, 0, 1)); heel = .044 * np.sqrt(np.clip(1 - ((y - .088) / .047) ** 2, 0, 1))
    return np.where(y < -.078, nose, np.where(y > .088, heel, e))

def felt(label, paint_color):
    """Wool felt: fiber flecks, fuzzy matte surface."""
    s = M(label); v = s.uv(); fiber = s.noise_at(s.scaled(v, (260, 700, 1)), 1., 3, .7, 1.5); fiber2 = s.noise_at(s.scaled(v, (750, 280, 1)), 1., 3, .7, 1.5); pile = s.noise_at(s.near(), 38., 4, .65)
    l = s.mat('MAXIMUM', fiber, fiber2); c = s.blend(s.between(l, .5, .72), paint_color * .62, paint_color * 1.25); c = s.blend(s.mat('MULTIPLY', s.between(fiber2, .66, .74), .5), c, np.minimum(paint_color * 2.6 + .03, 1)); c = s.blend(s.between(pile, .42, .68, 0., .5), c, paint_color * 1.5)
    return s.adjust(paint_color=c, rough=1., velvet=.25, velvet_p=.5, reflect=.08, normal=s.bump(s.mat('ADD', l, s.mat('MULTIPLY', pile, 2.)), .9, .0016)).m

def slipper(x, y, aci, recline, k):
    ke = felt('slipper', srgb('#64252a')); base = paint('base', srgb('#3a2819'), .65, bump=.5)
    inner = fabric('lining', srgb('#b7986c'), .0025, .8, .95, .3, .9); white_cloth = fabric('piping', srgb('#c2a06a'), .0014, .4, .8, .2, .8); upright = paint('stitch', srgb('#d9c49a'), .8)
    R = turn(radians(aci)) @ turn(recline, 'y')
    tt = np.linspace(0, pi, 61); yy = -.135 * np.cos(tt)                        # dense sampling at the ends
    outline_y = np.r_[yy, yy[-2:0:-1]]; outline_x = np.r_[_half_width(yy), -_half_width(yy[-2:0:-1])]
    perimeter = lambda kx, z: np.c_[outline_x * kx, outline_y * (1 - (1 - kx) * .35), z if np.ndim(z) else np.full(len(outline_y), z)]
    bottom_z = -min((perimeter(1., 0.) @ R.T)[:, 2].min(), 0); near = np.array([x, y, .0045 + bottom_z])
    seal = lambda P: np.concatenate([P, P[:, :1]], 1)
    def yz(label, P, m, reverse=False, uv=None):
        if uv is None: uv = P[..., [1, 0]]
        surface(label, P, m, uv, R=R, near=near, reverse=reverse)
    yz('outer_base', seal(np.stack([perimeter(.02, 0.), perimeter(.9, 0.), perimeter(.985, .0015), perimeter(1.02, .005), perimeter(1.02, .009), perimeter(.99, .0115), perimeter(.93, .0115)])), base)
    # insole: thick felt; heel and toe areas trodden down
    def sag_down(P): return .0042 * np.exp(-((P[:, 0] / .025) ** 2 + ((P[:, 1] - .083) / .033) ** 2)) + .002 * np.exp(-((P[:, 0] / .03) ** 2 + ((P[:, 1] + .02) / .04) ** 2))
    ring = [perimeter(.985, .011), perimeter(1.0, .0145), perimeter(.975, .0188), perimeter(.92, .02)]
    for q in (.75, .55, .35, .18, .02):
        P = perimeter(q, .02); P[:, 2] -= sag_down(P) * min((1 - q) * 2.2, 1); ring.append(P)
    yz('inner_base', seal(np.stack(ring)), inner)
    pipe('t_piping', (perimeter(1.035, .0134) * [1, 1.016, 1]) @ R.T + near, .0022, white_cloth, 8, True)
    # upper: felt covering the toe; its opening extends along the sides toward the heel
    f = np.linspace(-pi / 2, pi / 2, 49); t = np.linspace(0, 1, 44)[:, None]
    y1 = -.012 + .05 * np.abs(np.sin(f)) ** 2.2 + .004 * k * np.sin(f); Y = -.135 + t * (y1[None] + .135)
    H = np.interp(Y, [-.135, -.129, -.115, -.09, -.055, -.015, .04], [.0, .018, .03, .039, .048, .051, .046])
    c = np.clip(np.cos(f), 0, 1)[None]
    ez = 1 - .2 * np.exp(-((Y + .015) / .032) ** 2) * c ** 2                      # the opening the foot has pushed down going in
    dirt = .0009 * fbm(np.stack([np.sin(f)[None] * .06 + 0 * Y + k, Y], -1).reshape(-1, 2), 32, 2, 7).reshape(Y.shape) * c
    X = np.stack([np.sin(f)[None] * _half_width(Y) * 1.045, Y, .0165 + H * c ** .62 * ez + dirt], -1)
    Uv = np.stack(np.broadcast_arrays(f[None] * .055, Y), -1)
    yz('facade', X, ke, reverse=True, uv=Uv)
    Xi = X.copy(); Xi[..., 0] *= .91; Xi[..., 2] = .017 + (X[..., 2] - .017) * .86; yz('facade_inner', Xi, inner)
    yz('facade_lip', np.stack([X[-1], Xi[-1]]), ke)
    pipe('a_piping', (X[-1] + [0, .001, .0004]) @ R.T + near, .0034, white_cloth, 10)
    for q, upper in ((X[-4], .0007), ):                                              # stitch parallel to the opening
        P = q + [0, 0, upper]
        for j in range(3, 46, 2): pipe('stitch', P[j:j + 2] @ R.T + near, .00075, upright, 5)

def living(p):
    """Left behind by the owner of the room: slippers, glasses, tear-off calendar."""
    slipper(-.98, -2.05, -14, 0., 0)
    slipper(-.80, -1.975, -31, radians(8), 1)                    # one sits slightly askew
    g = SIDE_TABLE + [.1, -.135, .5055]; m = metal('eyeglasses', srgb('#8d6a3a'), .22); R = turn(radians(24)); th = np.linspace(0, 2 * pi, 50, endpoint=False); cm = M('lens_elem', paint_color=(1, 1, 1), rough=.0, translucency=1., ior=1.45)
    for sg in (-1, 1):
        q = np.c_[sg * .033 + .0235 * np.cos(th), .004 * np.sin(th), .021 + .02 * np.sin(th)]; pipe('picture_frame', q @ R.T + g, .0011, m, 8, True); pipe('stem', curve_profile((sg * .057, 0, .026), (sg * .058, .05, .02), (sg * .054, .1, .012), (sg * .05, .125, -.001), n=6) @ R.T + g, .0011, m, 8)
    pipe('bridge', curve_profile((-.0105, 0, .025), (0, -.002, .031), (.0105, 0, .025), n=6) @ R.T + g, .0011, m, 8)
    kt = picture('calendar', np.load(os.path.join(D, 'data', 'calendar.npy'))); s = M('calendar'); s.adjust(paint_color=s.tex(kt, s.uv(), uz='EXTEND').outputs[0], rough=.85); x, z = 2.47, 1.72; box_shape('cardboard', .16, .004, .27, paint('cardboard', srgb('#b9a06c'), .8), (x, -.004, z), .001); box_shape('block', .115, .022, .15, paint('block', srgb('#dcd2bb'), .9, bump=.6), (x, -.017, z - .02), .001); net('leaf1', [[-.057, -.029, -.095], [.057, -.029, -.095], [.057, -.0285, .055], [-.057, -.0285, .055]], [[0, 1, 2, 3]], s.m, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], flat=True, near=(x, 0, z))
