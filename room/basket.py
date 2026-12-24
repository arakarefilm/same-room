"""SAME ROOM: the knitting basket, balls of wool and unfinished knitting. Unchanged throughout the film."""
from kit import *

PLACE = np.array([1.75, -1.25, 0.])
HEIGHT = .198                                   # height of the basket
WOOL = ('#c8552f', '#e8c35a', '#3f7f78', '#efe6d0', '#7d2e43')


def radius_at(z):
    return .136 + .034 * np.sin(np.clip(z / HEIGHT, 0, 1) * pi / 2)


def pipes(label, P, r, m, paint_color, n=6):
    """Makes tubes of many paths of equal length in one mesh; each tube has its own color. P (count, k, 3)."""
    P = np.asarray(P, float); c, k = P.shape[:2]; T = unit_vec(np.gradient(P, axis=1))
    u = np.cross(T, [0, 0, 1.]); upright = np.linalg.norm(u, axis=-1, keepdims=True) < .2; u = unit_vec(np.where(upright, np.cross(T, [1., 0, 0]), u)); v = np.cross(T, u)
    a = np.linspace(0, 2 * pi, n, endpoint=False); r = np.broadcast_to(np.asarray(r, float), (c, k))
    V = P[:, :, None] + r[:, :, None, None] * (np.cos(a)[:, None] * u[:, :, None] + np.sin(a)[:, None] * v[:, :, None])
    i = np.arange(c * k * n).reshape(c, k, n); j = np.roll(i, -1, 2)
    F = np.stack([i[:, :-1], j[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 4)
    o = net(label, V, F, m)
    paint_color = np.broadcast_to(np.asarray(paint_color, float), (c, 3))
    o.data.attributes.new('paint_color', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[np.repeat(paint_color, k * n, 0), np.ones(c * k * n)].astype('f4').ravel())
    return o


def fibrous(label, rough, reflect, bump, dense, velvet=0.):
    """Material with color from the mesh, finely veined."""
    s = M(label); c = s.roughness_noise('paint_color').outputs['Color']; g = s.noise_at(s.near(), dense, 4, .65); g2 = s.noise_at(s.near(), 28., 4, .6)
    c = s.blend(s.between(g, .35, .7, 0, .5), c, (0., 0., 0.)); c = s.blend(s.between(g2, .48, .75, 0, .45), c, (0., 0., 0.))
    return s.adjust(paint_color=c, rough=rough, reflect=reflect, velvet=velvet, velvet_p=.4, normal=s.bump(g, bump, .0012)).m


# ---------------------------------------------------------------- wicker basket
def wicker():
    r = rs(21); m = fibrous('wicker', .46, .4, .5, 420.)
    tone = lambda k, a=.2: srgb('#a87a44') * (1 + r.normal(0, a, (k, 1))) * np.stack([np.ones(k), 1 + r.normal(0, .05, k), 1 + r.normal(0, .08, k)], 1)
    nd = 36
    # stakes
    z = np.linspace(.002, HEIGHT - .004, 30); th = (np.arange(nd) / nd * 2 * pi)[:, None] + .025 * r.normal(0, 1, (nd, 1)) * np.sin(z * 30)[None]
    R = radius_at(z)[None]; P = np.stack([R * np.cos(th), R * np.sin(th), np.broadcast_to(z, th.shape)], -1) + PLACE
    pipes('basket_stake', P, .0036, m, tone(nd))
    # horizontal reeds: in front of one stake, behind the next
    t = np.linspace(0, 2 * pi, nd * 10 + 1); nth = 25; P, tint, thickness = [], [], []
    for i in range(nth):
        zz = .009 + i * (HEIGHT - .022) / (nth - 1); phase = r.uniform(0, 2 * pi)
        tg = np.stack([np.cos(t), np.sin(t)], 1)
        zi = zz + .0017 * noise_at(tg, 3.1, 100 + i) + .0005 * noise_at(tg, 11., 200 + i)
        Ri = radius_at(zi) + .0048 * np.cos(t * nd / 2 + i * pi) + .0009 * noise_at(tg, 7., 300 + i)
        P.append(np.stack([Ri * np.cos(t), Ri * np.sin(t), zi], 1) + PLACE); thickness.append(.0040 * r.uniform(.82, 1.15) * (1 + .12 * np.sin(t * 2 + phase)))
    paint_color = tone(nth, .17)
    paint_color[[7, 8, 16]] *= [.55, .46, .4]                     # two dark stripes
    pipes('basket_weave', np.array(P), np.array(thickness), m, paint_color)
    # rim and base weave: twisted reeds
    for label, zz, R0, arm, rr, wrap in (('basket_rim', HEIGHT, radius_at(HEIGHT), 3, .0058, 26), ('basket_bottom', .0075, radius_at(.007) + .002, 2, .0048, 30)):
        t = np.linspace(0, 2 * pi, 721); P = []
        for k in range(arm):
            w = t * wrap + k * 2 * pi / arm; Rr = R0 + rr * .85 * np.cos(w); zr = zz + rr * .85 * np.sin(w)
            P.append(np.stack([Rr * np.cos(t), Rr * np.sin(t), zr], 1) + PLACE)
        pipes(label, np.array(P), rr, m, tone(arm, .1))
    # handles on both sides: thick reed with wrapping over it
    for direction in (radians(178), radians(-2)):
        s = np.linspace(0, 1, 260); th = direction + (s - .5) * .9; rise = np.sin(s * pi) ** .7
        R = radius_at(HEIGHT) + .004 + .016 * rise; Q = np.stack([R * np.cos(th), R * np.sin(th), HEIGHT - .004 + .058 * rise], 1) + PLACE
        pipes('basket_handle', Q[None], .0062, m, tone(1, .05), n=8)
        T = unit_vec(np.gradient(Q, axis=0)); u = unit_vec(np.cross(T, [0, 0, 1.])); v = np.cross(T, u); w = s * 2 * pi * 17
        S = Q + .0072 * (np.cos(w)[:, None] * u + np.sin(w)[:, None] * v)
        S = np.stack([np.interp(np.linspace(0, 1, 700), s, S[:, i]) for i in range(3)], 1)
        ss = np.linspace(0, 1, 700); w = ss * 2 * pi * 17
        Qi = np.stack([np.interp(ss, s, Q[:, i]) for i in range(3)], 1); ui = np.stack([np.interp(ss, s, u[:, i]) for i in range(3)], 1); vi = np.stack([np.interp(ss, s, v[:, i]) for i in range(3)], 1)
        pipes('basket_wrap', (Qi + .0074 * (np.cos(w)[:, None] * ui + np.sin(w)[:, None] * vi))[None], .0024, m, tone(1, .05) * 1.15)
    # bottom and inner shade
    inner = paint('basket_inner', srgb('#3a2714'), .8)
    lathe('basket_base', [[0, .004], [.133, .004], [.136, .001]], inner, 64, near=PLACE)
    lathe('basket_filling', [[0, .135], [.09, .125], [radius_at(.11) - .008, .10]], inner, 64, near=PLACE)


# ---------------------------------------------------------------- ball of wool
def yarn_ball(label, marb, R, paint_color, m, hair, seed):
    """Yarn wound band by band; each band has its own axis."""
    r = rs(seed); t = np.linspace(0, 2 * pi, 57); P, tint = [], []; paint_color = srgb(paint_color); ip = R * .056
    belt = 13
    for k in range(belt):
        e = unit_vec(r.normal(0, 1, 3)); u = unit_vec(np.cross(e, [.31, .52, .8])); v = np.cross(e, u)
        coat = R * (.90 + .095 * k / (belt - 1))
        vary = r.uniform(.35, .65); shift = r.uniform(-.3, .3)
        count = int(vary * R * 2 / (ip * 1.9)) + 1
        for j in range(count):
            h = np.clip(shift + vary * (j / max(count - 1, 1) - .5) * 2, -.93, .93)
            yc = math.sqrt(1 - h * h); rad = coat * (1 + .006 * np.sin(t * 3 + r.uniform(0, 6)))
            P.append(marb + rad[:, None] * (yc * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) + (h + .012 * np.sin(t + j))[:, None] * e))
            tint.append(paint_color * r.uniform(.86, 1.13))
    pipes(label, np.array(P), ip * np.r_[.9], m, np.array(tint), n=5)
    q = np.linspace(-pi / 2, pi / 2, 24)
    lathe(label + '_digest', np.stack([R * .9 * np.cos(q), R * .9 * np.sin(q)], 1), paint(label + '_digest', paint_color * .7, .9), 40, near=marb)
    # fuzz
    n = 2600; d = unit_vec(r.normal(0, 1, (n, 3))); k0 = marb + d * R * r.uniform(.96, 1.01, (n, 1)); side = unit_vec(np.cross(d, r.normal(0, 1, (n, 3))))
    l = r.uniform(.004, .011, (n, 1)); Q = np.stack([k0, k0 + (d * .45 + side * .6) * l, k0 + (d * .7 + side * 1.2) * l + r.normal(0, .0015, (n, 3))], 1)
    Q[..., 2] = np.maximum(Q[..., 2], .0012)
    strand(label + '_fur', Q, np.array([.00016, .00012, .00004]), hair, np.clip(paint_color * 1.25 * r.uniform(.8, 1.2, (n, 1)), 0, 1))


def thread(label, points, paint_color, m, hair, seed, thickness=.0030):
    """Loose yarn: two-ply twist and fine fuzz."""
    r = rs(seed); Q = curve_profile(*points, n=90); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    s = np.linspace(0, L[-1], int(L[-1] / .0016)); Q = np.stack([np.interp(s, L, Q[:, i]) for i in range(3)], 1)
    T = unit_vec(np.gradient(Q, axis=0)); u = unit_vec(np.cross(T, [0, 0, 1.]) + 1e-6); v = np.cross(T, u); P = []
    for k in (0, pi):
        w = s / .011 * 2 * pi + k; P.append(Q + thickness * .45 * (np.cos(w)[:, None] * u + np.sin(w)[:, None] * v))
    pipes(label, np.array(P), thickness * .62, m, srgb(paint_color), n=5)
    n = int(L[-1] * 1800); i = r.randint(0, len(Q), n); d = unit_vec(r.normal(0, 1, (n, 3))); k0 = Q[i] + d * thickness * .8
    H = np.stack([k0, k0 + d * .004, k0 + d * .006 + r.normal(0, .002, (n, 3))], 1); H[..., 2] = np.maximum(H[..., 2], .0006)
    strand(label + '_fur', H, np.array([.00014, .0001, .00004]), hair, np.clip(srgb(paint_color) * 1.25 + 0 * d, 0, 1))


# ---------------------------------------------------------------- unfinished knitting and needles
def weave_mat(m):
    """Stockinette: each row is a single yarn passing through its own stitches."""
    pathway = curve_profile((.012, .262), (-.060, .262), (-.125, .240), (-.176, .220), (-.196, .180), (-.197, .120), (-.194, .098), n=40)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pathway, axis=0), axis=1))]); extent = L[-1]
    nth, stitch_loop, vary = 40, 17, .150; h = extent / nth

    def on_surface(u, s, puff):
        y = np.interp(s, L, pathway[:, 0]); z = np.interp(s, L, pathway[:, 1])
        dy = np.interp(s + .004, L, pathway[:, 0]) - np.interp(s - .004, L, pathway[:, 0]); dz = np.interp(s + .004, L, pathway[:, 1]) - np.interp(s - .004, L, pathway[:, 1])
        k = unit_vec(np.stack([dz, -dy], -1))              # outside of the surface
        droop = s / extent
        x = -.012 + u * (1 - .10 * np.sin(droop * pi)) + .012 * droop ** 2
        coat = .006 * np.sin(u * 55 + 1) * droop + .004 * np.sin(u * 23) * np.sin(droop * pi)    # draped fold
        return np.stack([x, y + k[..., 0] * (puff + coat), z + k[..., 1] * (puff + coat) - .010 * (u / vary) ** 2 * 4 * droop], -1) + PLACE + [-.015, 0, 0]

    t = np.linspace(0, stitch_loop * 2 * pi, stitch_loop * 18 + 1); P, tint = [], []
    for i in range(nth):
        u = (t + 1.15 * np.sin(2 * t)) / (stitch_loop * 2 * pi) * vary - vary / 2
        s = np.clip((i + .5) * h - .78 * h * np.cos(t), 0, extent)
        P.append(on_surface(u, s, .0016 * np.cos(2 * t)))
        tint.append(srgb(WOOL[3] if i % 12 in (6, 7) else WOOL[1] if i % 12 == 9 else WOOL[2]))
    pipes('half_weave', np.array(P), .00215, m, np.array(tint), n=5)
    # needles
    wood_mat = paint('fog', srgb('#b88a52'), .3, srgb('#8a5f33'), .03, .5); end_mat = paint('fog_start', srgb('#7d2e43'), .3, reflect=.5)

    def fog(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float); d = unit_vec(b - a); s = np.linspace(0, 1, 40); rr = np.where(s > .94, .0031 * (1 - (s - .94) / .06 * .85), .0031)
        pipe('fog', a + (b - a) * s[:, None], rr, wood_mat, 10)
        u = unit_vec(np.linspace(-1, 1, 9)[:, None] * d); q = np.linspace(-pi / 2, pi / 2, 12)
        pipe('fog_start', a + d * (.008 * np.sin(q))[:, None], np.maximum(.0085 * np.cos(q), .0004), end_mat, 14)
    tip = on_surface(np.array([-vary / 2, vary / 2]), np.array([.5 * h, .5 * h]), np.array([.001, .001])); d = unit_vec(tip[1] - tip[0])
    fog(tip[0] - d * .048 + [0, 0, .002], tip[1] + d * .035)
    fog(PLACE + [.150, -.035, .335], PLACE + [-.045, .000, .232])
    return tip[0]


def basket(p):
    wool = fibrous('wool', .92, .1, .55, 900., .45); hair = M('wool_fuzz'); hair.adjust(paint_color=hair.roughness_noise('paint_color').outputs['Color'], rough=.8, reflect=.1); hair = hair.m
    wicker()
    for label, q, R, tint, th in (('y1', (-.075, -.022, .192), .060, 0, 31), ('y2', (.078, -.072, .186), .057, 1, 32), ('y3', (.062, .060, .212), .062, 3, 33), ('y4', (-.050, .082, .196), .055, 4, 34)):
        yarn_ball(label, PLACE + q, R, WOOL[tint], wool, hair, th)
    first = weave_mat(wool)
    thread('weave_yarn', [first, first + [-.012, .03, -.012], PLACE + [-.085, .01, .235], PLACE + [-.04, .05, .20]], WOOL[2], wool, hair, 41, .0022)
    # a rolled-off ball and its yarn curling on the parquet
    top = np.array([1.455, -1.575, .047]); yarn_ball('y5', top, .046, WOOL[0], wool, hair, 35)
    border = lambda aci, z, margin: PLACE + [(radius_at(z) + margin) * cos(radians(aci)), (radius_at(z) + margin) * sin(radians(aci)), z]
    z0 = .0034
    thread('ball_yarn', [top + [.012, -.035, .022], top + [.045, -.058, -.036], (1.545, -1.640, z0), (1.625, -1.590, z0), (1.580, -1.505, z0), (1.505, -1.470, z0), (1.500, -1.405, z0), (1.565, -1.385, z0),
                          border(221, .006, .022), border(227, .06, .014), border(233, .13, .013), border(238, HEIGHT + .012, .010), PLACE + [-.105, -.065, .222], PLACE + [-.085, -.035, .238]], WOOL[0], wool, hair, 42)
