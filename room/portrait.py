"""SAME ROOM: the photograph on the console. A woman seen from behind, looking out of a window at the sea; her hair grays strand by strand over the film.
All in code: head and shoulders from a distance field, hair from individual strands, cardigan from a stitch-by-stitch texture.

  `blender -b -P portrait.py -- --k 0 .5 1 --extent 960 --samples 96 --png look.png`       quick preview (side by side)
  `blender -b -P portrait.py -- --sequence 9 --extent 1400 --samples 512`                     `data/mother.npy`: 9 graying steps
"""
import bpy, sys, os, math, argparse
import numpy as np
from math import pi, sin, cos, radians
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
from kit import *
from kit import _sm, _ellipsoid, _capsule
import room as ROOM

KNOB = np.array([0., -.098, -.030])                 # where the hair is tied (relative to the head center; the woman faces +y)
HEAD = np.array([.0745, .0935, .0905])
PLACE = np.array([1.17, -1.32, 1.505]); TILT = turn(radians(-6), 'y') @ turn(radians(8), 'x') @ turn(radians(15), 'z')      # position and pose of the head in the room


# ---------------------------------------------------------------- body
def skull(P):
    d = _ellipsoid(P, (0, 0, 0), HEAD); d = _sm(d, _ellipsoid(P, (0, .035, -.062), (.054, .062, .060)), .05); return _sm(d, _ellipsoid(P, (0, -.045, -.030), (.060, .046, .058)), .04)      # skull, chin, back of the head


def trunk(P):
    d = skull(P)
    d = _sm(d, _capsule(P, (0, .004, -.060), (0, -.026, -.200), .0450, .0490), .028)
    for x in (-1, 1):
        d = _sm(d, _capsule(P, (x * .022, -.030, -.196), (x * .148, -.034, -.268), .030, .044), .042); d = _sm(d, _ellipsoid(P, (x * .168, -.030, -.306), (.050, .056, .060)), .045); d = _sm(d, _capsule(P, (x * .180, -.030, -.31), (x * .205, -.015, -.64), .049, .043), .030)
        d = _sm(d, _ellipsoid(P, (x * .085, -.082, -.380), (.075, .040, .100)), .060)      # shoulder blades
    d = _sm(d, _ellipsoid(P, (0, -.012, -.47), (.158, .100, .235)), .060); return d


EK = ([-.6, -.3, -.19, -.08, 0], [-.015, -.03, -.026, 0, 0])            # body axis: z -> y
def march(f, Z, A, R0=.40, extra=0., stride=46):
    """Searches for the surface from outside inward with a ray looking out from the axis. Z, A are arrays of the same shape."""
    direction = np.stack([np.cos(A), np.sin(A), 0 * A], -1); base = np.stack([0 * A, np.interp(Z, *EK), Z], -1); r = np.full(A.shape, R0)
    for _ in range(stride): h = f((base + direction * r[..., None]).reshape(-1, 3)).reshape(A.shape) - extra; r = np.maximum(r - np.clip(h, -.02, .1) * .72, .002)
    return base + direction * r[..., None], r


def collar_line(A, far, extra):
    """Height where the garment ends at the neck: where the surface distance from the axis is `far`."""
    z = np.linspace(-.30, -.12, 60); Z, AA = np.meshgrid(z, A, indexing='ij'); _, r = march(trunk, Z, AA, .40, extra); r = np.minimum.accumulate(r, 0); c = np.array([np.interp(-u, -r[:, i], z) for i, u in enumerate(np.broadcast_to(far, A.shape))]); k = np.abs(np.cos(A)); ref = np.median(c[k > .84]); return ref + (1 - k ** 2) * np.where(np.sin(A) < 0, .0085, -.0187)        # measured from the side of the shoulder; a bit high at the back, low in front


def skin_material(age=0.):
    s = M('skin_tone'); y = s.near(); n = s.noise_at(y, 38., 5, .6); c = s.blend(s.between(n, .35, .7), srgb('#c98f6e'), srgb('#dba888')); c = s.blend(s.mat('MULTIPLY', s.between(s.noise_at(y, 210., 3), .55, .75), .16), c, srgb('#a8694c'))
    b = s.mat('MULTIPLY', s.between(s.noise_at(y, 150., 2, .4, .8), .66, .74), .10 + .42 * age); c = s.blend(b, c, srgb('#8a5a3c')); c = s.blend(s.mat('MULTIPLY', s.between(s.noise_at(y, 26., 3), .5, .75), .22), c, srgb('#c97a62'))                # spots, flushed areas
    kr = s.mat('ABSOLUTE', s.mat('SUBTRACT', s.noise_at(s.scaled(y, (16., 16., 150.)), 1., 3, .5, .9), .5)); kr = s.between(kr, 0., .055)                                                                                              # thin horizontal crease: zero lines of the noise
    k0 = s.bump(kr, .08 + .42 * age, .0014); c = s.blend(s.mat('MULTIPLY', s.mat('SUBTRACT', 1., kr), .08 + .17 * age), c, srgb('#a06a50'))
    return s.adjust(paint_color=c, rough=.50, six_fold=.18, six_color=(1., .36, .18), six_amount=.010, reflect=.4, normal=s.bump(s.mat('ADD', s.noise_at(y, 420., 3), s.mat('MULTIPLY', n, .6)), .30, .0009, k0)).m


def loop_material(label, paint_color, color2, width=.0052, extent=.0040, power=.9):
    """Stockinette: V stitches side by side. uv in meters."""
    s = M(label); u = s.d('SeparateXYZ', {'Vector': s.uv()}); x = s.mat('DIVIDE', u.outputs[0], width); fx = s.mat('FRACT', x); k = s.mat('ABSOLUTE', s.mat('SUBTRACT', fx, .5)); y = s.mat('FRACT', s.mat('ADD', s.mat('DIVIDE', u.outputs[1], extent), s.mat('MULTIPLY', k, 1.5)))
    ip = s.mat('SQRT', s.mat('MAXIMUM', s.mat('SUBTRACT', 1., s.mat('POWER', s.mat('MULTIPLY', s.mat('ABSOLUTE', s.mat('SUBTRACT', y, .5)), 2.15), 2.)), 0.)); arm = s.mat('SQRT', s.mat('MAXIMUM', s.mat('SUBTRACT', 1., s.mat('POWER', s.mat('DIVIDE', s.mat('SUBTRACT', k, .25), .27), 2.)), 0.)); h = s.mat('MULTIPLY', ip, arm)
    n = s.noise_at(s.near(), 9., 5, .6); fiber = s.noise_at(s.near(), 900., 3, .7); c = s.blend(s.between(n, .3, .75), paint_color, color2); c = s.blend(s.mat('MULTIPLY', s.mat('SUBTRACT', 1., h), .72), c, np.asarray(paint_color) * .22); c = s.blend(s.mat('MULTIPLY', fiber, .25), c, np.asarray(color2) * 1.3)
    return s.adjust(paint_color=c, rough=.95, velvet=.55, velvet_p=.45, velvet_r=(1, .95, .9), reflect=.1, normal=s.bump(s.mat('MULTIPLY_ADD', h, 1., s.mat('MULTIPLY', fiber, .22)), power, .0022)).m


def body(age=0.):
    G = lambda P: P @ TILT.T + PLACE; upright = lambda P: P + PLACE               # head and neck bowed, shoulders upright
    def lean(P):
        w = soft_step(-.19, -.06, P[..., 2])[..., None]; return upright(P) * (1 - w) + G(P) * w
    A = np.linspace(-pi, pi, 221) - pi / 2; Z, AA = np.meshgrid(np.linspace(-.235, .0, 90), A, indexing='ij'); P, _ = march(trunk, Z, AA); surface('neck', lean(P), skin_material(age), reverse=True)
    # cardigan: goes over the shoulders and ends at the base of the neck; rows equally spaced by surface length
    uz = .0600 + .0060 * np.sin(A) ** 2 * (np.sin(A) > 0) + .0125 * np.cos(A) ** 2; upper = collar_line(A, uz, .0075); m = 330; s0 = np.linspace(0, 1, 90)[:, None]; Z = -.62 + (upper[None] + .62) * s0; P, _ = march(trunk, Z, np.broadcast_to(A, Z.shape), .46, .0075)
    L = np.r_[np.zeros((1, len(A))), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=-1), 0)]; Z = np.stack([np.interp(np.linspace(0, L[-1, i], m), L[:, i], Z[:, i]) for i in range(len(A))], 1); P, r = march(trunk, Z, np.broadcast_to(A, Z.shape), .46, .0075); s_ = np.linspace(0, 1, m)[:, None] * L[-1][None]
    q = P.reshape(-1, 3); dirt = .0040 * fbm(q * [1., 1., .5], 8, 4, 5) - .0030 * np.exp(-(fbm(q * [1.3, 1., .45], 5., 2, 9) / .16) ** 2); direction = np.stack([np.cos(AA[:1]) + 0 * r, np.sin(AA[:1]) + 0 * r, 0 * r], -1) + [0, 0, .5]; P = P + unit_vec(direction) * (dirt.reshape(r.shape) * soft_step(0, .06, L[-1][None] - s_))[..., None]
    uv = np.stack(np.broadcast_arrays((A + pi / 2)[None] * .19, s_), -1); surface('cardigan', upright(P), loop_material('cardigan', srgb('#6f2b33'), srgb('#8b3a40'), .0044, .0034, .55), uv, reverse=True)
    r2 = rs(6); n = 60000; i0, i1 = r2.randint(40, m - 1, n), r2.randint(0, len(A) - 1, n); k0 = P[i0, i1] + (P[np.minimum(i0 + 1, m - 1), i1] - P[i0, i1]) * r2.rand(n)[:, None] + (P[i0, i1 + 1] - P[i0, i1]) * r2.rand(n)[:, None]; y0 = unit_vec(np.stack([np.cos(A[i1]), np.sin(A[i1]), 0 * k0[:, 0] + .45], 1)); y1 = unit_vec(r2.normal(size=(n, 3))); b0 = r2.uniform(.002, .0075, n)[:, None, None]; sq = np.linspace(0, 1, 6)[None, :, None]
    hv = M('pile'); hb_ = hv.d('BsdfHairPrincipled', {'Color': (.30, .055, .065, 1.), 'Roughness': .5, 'Radial Roughness': .6}); hv.t.links.new(hb_.outputs[0], hv.o.inputs[0]); strand('pile', upright(k0[:, None] + b0 * (sq * (y0 * .55)[:, None] + sq ** 1.4 * (y1 * .75)[:, None] + .22 * np.sin(sq * 7 + 6.28 * r2.rand(n)[:, None, None]) * sq * unit_vec(np.cross(y0, y1))[:, None])), np.linspace(.00006, .00002, 6), hv.m)
    def ring(dz, extra, rr, label, material_in):         # collar band and the blouse collar visible inside it: same line, slightly higher
        Q, _ = march(trunk, upper[:-1] + dz, A[:-1], .3, extra); pipe(label, upright(Q), rr, material_in, 14, True)
    ring(.0004, .0085, .0058, 'collar', loop_material('collar', srgb('#5e222b'), srgb('#7b3138'), .0040, .0046)); blouse_cloth = fabric('blouse', srgb('#efe6d4'), .0012, .3, .8, .10, .4); ring(.0062, .0046, .0036, 'blouse', blouse_cloth); ring(.0098, .0030, .0030, 'blouse2', blouse_cloth)
    aa = np.linspace(-1.5, 1.5, 300) - pi / 2; Q, _ = march(trunk, -.1455 - .011 * (aa + pi / 2) ** 2, aa, .2, .0009); pipe('chain', lean(Q), .00080 * (1 + .45 * np.sin(np.arange(300) * 1.9)), metal('gold', srgb('#d9a441'), .2), 8)
    # ears: back of the cup, lobe and small pearl earring
    tn = skin_material(age * .6); pearl = M('pearl', paint_color=srgb('#efe8dc'), rough=.16, coat=.8).m
    for x in (-1, 1):
        u = np.linspace(0, 2 * pi, 60); v = np.linspace(0, 1, 16); U, V = np.meshgrid(u, v, indexing='ij'); ry = .0150 * (1 - .22 * np.sin(U)); rz = .0275; X = .0035 + .0165 * V * (.55 + .45 * np.cos(U - 2.3)) + .0025 * np.sin(V * pi); Y = -.004 - ry * np.cos(U) * V * 1.0; Z = -.006 + rz * np.sin(U) * V * (1 - .16 * np.sin(U) * (np.sin(U) < 0)); Q = np.stack([x * (.0700 + X), Y, Z], -1); surface('ear', G(Q), tn, reverse=x > 0)
        surface('ear2', G(Q + [x * -.004, .003, 0]), tn, reverse=x < 0); e = np.linspace(0, pi, 14); lathe('earring', np.stack([.0036 * np.sin(e), -.0036 * np.cos(e)], 1), pearl, 24, G(np.array([[x * .0835, -.0075, -.0405]]))[0])
    return G


# ---------------------------------------------------------------- hair
def hair(kk, G, multiplier=1.):
    """Graying: every strand has its own threshold; temple and hairline first, nape last."""
    r = rs(17); el = lambda n: unit_vec(n * HEAD) if False else n; top = unit_vec(KNOB / HEAD)
    def whiten(threshold): return soft_step(-.10, .10, kk * 1.24 - .12 - threshold)
    DARK, DARK2, AK, AK2 = srgb('#170d08'), srgb('#46291a'), srgb('#4f4a45'), srgb('#f6f4ef')
    def paint_color(n, threshold, number):
        w = whiten(threshold)[:, None]; k = mix(DARK, DARK2, (number ** 1.6)[:, None]); a = mix(AK, AK2, soft_step(.16, .66, number)[:, None]); return np.clip(k * (1 - w) + a * w, .002, 1)
    h = M('hair'); b = h.d('BsdfHairPrincipled', {'Color': h.roughness_noise('paint_color').outputs['Color'], 'Roughness': .26, 'Radial Roughness': .38, 'Coat': .15, 'IOR': 1.55, 'Offset': radians(2.5)}); h.t.links.new(b.outputs[0], h.o.inputs[0])
    # 1) from root to bun: strands sliding over the head
    n = int(52000 * multiplier); i = np.arange(n) + .5; z = 1 - 2 * i / n; a = i * pi * (1 + 5 ** .5); q = np.sqrt(1 - z * z); K = np.stack([q * np.cos(a), q * np.sin(a), z], 1); K = unit_vec(K + r.normal(0, .012, K.shape)); y, zz, xx = K[:, 1], K[:, 2], np.abs(K[:, 0])
    brow = .80 - .10 * xx; keep = (y < brow) & (zz > -.62 - .10 * (y > -.2) + .30 * soft_step(-.35, .25, y) + .95 * soft_step(.0, .45, y)); kyz = np.hypot((y - .08) / .34, (zz + .30) / .40); keep &= ~((xx > .70) & (kyz < 1)); border = np.minimum.reduce([(zz + .62 + .10 * (y > -.2) - .30 * soft_step(-.35, .25, y) - .95 * soft_step(.0, .45, y)) / .06, np.where(xx > .70, (kyz - 1) / .25, 9.)]); keep &= r.rand(len(K)) < .12 + .88 * soft_step(0, 1, border); K = K[keep]; bottom_fade = 1 - soft_step(0, 3.4, border[keep]); n = len(K); number = r.rand(n); coat = r.rand(n) ** .7
    # locks: neighboring strands are pulled into the same bundle
    td = 300; T = unit_vec(r.normal(size=(td, 3))); yk = np.empty(n, int)
    for j in range(0, n, 4000): yk[j:j + 4000] = np.argmax(K[j:j + 4000] @ T.T, 1)
    tuft = np.clip(r.normal(0, .0019, td), -.0030, .0040); groove = r.uniform(-1, 1, n); angle_in = np.arccos(np.clip((K * T[yk]).sum(1), -1, 1)); at_edge = 1 - 2 * np.clip(angle_in / (1.25 * np.sqrt(4 / td)), 0, 1) ** 2; number = np.clip(number * .72 + .28 * r.rand(td)[yk] + .06 * groove, 0, 1); m = 22; s = np.linspace(0, 1, m); angle_cos = np.clip(K @ top, -1, 1); w = np.arccos(angle_cos); coat = np.clip(soft_step(.35, 2.2, w) * .86 + .14 * r.rand(n), 0, 1); targets = unit_vec(top + r.normal(0, .055, (n, 3)) + .12 * unit_vec(K - angle_cos[:, None] * top)); angle_cos = np.clip((K * targets).sum(1), -1, 1); w = np.maximum(np.arccos(angle_cos), 1e-3)
    # comb: long locks by angle around the bun and the grooves between them
    b1 = unit_vec(np.cross(top, [0, 0, 1.])); b2 = np.cross(top, b1); fi = np.arctan2(K @ b2, K @ b1) + .05 * np.sin(2.6 * w + 1.3); iz = lambda F: sum(np.cos(f_ * fi + 6.28 * r.rand()) for f_ in F) / len(F) ** .5
    g1, g2, g3 = iz((11, 17, 23, 31)), iz((47, 61, 79, 97)), iz((131, 163, 199)); comb = .0022 * g1 + .0015 * g2 + .0007 * g3 - .0060 * np.exp(-(g1 / .12) ** 2) - .0030 * np.exp(-(g2 / .15) ** 2); number = np.clip(.47 + .17 * g1 + .19 * g2 + .12 * g3 - .22 * np.exp(-(g1 / .16) ** 2) + r.normal(0, .14, n), 0, 1)
    shift = .55 * unit_vec(np.cross(T[yk], K)) * (r.normal(0, 1, td)[yk] * .05)[:, None]
    Q = np.empty((n, m, 3))
    for j, u in enumerate(s):
        e = u ** 1.05; p = (np.sin((1 - e) * w) / np.sin(w))[:, None] * K + (np.sin(e * w) / np.sin(w))[:, None] * targets; p = unit_vec(p + shift * sin(pi * e) + .012 * np.sin(e * 9 + 6.28 * r.rand(td)[yk])[:, None] * sin(pi * e) * unit_vec(np.cross(p, targets)))
        wave = .0016 * np.sin(e * 5.5 + 6.28 * r.rand(td)[yk]) * sin(pi * e); thickness = (.0032 + .0135 * coat + .5 * tuft[yk] + .0006 * at_edge + comb * soft_step(0, .30, u)) * (1 - .50 * np.abs(p[:, 0]) ** 2) * np.minimum(u / (.16 + .30 * bottom_fade), 1.) ** (.8 + .5 * bottom_fade) * (1 - .30 * e) + wave * .7 + .0095 * soft_step(.60, .92, np.abs(p[:, 0])) * np.exp(-((p[:, 1] + .02) / .26) ** 2 - ((p[:, 2] - .14) / .20) ** 2); yz = p * HEAD; n_ = unit_vec(p / HEAD); Q[:, j] = yz + n_ * thickness[:, None]
    start = occiput(Q.reshape(-1, 3)).reshape(Q.shape); threshold = np.clip(.62 - .34 * np.abs(K[:, 0]) - .22 * soft_step(-.1, .7, K[:, 1]) + .22 * soft_step(.1, -.6, K[:, 2]) + .07 * g1 + .08 * g2 + r.normal(0, .15, n), .02, 1.10); cap = np.r_[np.full(m - 1, .000085), .00005]; strand('hair', G(start), cap, h.m, paint_color(n, threshold, number))
    # dark base underneath: keeps the skin from showing through
    u = np.linspace(0, 2 * pi, 121); v = np.linspace(.001, pi * .985, 90); V, U = np.meshgrid(v, u, indexing='ij'); N = np.stack([np.sin(V) * np.cos(U), np.sin(V) * np.sin(U), np.cos(V)], -1); P = occiput((N * (HEAD + .0016)).reshape(-1, 3)).reshape(N.shape); tb = M('hair_base', paint_color=mix(srgb('#150d09'), srgb('#a7a29a'), float(soft_step(.25, 1., kk))), rough=.8).m; al = N[..., 2] > -.52 - .10 * (N[..., 1] > -.2) + .30 * soft_step(-.35, .25, N[..., 1]) + .95 * soft_step(.25, .75, N[..., 1]); al &= (N[..., 2] > -.55 - .10 * (N[..., 1] > -.2) + .30 * soft_step(-.35, .25, N[..., 1])) & ~((np.abs(N[..., 0]) > .58) & (np.hypot((N[..., 1] - .06) / .56, (N[..., 2] + .32) / .60) < 1)); V_, F_ = grid_mesh(G(P)); keep = al.reshape(-1)[F_].all(1); net('hair_base', V_, F_[keep][:, ::-1], tb)
    # 2) bun: a three-strand braid wound one and a half turns at the nape; its end tucks into the middle
    marb = np.array([0, -.1165, -.034]); extra = unit_vec(np.array([0, -1., -.12])); e1 = np.array([1., 0, 0]); e2 = np.cross(extra, e1); m = 210; s = np.linspace(0, 1, m)
    th = 2.0 + 2.05 * 2 * pi * s; R = .0345 * (1 - s) ** .62 + .0035 + .0010 * np.sin(s * 23); C = marb + np.outer(R * np.cos(th), e1) + np.outer(R * np.sin(th) * 1.04, e2) + np.outer(-.004 + .020 * soft_step(.35, 1., s) - .010 * soft_step(.93, 1., s), extra); Tn = unit_vec(np.gradient(C, axis=0)); n1 = unit_vec(extra - (Tn @ extra)[:, None] * Tn); n2 = np.cross(Tn, n1); pathway = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; tight = (1 - .42 * soft_step(.45, 1., s)) * (.55 + .45 * soft_step(0, .05, s))
    for b_ in range(3):
        f = pathway / .040 * 2 * pi + b_ * 2 * pi / 3; ofs = (.0098 * tight * np.sin(f))[:, None] * n2 + (.0052 * tight * np.sin(2 * f))[:, None] * n1; c = C + ofs; t_ = unit_vec(np.gradient(c, axis=0)); u1 = unit_vec(n1 - (n1 * t_).sum(1, keepdims=True) * t_); u2 = np.cross(t_, u1); rad = .0092 * tight * (1 + .10 * np.sin(f * 1.0 + 1))
        nt = int(7000 * multiplier); fi, ro, number = r.rand(nt) * 2 * pi, r.rand(nt) ** .22, r.rand(nt); fiber_var = 1 + .09 * np.sin(fi * 6 + 1.7 * b_); A = fi[:, None] + (.9 + r.normal(0, .10, nt))[:, None] * (s * 2.4)[None] + .10 * np.sin(s[None] * 30 + fi[:, None] * 3); split_mask = (ro * fiber_var)[:, None] * rad[None] * (1 + .05 * np.sin(s[None] * 60 + 6.28 * r.rand(nt)[:, None])) + r.normal(0, .00030, (nt, 1)) + (r.rand(nt) < .05)[:, None] * .0016 * np.sin(s[None] * 38 + 6.28 * r.rand(nt)[:, None])
        Q = c[None] + (split_mask * np.cos(A) * .86)[..., None] * u1[None] + (split_mask * np.sin(A) * 1.10)[..., None] * u2[None]; threshold = np.clip(.50 + .14 * np.sin(fi * 2 + b_) + r.normal(0, .20, nt), .02, .98); strand(f'knob{b_}', G(Q), .000085, h.m, paint_color(nt, threshold, number)); pipe(f'knob_inner{b_}', G(c), rad * .74, tb, 14)
    lathe('knob_bottom', curve_profile((0, .012), (.022, .011), (.036, .004), (.041, -.006)), tb, 48, G(marb[None])[0], R=TILT @ np.stack([e1, e2, extra], 1))
    # 3) stray hairs: fine hairs curling at the nape, strays from the bun and the crown
    def stray(root, direction, len_, curl, label, fine=.00006):
        n = len(root); s = np.linspace(0, 1, 9); f = unit_vec(r.normal(size=(n, 3))); Q = root[:, None] + (len_[:, None] * s)[..., None] * direction[:, None] + (len_[:, None] * curl[:, None] * s ** 2)[..., None] * f[:, None] + (.0014 * np.sin(s * 9 + 6.28 * r.rand(n)[:, None]) * s)[..., None] * unit_vec(np.cross(direction, f))[:, None]; strand(label, G(Q), np.linspace(fine, fine * .35, 9), h.m, paint_color(n, np.clip(r.normal(.55, .22, n), .02, .98), r.rand(n)))
    n = 1700; x = r.uniform(-.056, .056, n); zz = -.072 - .012 * r.rand(n) + .010 * (np.abs(x) / .05) ** 2; ko = np.stack([x, np.zeros(n) - .06, zz], 1)
    for _ in range(40): g_ = trunk(ko); ko[:, 1] -= -np.clip(g_, -.02, .02) * -.6 if False else 0; ko[:, 1] = ko[:, 1] - np.where(g_ < 0, .6 * -g_, -.6 * g_) * 1.
    stray(ko, unit_vec(np.stack([x * 4, np.full(n, -.35), r.normal(-.75, .35, n)], 1)), r.uniform(.004, .013, n) + .020 * (r.rand(n) < .14), r.uniform(.1, .7, n), 'nape', .00005); n = 190; N = unit_vec(r.normal(size=(n, 3)) * [1, .5, 1] + [0, -.3, .1]); stray(marb + N * [.046, .030, .046], N, r.uniform(.006, .03, n), r.uniform(.2, .8, n), 'knob_k')
    n = 330; N = K[r.randint(0, len(K), n)]; stray(occiput(N * (HEAD + .010)), unit_vec(N * .55 + (top - N) * .6), r.uniform(.012, .05, n), r.uniform(.1, .45, n), 'crown_top', .00005)
    # hairpin
    fr = metal('hairpin', srgb('#3a2a1c'), .25)
    for a_, b_ in ((.9, .3), (-2.2, -.2)): q0 = marb + e1 * cos(a_) * .036 + e2 * sin(a_) * .036 + extra * .012; pipe('hairpin', G(np.array([q0, q0 + (e1 * cos(a_ + 2.6) + e2 * sin(a_ + 2.6)) * .030 + extra * .006])), .0011, fr, 8)


def occiput(P):
    """The hair follows the round of the back of the head: the lower back part of the ellipsoid bulges out."""
    n = unit_vec(P / HEAD); w = soft_step(.15, -.75, n[:, 1]) * soft_step(-1.05, -.25, n[:, 2]) * soft_step(.75, .0, n[:, 2]); t = soft_step(.35, .95, n[:, 2]); return P + n * (.010 * w + .007 * t)[:, None]


# ---------------------------------------------------------------- scene
def scene(kk, width, extent, samples, multiplier=1., back=True):
    wipe_(); import timeline, walls
    if back: p = timeline.everything(0.); walls.room(p); walls.curtain(p)
    G = body(kk); hair(kk, G, multiplier); ROOM.configure(width, extent, samples); sc = bpy.context.scene; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[1].default_value = 0.; from mathutils import Vector
    def light_up(label, kind_id, power, paint_color, near, target, **k):
        l = bpy.data.lights.new(label, kind_id); l.energy = power; l.color = paint_color
        for a, v in k.items(): setattr(l, a, v)
        o = bpy.data.objects.new(label, l); sc.collection.objects.link(o); o.location = near; o.rotation_euler = (Vector(target) - Vector(near)).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False
    light_up('window_frame', 'AREA', 46., (.86, .93, 1.), (1.25, -.02, 1.62), (1.2, -1.4, 1.5), shape='RECTANGLE', size=1.35, size_y=1.15); light_up('sun', 'AREA', 20., (1., .82, .58), (.05, -.30, 2.25), tuple(PLACE), shape='DISK', size=.30); light_up('room', 'AREA', 24., (1., .88, .74), (-.7, -3.1, 2.3), tuple(PLACE + [0, 0, -.1]), shape='DISK', size=.75)
    c = bpy.data.cameras.new('k'); o = bpy.data.objects.new('k', c); sc.collection.objects.link(o); sc.camera = o; copper = PLACE + [.035, 0, -.085]; o.location = (.86, -2.62, 1.60); o.rotation_euler = (Vector(tuple(copper)) - o.location).to_track_quat('-Z', 'Y').to_euler(); c.sensor_fit = 'VERTICAL'; c.sensor_height = 36; c.lens = 84.; c.dof.use_dof = True; c.dof.focus_distance = float(np.linalg.norm(np.array(o.location) - PLACE)) - .12; c.dof.aperture_fstop = 3.2


def wipe_(): ROOM.clear_scene()


def print_art(a):
    """From capture to print: an old color photograph. Muted blacks, slight yellowing, paper grain, fading at the edge; output is sRGB."""
    a = ROOM.agx(a, 1.08, 1.06, 1.12); h, w = a.shape[:2]; y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij'); a = .040 + .925 * a; a = a * [1.0, .972, .905]; l = a.mean(-1, keepdims=True); a = l + (a - l) * .95
    P = np.stack([x.ravel() * w / h, y.ravel()], 1); stain_noise = fbm(P, 1.7, 4, 3).reshape(h, w); r = rs(2); g = r.normal(0, 1, (h, w)); g = (g + np.roll(g, 1, 0) + np.roll(g, 1, 1) + np.roll(g, (1, 1), (0, 1))) / 2
    left = soft_step(.80, 1.25, np.maximum(np.abs(x), np.abs(y)) + .12 * stain_noise)[..., None]; a = a * (1 - .16 * left) + np.array([.80, .70, .52]) * .16 * left; a = a * (1 + .020 * stain_noise[..., None] * [1, .8, .3]) + (.011 * g * (1 - .5 * l[..., 0]))[..., None]
    for q in range(4): x0, y0, ac, by = r.uniform(-.7, .7), r.uniform(-.9, .9), r.uniform(0, pi), r.uniform(.01, .06); u, v = (x * w / h - x0) * cos(ac) + (y - y0) * sin(ac), -(x * w / h - x0) * sin(ac) + (y - y0) * cos(ac) + .02 * np.sin(u * 9) if False else -(x * w / h - x0) * sin(ac) + (y - y0) * cos(ac); a = a + (np.exp(-(v / .0011) ** 2) * (np.abs(u) < by) * .07)[..., None]
    return np.clip(a, 0, 1)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--k', nargs='+', type=float, default=[0., 1.]); a.add_argument('--extent', type=int, default=960); a.add_argument('--samples', type=int, default=96); a.add_argument('--png'); a.add_argument('--sequence', type=int, default=0); a.add_argument('--strand', type=float, default=1.); a.add_argument('--device', default='auto'); a.add_argument('--blank', action='store_true')
    a = a.parse_args(sys.argv[sys.argv.index('--') + 1:]); ROOM.DEVICE = a.device; width = a.extent * 3 // 4; L = []; ks = [i / (a.sequence - 1) for i in range(a.sequence)] if a.sequence else a.k; import time
    for k in ks: t = time.time(); scene(k, width, a.extent, a.samples, a.strand, not a.blank); t1 = time.time(); L.append(print_art(ROOM.pull(os.path.join(D, 'portrait_temp.npy')).astype(float))); print(f'PREVIEW k={k:.2f} build {t1 - t:.1f} s, render {time.time() - t1:.1f} s', flush=True)
    if a.png: ROOM.png(a.png, np.concatenate(L, 1))
    if a.sequence: np.save(os.path.join(D, 'data', 'mother.npy'), (np.array(L) * 65535).astype(np.uint16)); print('data/mother.npy', np.array(L).shape)


if __name__ == '__main__': main()
