"""SAME ROOM: helpers used by all objects (numbers, noise, mesh, material) and the room constants."""
import bpy, sys, os, math, time, hashlib
import numpy as np
from math import pi, sin, cos, radians
D = os.path.dirname(os.path.abspath(__file__))
SUN = np.array([.62, .76, -.19]); SUN = SUN / np.linalg.norm(SUN)   # direction the light travels
CAMERA = dict(near=(0, -5.2, 1.5), mm=28., slope=(-.53, .193))
LEFT_X = -2.8
# ---------------------------------------------------------------- number helpers
mix = lambda a, b, k: np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k
def soft_step(a, b, x):
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def srgb(h):
    h = h.lstrip('#'); c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]); return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def enc(c):
    c = np.clip(c, 0, 1); return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
def _h(x, y, z, s):
    n = x * np.uint32(374761393) + y * np.uint32(668265263) + np.uint32((s * 1442695041) & 0xffffffff)
    if z is not None: n = n + z * np.uint32(1440662683)
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    return ((n ^ (n >> np.uint32(16))) & np.uint32(0xffffff)).astype('f4') * np.float32(1 / 16777215)
def noise_at(P, f=1., s=0):
    """Value noise, -1..1. Two-dimensional and fast for two-column input."""
    P = np.atleast_2d(P).astype('f4') * np.float32(f); i = np.floor(P); u = P - i; u = u * u * u * (u * (u * 6 - 15) + 10); i = i.astype(np.int32).astype(np.uint32); B = np.uint32(1)
    x, y = i[:, 0], i[:, 1]; ux, uy = u[:, 0], u[:, 1]; z = i[:, 2] if P.shape[1] == 3 else None
    def flat_plane(z):
        a = _h(x, y, z, s); a += (_h(x + B, y, z, s) - a) * ux; b = _h(x, y + B, z, s); b += (_h(x + B, y + B, z, s) - b) * ux; a += (b - a) * uy; return a
    r = flat_plane(z)
    if z is not None: r += (flat_plane(z + B) - r) * u[:, 2]
    return (r * 2 - 1).astype(float)
_MEM_CACHE = {}; CACHE_DIR = os.environ.get('CACHE_DIR', os.path.join(D, 'trial', 'cache_dir'))     # `trial` is left out of the package
def fbm(P, f=1., n=4, s=0):
    """Layered noise. Static fields are the same from frame to frame: computed once and also written to disk."""
    P = np.atleast_2d(np.asarray(P, float)); an = None
    if len(P) > 60000:
        an = hashlib.blake2b(P.astype('f4').tobytes() + repr((P.shape, f, n, s)).encode(), digest_size=12).hexdigest()
        if an in _MEM_CACHE: return _MEM_CACHE[an].astype(float)
        pathway = os.path.join(CACHE_DIR, an + '.npy')
        if os.path.exists(pathway):
            try: _MEM_CACHE[an] = np.load(pathway); return _MEM_CACHE[an].astype(float)
            except Exception: pass
    r = sum(noise_at(P, f * 2.03 ** i, s + i * 7) * .5 ** i for i in range(n))
    if an:
        _MEM_CACHE[an] = r.astype('f4'); os.makedirs(CACHE_DIR, exist_ok=True); g = os.path.join(CACHE_DIR, f'{an}.{os.getpid()}.npy'); np.save(g, _MEM_CACHE[an])
        try: os.replace(g, os.path.join(CACHE_DIR, an + '.npy'))
        except OSError: pass
    return r
def turn(a, axes_list='z'):
    c, s = cos(a), sin(a)
    return np.array({'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]], 'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axes_list])
unit_vec = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

# ---------------------------------------------------------------- mesh helpers
def net(label, V, F, m=None, uv=None, uvl=None, flat=False, near=(0, 0, 0), R=None, roughness_noise=None):
    V = np.asarray(V, float).reshape(-1, 3)
    if R is not None: V = V @ np.asarray(R).T
    V = V + np.asarray(near, float); F = np.asarray(F, np.int32); n, kk = F.shape
    me = bpy.data.meshes.new(label); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f4').ravel())
    me.loops.add(n * kk); me.loops.foreach_set('vertex_index', F.ravel()); me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * kk, kk, dtype=np.int32))
    if uv is not None: uvl = np.asarray(uv, float).reshape(-1, 2)[F.ravel()]
    if uvl is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uvl, 'f4').ravel())
    for a, v in (roughness_noise or {}).items():
        me.attributes.new(a, 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(v, 'f4'))
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.full(n, not flat)); me.update()
    o = bpy.data.objects.new(label, me); bpy.context.scene.collection.objects.link(o)
    if m is not None: me.materials.append(m)
    return o

def grid_mesh(P):
    m, n = P.shape[:2]; i = np.arange(m * n).reshape(m, n)
    return P.reshape(-1, 3), np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)

def surface(label, P, m, uv=None, reverse=False, **k):
    V, F = grid_mesh(P); return net(label, V, F[:, ::-1] if reverse else F, m, uv=None if uv is None else uv.reshape(-1, 2), **k)

def lathe(label, pr, m, n=72, near=(0, 0, 0), uvo=1., **k):
    """Revolves a (radius, height) profile."""
    pr = np.asarray(pr, float); a = np.linspace(0, 2 * pi, n + 1); P = np.stack([pr[:, :1] * np.cos(a), pr[:, :1] * np.sin(a), np.repeat(pr[:, 1:], n + 1, 1)], -1)
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]); uv = np.stack(np.broadcast_arrays(L[:, None] * uvo, a[None] * max(pr[:, 0].max(), .01) * uvo), -1)      # u: length, along the grain
    return surface(label, P, m, uv, near=near, **k)

def curve_profile(*p, n=10):
    """Smooth profile from points (Catmull-Rom)."""
    p = np.array(p, float); q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]); t = np.linspace(0, 1, n, endpoint=False)[:, None]; o = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]; o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - 3 * c + d - a) * t ** 3))
    return np.concatenate(o + [p[-1:]])

def rounded_box(w, d, h, r=.03, N=26):
    """Rounded box. V, normal, F, uv per corner (meters)."""
    s = np.linspace(-1, 1, N); s = np.sign(s) * (1 - (1 - np.abs(s)) ** 1.7); a, b = np.meshgrid(s, s, indexing='ij'); Hf = np.array([w, d, h]) / 2; r = min(r, Hf.min() * .98)
    Vs, Fs, Us = [], [], []; i = np.arange(N * N).reshape(N, N); f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    for e in range(3):
        u, v = [(1, 2), (2, 0), (0, 1)][e]
        for sg in (1, -1):
            q = np.zeros((N, N, 3)); q[..., e] = sg * Hf[e]; q[..., u] = a * Hf[u]; q[..., v] = b * Hf[v]
            uv = np.stack([q[..., u], q[..., v]], -1) + e * 1.37 + sg * .61
            if e == 0: uv = uv
            Vs.append(q.reshape(-1, 3)); Fs.append((f if sg > 0 else f[:, ::-1]) + len(Fs) * N * N); Us.append(uv.reshape(-1, 2))
    q = np.concatenate(Vs); F = np.concatenate(Fs); U = np.concatenate(Us)[F.ravel()]; inner = np.clip(q, -(Hf - r), Hf - r); nr = unit_vec(q - inner + 1e-12); V = inner + nr * r
    _, first, reverse = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); reverse = reverse.ravel()
    return V[first], nr[first], reverse[F].astype(np.int32), U

def box_shape(label, w, d, h, m, near=(0, 0, 0), r=.004, R=None, N=8, spoil=0., uvd=False, **k):
    V, n, F, U = rounded_box(w, d, h, r, N)
    if spoil: V = V + n * (spoil * fbm(V + np.asarray(near), 6, 3))[:, None]
    if uvd: U = U[:, ::-1]
    return net(label, V, F, m, uvl=U, near=near, R=R, **k)

def pipe(label, P, r, m, n=10, closed=False, uvo=1.):
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),))
    T = unit_vec((np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)); u = np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0]); Q = []
    for i in range(len(P)):
        u = u - T[i] * (u @ T[i]); u = u / np.linalg.norm(u); v = np.cross(T[i], u); a = np.linspace(0, 2 * pi, n + 1); Q.append(P[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
    Q = np.array(Q); Q = np.concatenate([Q, Q[:1]]) if closed else Q; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, 0], axis=0), axis=1))])
    return surface(label, Q, m, np.stack(np.broadcast_arrays(L[:, None] * uvo, np.linspace(0, 1, n + 1)[None] * .05), -1), reverse=True)

def picture(label, A, paint_color=True):
    A = np.asarray(A, float); h, w = A.shape[:2]
    if A.shape[2] == 3: A = np.concatenate([A, np.ones((h, w, 1))], 2)
    im = bpy.data.images.new(label, w, h, alpha=True); im.colorspace_settings.name = 'sRGB' if paint_color else 'Non-Color'
    im.pixels.foreach_set(A[::-1].astype('f4').ravel()); im.pack(); return im

# ---------------------------------------------------------------- material helpers
class M:
    def __init__(s, label, **k):
        s.m = bpy.data.materials.new(label); s.m.use_nodes = True; s.t = s.m.node_tree; s.n = s.t.nodes; s.b = s.n['Principled BSDF']; s.o = s.n['Material Output']; s.adjust(**k)
    def bond(s, v, g):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, g)
        elif isinstance(v, bpy.types.Node): s.t.links.new(v.outputs[0], g)
        else:
            if g.type == 'RGBA': v = (*np.broadcast_to(np.asarray(v, float).ravel()[:3] if np.ndim(v) else v, 3), 1.)
            g.default_value = v if np.isscalar(v) else tuple(float(x) for x in v)
    def d(s, kind_id, g=None, **p):
        x = s.n.new('ShaderNode' + kind_id)
        for a, v in p.items(): setattr(x, a, v)
        for a, v in (g or {}).items(): s.bond(v, x.inputs[a])
        return x
    AD = dict(paint_color='Base Color', rough='Roughness', metal='Metallic', normal='Normal', velvet='Sheen Weight', velvet_p='Sheen Roughness', velvet_r='Sheen Tint', reflect='Specular IOR Level',
              translucency='Transmission Weight', ior='IOR', coat='Coat Weight', coat_rough='Coat Roughness', six_fold='Subsurface Weight', six_color='Subsurface Radius', six_amount='Subsurface Scale', opacity='Alpha', heat_emit='Emission Color', heat_gain='Emission Strength')
    def adjust(s, **k):
        for a, v in k.items(): s.bond(v, s.b.inputs[s.AD[a]])
        return s
    uv = lambda s: s.d('TexCoord').outputs['UV']
    near = lambda s: s.d('NewGeometry').outputs['Position']
    def scaled(s, v, sc, loc=(0, 0, 0), rot=(0, 0, 0)): return s.d('Mapping', {'Vector': v, 'Scale': sc if np.ndim(sc) else (sc,) * 3, 'Location': loc, 'Rotation': rot}).outputs[0]
    def noise_at(s, v, sc=5., det=4., rgh=.55, outer=0.): return s.d('TexNoise', {'Vector': v, 'Scale': sc, 'Detail': det, 'Roughness': rgh, 'Distortion': outer}).outputs[0]
    def mat(s, op, a, b=0., c=0.):
        x = s.d('Math', operation=op); s.bond(a, x.inputs[0]); s.bond(b, x.inputs[1]); s.bond(c, x.inputs[2]); return x.outputs[0]
    def between(s, v, a, b, c=0., d_=1.): return s.d('MapRange', {'Value': v, 'From Min': a, 'From Max': b, 'To Min': c, 'To Max': d_}, interpolation_type='SMOOTHSTEP').outputs[0]
    def blend(s, f, a, b, variant='MIX'):
        x = s.d('Mix', data_type='RGBA', blend_type=variant); s.bond(f, x.inputs[0]); s.bond(a, x.inputs[6]); s.bond(b, x.inputs[7]); return x.outputs[2]
    def bump(s, h, power=.3, uz=.002, n=None):
        g = {'Strength': power, 'Distance': uz, 'Height': h}
        if n is not None: g['Normal'] = n
        return s.d('Bump', g).outputs[0]
    def roughness_noise(s, label, kind_id='GEOMETRY'):
        x = s.d('Attribute', attribute_name=label, attribute_type=kind_id); return x
    def tex(s, im, v=None, variant='Cubic', uz='CLIP'):
        x = s.d('TexImage', interpolation=variant, extension=uz); x.image = im
        if v is not None: s.bond(v, x.inputs[0])
        return x

def fabric(label, paint_color, ip=.0022, velvet=.6, rough=.85, jiggle=.22, bump=.35, fur=(1, 1, 1)):
    s = M(label); v = s.uv(); u = s.d('SeparateXYZ', {'Vector': v}); k = 2 * pi / ip; a = s.mat('SINE', s.mat('MULTIPLY', u.outputs[0], k)); b = s.mat('SINE', s.mat('MULTIPLY', u.outputs[1], k)); o = s.mat('MULTIPLY', a, b)
    n = s.noise_at(s.near(), 6., 5, .6, .6); n2 = s.noise_at(s.near(), 55., 3, .6); f = s.mat('MULTIPLY_ADD', s.mat('SUBTRACT', n, .5), 2 * jiggle, .5); f = s.mat('ADD', f, s.mat('MULTIPLY', s.mat('SUBTRACT', n2, .5), .25))
    fi = s.noise_at(s.scaled(v, (5., 22., 1.)), 2.4, 5, .62, 1.4); f = s.mat('ADD', f, s.mat('MULTIPLY', s.mat('SUBTRACT', fi, .5), 1.7 * jiggle)); f = s.mat('ADD', f, s.mat('MULTIPLY', o, .10))
    c = s.blend(f, np.asarray(paint_color) * .56, np.minimum(np.asarray(paint_color) * 1.44, 1))
    return s.adjust(paint_color=c, rough=rough, velvet=velvet, velvet_p=.38, velvet_r=fur, normal=s.bump(s.mat('MULTIPLY_ADD', o, .5, s.mat('MULTIPLY', n2, .8)), bump, .0009), reflect=.18).m

def paint(label, paint_color, rough=.5, dirty=None, bump=.08, reflect=.4):
    s = M(label); n = s.noise_at(s.near(), 9., 5, .6); c = s.blend(s.between(n, .5, .8, 0, .35), paint_color, np.asarray(paint_color) * .72 if dirty is None else dirty)
    return s.adjust(paint_color=c, rough=s.mat('MULTIPLY_ADD', s.noise_at(s.near(), 16., 4), .25, rough - .12), normal=s.bump(s.noise_at(s.near(), 60., 4), bump, .002), reflect=reflect).m

def metal(label, paint_color, rough=.28):
    s = M(label); n = s.noise_at(s.near(), 22., 5, .65); return s.adjust(paint_color=s.blend(s.between(n, .5, .78, 0, .55), paint_color, np.asarray(paint_color) * .32), metal=1., rough=s.mat('MULTIPLY_ADD', n, .35, rough - .15)).m

# ---------------------------------------------------------------- painted pictures (numpy)
def coord_grid(w, h, W, Hh):
    x, y = np.meshgrid((np.arange(W) + .5) / W * w - w / 2, h / 2 - (np.arange(Hh) + .5) / Hh * h); return x, y

def flat(x): return np.stack([x.ravel(), np.zeros(x.size)], 1)
rs = np.random.RandomState
def strand(label, P, r, m, paint_color=None):
    n, k = P.shape[:2]; h = bpy.data.hair_curves.new(label); h.add_curves([k] * n); h.attributes['position'].data.foreach_set('vector', P.astype('f4').ravel()); r = np.broadcast_to(np.asarray(r, 'f4'), (n, k)) if np.ndim(r) != 1 else np.broadcast_to(np.asarray(r, 'f4')[None], (n, k))
    (h.attributes.get('radius') or h.attributes.new('radius', 'FLOAT', 'POINT')).data.foreach_set('value', np.ascontiguousarray(r, 'f4').ravel())
    if paint_color is not None: h.attributes.new('paint_color', 'FLOAT_COLOR', 'CURVE').data.foreach_set('color', np.c_[paint_color, np.ones(n)].astype('f4').ravel())
    h.materials.append(m); o = bpy.data.objects.new(label, h); bpy.context.scene.collection.objects.link(o); return o
def _sm(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def _ellipsoid(P, c, r, R=None):
    q = P - np.asarray(c, float); q = q if R is None else q @ R; r = np.asarray(r, float); a = np.linalg.norm(q / r, axis=1); b = np.linalg.norm(q / r ** 2, axis=1); return a * (a - 1) / np.maximum(b, 1e-9)
def _capsule(P, a, b, r0, r1):
    a, b = np.asarray(a, float), np.asarray(b, float); u = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(P - a - u[:, None] * (b - a), axis=1) - (r0 + (r1 - r0) * u)

CHAIR = dict(near=np.array([-1.42, -1.12, 0]), R=turn(radians(15)))
CLOCK = dict(x=-.42, pendulum=(-.42, -.055, 1.765), extent=.265)
SIDE_TABLE = np.array([-.42, -1.62, 0.])
FUR = 1.                    # hair count multiplier (`room.py --fur`)
