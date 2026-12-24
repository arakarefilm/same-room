"""SAME ROOM: the framed photograph on the console. The print comes from the nine graying steps produced by `portrait.py`."""
from kit import *
from wood import wood

PHOTO = dict(near=np.array([1.215, -.262, .6]), R=turn(radians(-16)) @ turn(radians(-7), 'x'), width=.118, extent=.1573)      # turned toward the camera and lamp, leaning slightly back
_D = {}


def print_art(kk):
    """Blends the two neighboring graying steps."""
    pathway = os.path.join(D, 'data', 'mother.npy')
    if not os.path.exists(pathway): return np.full((40, 30, 3), .45)         # the print may not have been sent for a quick preview
    if 'a' not in _D: _D['a'] = np.load(pathway, mmap_mode='r')
    A = _D['a']; u = float(np.clip(kk, 0, 1)) * (len(A) - 1); i = min(int(u), len(A) - 2); f = u - i; return (np.asarray(A[i], 'f4') * (1 - f) + np.asarray(A[i + 1], 'f4') * f) / 65535


def slat(label, w, h, profile_pts, m, R, near):
    """Mitered frame. `profile_pts`: (inside-to-outside distance, protrusion) points."""
    pr = np.asarray(profile_pts, float); sx = np.array([-1, 1, 1, -1]); sz = np.array([-1, -1, 1, 1])
    for i in range(4):
        j = (i + 1) % 4; n = 40; s = np.linspace(0, 1, n)[None]; a = np.stack([sx[i] * (w / 2 + pr[:, 0]), -pr[:, 1], sz[i] * (h / 2 + pr[:, 0])], 1)[:, None]; b = np.stack([sx[j] * (w / 2 + pr[:, 0]), -pr[:, 1], sz[j] * (h / 2 + pr[:, 0])], 1)[:, None]
        P = a * (1 - s[..., None]) + b * s[..., None]; L = [w, h][i % 2]; k = np.r_[0, np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]; surface(label, P, m, np.dstack(np.broadcast_arrays((s - .5) * L + i * .7, k[:, None])), R=R, near=near)


def photo(p):
    kk = p['mother']; R, w, h = PHOTO['R'], PHOTO['width'], PHOTO['extent']; ah = wood('photo_frame', srgb('#6a3f22'), srgb('#2c170b'), .26, 2.4, .35); yz = metal('photo_gilt', srgb('#c39a55'), .3); e = .0215; H = h + 2 * e
    near = PHOTO['near'] + R @ np.array([0, 0, H / 2]) + [0, 0, .0015]
    q = np.linspace(0, pi, 14); outer = [(.0046, 0), (.0046, .0050)] + [(.0046 + .0084 * (1 - cos(t)), .0050 + .0062 * sin(t)) for t in q[1:-1]] + [(.0214, .0044), (.0214, -.0060)]
    slat('photo_frame', w, h, outer, ah, R, near); slat('photo_gilt', w, h, [(-.0004, .0004), (.0004, .0030), (.0020, .0040), (.0036, .0032), (.0048, .0020)], yz, R, near)
    s = M('photograph'); t = s.tex(picture('mother', print_art(kk)), s.uv(), uz='EXTEND'); y = s.noise_at(s.near(), 260., 3); s.adjust(paint_color=t.outputs[0], rough=.34, reflect=.35, coat=.25, coat_rough=.10, normal=s.bump(y, .05, .0004))
    n = 24; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing='ij'); X = (u - .5) * (w - .0070); Z = (v - .5) * (h - .0070); surface('photograph', np.stack([X, -.0008 - .0009 * (np.abs(2 * u - 1) ** 3 + np.abs(2 * v - 1) ** 3), Z], -1), s.m, np.stack([u, v], -1), R=R, near=near)
    kg = paint('photo_paper', srgb('#e9dfc8'), .5, srgb('#cdbb95'), .03); net('photo_paper', np.array([[-w / 2, -.0004, -h / 2], [w / 2, -.0004, -h / 2], [w / 2, -.0004, h / 2], [-w / 2, -.0004, h / 2]]), [[0, 1, 2, 3]], kg, R=R, near=near, flat=True)
    box_shape('photo_back', w + 2 * e - .004, .0045, h + 2 * e - .004, paint('photo_back', srgb('#3a2a1c'), .8), R @ np.array([0, .0070, 0]) + near, .001, R)
    box_shape('photo_stand', .045, .0030, h * .92, paint('photo_back2', srgb('#33241a'), .8), PHOTO['near'] + turn(radians(-16)) @ np.array([0, .052, h * .42]), .001, turn(radians(-16)) @ turn(radians(16), 'x'))
