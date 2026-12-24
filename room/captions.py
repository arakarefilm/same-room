"""The text of SAME ROOM: a mother's handwriting. Written live on screen; when erased it blends into the dust in the sunlight.
The things that change are circled in red pencil, as in a "spot the difference" game, and stay until the edit ends.
Picture (`film.py`) and pencil sound (`soundtrack.py`) read the same motion from here."""
import math
import numpy as np, cv2
from handwriting import Handwriting, circle
import timeline

EL = Handwriting(seed=3)
HEIGHT, FLOOR_Y = 86, .912            # cap height (1080p pixels), baseline (screen)


def writing_time(m):                    # time to write the sentence, s
    return .34 + .047 * len(m)


def sentences():
    """(t0, t1, text, size, x, baseline): all sentences on screen. x is the center."""
    L = [(a, b, m, HEIGHT, .5, FLOOR_Y) for a, b, m in timeline.CAPTIONS]; L += [(a, b, m, y, x, v) for a, b, m, y, x, v in timeline.CAPTIONS_SPECIAL]; return L


def _four_channels(k, z, spread):
    """R coverage, G time written, B shadow, A time of the shadow."""
    b = cv2.GaussianBlur(k, (0, 0), spread); zb = cv2.GaussianBlur(k * z, (0, 0), spread) / np.maximum(b, 1e-4); return np.dstack([k, z, np.clip(b * 1.9, 0, 1), np.where(b > 1e-4, zb, 1.)]).astype('f2')


def scroll(k, dx, dy):
    """Subpixel shift: puts the letter at its true place on screen."""
    return cv2.warpAffine(k, np.float32([[1, 0, dx], [0, 1, dy]]), k.shape[::-1], flags=cv2.INTER_LINEAR)


class Captioner:
    N = 5200
    def __init__(s, c):
        s.c = c; s.L = []; o = c.h / 1080
        for a, b, m, extent, x, v in sentences():
            y = EL.write_out(m); k, z = y.mask(extent * o, margin=int(46 * o)); h, w = k.shape; e = extent * o / 212; x0 = x * c.w - y.width * e / 2 - y.left; y0 = v * c.h - y.base; X, Y = math.floor(x0), math.floor(y0); k = scroll(k, x0 - X, y0 - Y)
            P, T = y.point(s.N, 5); P = np.stack([x0 + y.left + P[:, 0] * e, y0 + y.base - P[:, 1] * e, (P[:, 0] / max(y.width, 1)), T], 1).astype('f4').reshape(40, -1, 4)
            s.L.append(dict(t0=a, t1=b, write_out=writing_time(m), d=c.make_texture(w, h, 4, 'f2', _four_channels(k, z, 13 * o)), box_shape=(X, Y, w, h), n=c.make_texture(P.shape[1], 40, 4, 'f4', P, sampling_filter='nearest')))
        # edit: all circles in one texture, all labels in one texture. Times are seconds from the start of the edit.
        s.t0 = timeline.LABELS[0][0]; H, W = c.h, c.w; D, E = np.zeros((H, W, 4), 'f4'), np.zeros((H, W, 4), 'f4'); D[..., 1] = D[..., 3] = E[..., 1] = E[..., 3] = 99.
        for i, (a, m, (cx, cy, rx, ry), (lx, ly)) in enumerate(timeline.LABELS):
            p, g = circle(rx * o, ry * o, 20 + i, pencil=8.5 * o); k = np.zeros((H, W), 'f4'); z = np.full((H, W), 99., 'f4'); q = p + [cx * o, cy * o]; n = len(q); an = a - s.t0 + .24 * np.linspace(0, 1, n) ** .8
            for j in range(n - 1):
                r = (g[j] + g[j + 1]) / 4; x0, y0 = np.floor(np.minimum(q[j], q[j + 1]) - r - 2).astype(int).clip(0); x1, y1 = np.ceil(np.maximum(q[j], q[j + 1]) + r + 3).astype(int); x1, y1 = min(x1, W), min(y1, H)
                if x1 <= x0 or y1 <= y0: continue
                Y, X = np.mgrid[y0:y1, x0:x1] + .5; d = q[j + 1] - q[j]; u = np.clip(((X - q[j][0]) * d[0] + (Y - q[j][1]) * d[1]) / max(d @ d, 1e-6), 0, 1); v = np.clip(r - np.hypot(X - q[j][0] - u * d[0], Y - q[j][1] - u * d[1]) + .5, 0, 1).astype('f4')
                k[y0:y1, x0:x1] = np.maximum(k[y0:y1, x0:x1], v); z[y0:y1, x0:x1] = np.where(v > 0, np.minimum(z[y0:y1, x0:x1], an[j]), z[y0:y1, x0:x1])
            s._stamp(D, k, z, 0, 0, 5 * o)
            y = EL.write_out(f'{i + 1}. {m}'); k, z = y.mask(50 * o, margin=int(26 * o), thickness=1.25); h, w = k.shape; e = 50 * o / 212; s._stamp(E, k, a - s.t0 + .06 + .30 * z, int(lx * o - y.width * e / 2 - y.left), int(ly * o - y.base), 7 * o)
        s.D, s.E = (c.make_texture(W, H, 4, 'f2', x.astype('f2')) for x in (D, E)); s.zp = c.prog('flecks.frag', 'flecks.vert'); s.zv = c.ctx.vertex_array(s.zp, [])

    @staticmethod
    def _stamp(A, k, z, x, y, spread):
        """Stamps one drawing into the shared texture; later ones go on top."""
        h, w = k.shape; q = _four_channels(k, z, spread).astype('f4'); x0, y0 = max(x, 0), max(y, 0); x1, y1 = min(x + w, A.shape[1]), min(y + h, A.shape[0]); q = q[y0 - y:y1 - y, x0 - x:x1 - x]; a = A[y0:y1, x0:x1]
        m = q[..., 0] > .02; a[..., 1] = np.where(m, np.where(a[..., 0] > .02, np.minimum(a[..., 1], q[..., 1]), q[..., 1]), a[..., 1]); a[..., 0] = np.maximum(a[..., 0], q[..., 0]); m = q[..., 2] > a[..., 2]; a[..., 3] = np.where(m, q[..., 3], a[..., 3]); a[..., 2] = np.maximum(a[..., 2], q[..., 2])

    def draw_frame(s, t, light_up=1.):
        """Over the finished image (`c.screen_out`). `light_up`: brightness of the room; dust glints only in light."""
        import moderngl
        c = s.c; o = c.h / 1080
        for e in s.L:
            if e['t0'] <= t < e['t1'] + 1.4: x, y, w, h = e['box_shape']; c.draw_pass('pencil.frag', c.screen_out, blending='on', yz=e['d'], box_shape=(float(x), float(y), float(w), float(h)), u=float((t - e['t0']) / e['write_out']), erase=float(max(t - e['t1'], 0.)), paint_color=(.985, .955, .885), dark=.62, scale_factor=o, grain_amt=1.)
        if s.t0 <= t < timeline.LABELS_END:
            c.draw_pass('pencil.frag', c.screen_out, blending='on', yz=s.D, box_shape=(0., 0., float(c.w), float(c.h)), u=float(t - s.t0), erase=0., paint_color=(.80, .085, .055), dark=.38, scale_factor=o, grain_amt=1.6)
            c.draw_pass('pencil.frag', c.screen_out, blending='on', yz=s.E, box_shape=(0., 0., float(c.w), float(c.h)), u=float(t - s.t0), erase=0., paint_color=(.985, .955, .885), dark=.66, scale_factor=o, grain_amt=1.)
        for e in s.L:
            if e['t1'] <= t < e['t1'] + 3.6:
                c.send(s.zp, dict(nk=e['n'], extent=(float(c.w), float(c.h)), s=float(t - e['t1']), scale_factor=o, power=float(light_up))); c.screen_out.fb.use(); c.screen_out.fb.viewport = (0, 0, c.w, c.h); c._mode('add_on'); c.ctx.enable(moderngl.PROGRAM_POINT_SIZE); s.zv.render(moderngl.POINTS, s.N); c.ctx.disable(moderngl.BLEND)


def motion(fs=48000):
    """For the pencil sound: list of (start, duration, type, speed array). Speed 0..1, array sampled at 400 Hz."""
    L = []
    for a, b, m, extent, *_ in sentences():
        y, T = EL.write_out(m), writing_time(m); n = int(T * 400) + 1; v = np.zeros(n)
        for p, g, ta, tb in y.strokes:
            d = np.diff(p, axis=0); l = np.hypot(*d.T); i = np.linspace(ta, tb, len(l)) * T * 400; h = np.abs(d[:, 1]) / np.maximum(l, 1e-6) * .75 + .25; q = np.arange(int(ta * T * 400), min(int(tb * T * 400) + 1, n)); v[q] = np.maximum(v[q], np.interp(q, i, h)) if len(q) else 0
        L.append((a, T, 'typeface', v))
    for i, (a, m, (cx, cy, rx, ry), _) in enumerate(timeline.LABELS): n = 96; x = np.linspace(0, 1, n); L.append((a, .24, 'circle', np.sin(np.pi * x) ** .5 * (.7 + .3 * np.abs(np.cos(x * 7.2 + i)))))
    return L
