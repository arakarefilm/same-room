"""Handwriting in code: joined, slanted Turkish letters with varying pen pressure. No ready font; every letter is a pen movement.

    `e = Handwriting(seed=3)`
    `y = e.write_out`("Take a good look.")            # `y.strokes`: [(points, width, start, end)], time 0..1
    `m, z = y.mask(extent=78)`                    # coverage and the time each pixel is written (0..1); `extent`: cap height, pixels
    `y.point`(4000)                             # points falling on the lines (for dissolving into dust)
Units: lowercase body 100, capital 212, baseline 0. A letter: (width, body strokes, strokes added afterwards, whether it joins to the right).
A '|' inside a stroke means a corner: the pen is not lifted but the direction breaks.
"""
import numpy as np, cv2

K = '|'
G = {
    'a': (96, [[(74, 84), (58, 100), (30, 96), (8, 62), (6, 26), (22, 2), (44, 8), (64, 44), (76, 96), K, (70, 44), (72, 10), (84, 1), (98, 16)]], [], 1),
    'b': (78, [[(10, 40), (34, 104), (50, 176), (44, 210), (30, 206), (22, 150), (15, 60), (18, 12), (36, 0), (58, 20), (62, 58), (50, 82), (52, 70), (66, 66), (82, 74)]], [], 1),
    'c': (72, [[(66, 78), (56, 97), (34, 98), (10, 68), (5, 32), (20, 3), (44, 1), (72, 20)]], [], 1),
    'd': (98, [[(74, 84), (58, 100), (30, 96), (8, 62), (6, 26), (22, 2), (44, 8), (64, 50), (80, 130), (90, 208), K, (78, 100), (72, 34), (76, 6), (88, 1), (102, 16)]], [], 1),
    'e': (70, [[(8, 30), (32, 42), (56, 66), (54, 92), (36, 99), (14, 74), (7, 36), (20, 4), (42, 0), (70, 20)]], [], 1),
    'f': (62, [[(6, 30), (32, 104), (54, 178), (50, 212), (34, 204), (26, 130), (16, 10), (6, -76), (14, -104), (28, -88), (30, -40), (24, 2), K, (42, 8), (66, 24)]], [], 1),
    'g': (92, [[(74, 84), (58, 100), (30, 96), (8, 62), (6, 26), (22, 4), (44, 10), (64, 46), (76, 96), K, (66, 10), (52, -66), (32, -102), (10, -92), (14, -62), (50, -24), (94, 18)]], [], 1),
    'h': (92, [[(8, 34), (34, 104), (50, 176), (44, 210), (30, 206), (22, 150), (12, 40), (6, 0), K, (14, 40), (34, 84), (56, 98), (68, 80), (64, 36), (68, 6), (80, 1), (94, 16)]], [], 1),
    'ı': (46, [[(24, 94), (15, 40), (17, 8), (28, 0), (46, 16)]], [], 1),
    'j': (40, [[(24, 94), (12, 10), (0, -66), (-18, -102), (-40, -92), (-34, -62), (0, -24), (42, 18)]], [], 1),
    'k': (86, [[(8, 34), (34, 104), (50, 176), (44, 210), (30, 206), (22, 150), (12, 40), (6, 0), K, (14, 36), (36, 80), (58, 96), (66, 78), (48, 56), (22, 50), K, (44, 42), (58, 12), (72, 0), (88, 16)]], [], 1),
    'l': (52, [[(8, 34), (34, 104), (52, 176), (46, 210), (32, 206), (22, 140), (14, 46), (20, 6), (34, 0), (54, 18)]], [], 1),
    'm': (132, [[(12, 90), (22, 94), (20, 60), (8, 0), K, (18, 46), (36, 86), (54, 98), (62, 78), (56, 40), (50, 0), K, (60, 46), (78, 86), (96, 98), (106, 80), (102, 34), (106, 6), (118, 1), (134, 16)]], [], 1),
    'n': (92, [[(12, 90), (22, 94), (20, 60), (8, 0), K, (18, 46), (38, 86), (58, 98), (68, 80), (64, 34), (68, 6), (80, 1), (94, 16)]], [], 1),
    'o': (78, [[(52, 98), (28, 94), (8, 60), (8, 24), (26, 1), (50, 8), (68, 44), (66, 80), (50, 97), (46, 84), (60, 76), (82, 82)]], [], 1),
    'p': (80, [[(18, 92), (12, 40), (0, -50), (-6, -104), K, (6, -20), (20, 48), (42, 92), (64, 90), (72, 60), (60, 18), (38, 0), (20, 10)]], [], 0),
    'r': (64, [[(12, 90), (22, 94), (20, 60), (8, 0), K, (18, 48), (36, 86), (56, 96), (68, 84)]], [], 0),
    's': (66, [[(62, 80), (50, 97), (28, 96), (18, 78), (32, 58), (52, 40), (54, 16), (36, 0), (12, 2), (0, 16)]], [], 0),
    't': (54, [[(36, 166), (24, 90), (15, 34), (20, 4), (34, 0), (54, 18)]], [[(2, 108), (28, 112), (58, 110)]], 1),
    'u': (96, [[(14, 94), (6, 46), (10, 10), (28, 0), (50, 18), (72, 94), K, (64, 40), (68, 8), (80, 1), (96, 16)]], [], 1),
    'v': (76, [[(8, 92), (18, 86), (22, 40), (30, 2), (42, 14), (62, 60), (66, 94), (62, 82), (78, 82)]], [], 1),
    'w': (112, [[(12, 94), (6, 46), (12, 8), (26, 0), (44, 20), (57, 90), K, (52, 40), (57, 8), (72, 0), (90, 24), (100, 94), (97, 82), (114, 84)]], [], 1),
    'x': (80, [[(8, 90), (22, 96), (42, 52), (60, 4), (80, 14)]], [[(70, 98), (40, 50), (6, 0)]], 1),
    'q': (92, [[(74, 84), (58, 100), (30, 96), (8, 62), (6, 26), (22, 4), (44, 10), (64, 46), (76, 96), K, (66, 10), (54, -56), (46, -104), K, (64, -56), (92, 14)]], [], 1),
    'y': (92, [[(14, 94), (6, 50), (12, 14), (30, 8), (52, 32), (72, 94), K, (62, 10), (48, -66), (28, -102), (6, -92), (10, -62), (48, -24), (92, 18)]], [], 1),
    'z': (74, [[(8, 86), (26, 97), (62, 92), K, (38, 50), (4, 4), K, (26, 9), (50, 1), (76, 16)]], [], 1),
    'A': (124, [[(0, 2), (22, 50), (56, 140), (88, 210), K, (90, 130), (92, 40), (98, 6), (110, 2), (124, 16)]], [[(24, 74), (60, 80), (106, 80)]], 1),
    'B': (108, [[(40, 208), (26, 110), (12, 2)], [(8, 172), (30, 204), (72, 212), (96, 186), (82, 140), (38, 112), K, (76, 112), (98, 78), (86, 26), (48, 0), (8, 8)]], [], 0),
    'C': (104, [[(104, 172), (92, 206), (62, 208), (22, 160), (6, 80), (22, 14), (58, 0), (104, 26)]], [], 1),
    'D': (124, [[(40, 206), (26, 100), (14, 6), K, (30, 2)], [(4, 176), (34, 206), (82, 206), (118, 160), (112, 80), (74, 16), (28, 0), (4, 14)]], [], 0),
    'E': (100, [[(98, 180), (82, 208), (50, 208), (28, 176), (40, 134), (66, 118), K, (32, 110), (8, 70), (14, 18), (46, 0), (98, 24)]], [], 1),
    'F': (108, [[(66, 200), (52, 100), (34, 16), (14, 0), (-4, 16)], [(10, 176), (24, 202), (62, 200), (118, 210)]], [[(22, 104), (52, 110), (88, 108)]], 0),
    'G': (112, [[(104, 172), (92, 206), (62, 208), (22, 160), (6, 80), (22, 14), (56, 0), (88, 30), (98, 86), K, (62, 84)], [(98, 86), (90, 20), (104, 4), (118, 16)]], [], 1),
    'H': (124, [[(34, 206), (22, 100), (6, 2)], [(114, 210), (100, 110), (90, 30), (96, 2), (108, 2), (124, 16)]], [[(14, 104), (56, 112), (102, 110)]], 1),
    'I': (58, [[(44, 208), (30, 110), (20, 30), (26, 2), (40, 0), (58, 16)]], [], 1),
    'J': (70, [[(66, 208), (52, 110), (36, -10), (14, -40), (-10, -24)]], [], 0),
    'K': (112, [[(36, 206), (24, 100), (8, 2)], [(114, 208), (78, 160), (28, 104), K, (58, 92), (78, 40), (92, 4), (106, 2), (120, 16)]], [], 1),
    'L': (92, [[(82, 186), (76, 210), (58, 200), (46, 130), (28, 30), (8, 2), (2, 12), (30, 10), (60, 0), (94, 18)]], [], 1),
    'M': (156, [[(0, 0), (20, 110), (38, 206), K, (52, 110), (62, 34), K, (92, 120), (126, 210), K, (120, 110), (118, 20), (128, 1), (146, 16)]], [], 1),
    'N': (120, [[(0, 0), (18, 110), (36, 206), K, (58, 110), (82, 4), K, (98, 110), (122, 212)]], [], 0),
    'O': (120, [[(84, 206), (44, 190), (12, 110), (18, 24), (54, 0), (98, 40), (118, 130), (98, 198), (66, 204), (60, 176), (84, 160), (112, 176)]], [], 0),
    'P': (98, [[(38, 206), (26, 100), (10, 2)], [(6, 172), (30, 204), (76, 210), (102, 176), (86, 122), (30, 100)]], [], 0),
    'R': (108, [[(38, 206), (26, 100), (10, 2)], [(6, 172), (30, 204), (76, 210), (100, 178), (84, 126), (32, 104), K, (62, 84), (82, 30), (96, 2), (116, 16)]], [], 1),
    'S': (94, [[(96, 178), (80, 208), (48, 208), (30, 176), (50, 136), (78, 96), (78, 40), (48, 2), (14, 6), (0, 32)]], [], 0),
    'T': (104, [[(66, 202), (52, 100), (38, 20), (44, 0), (62, 6)], [(8, 178), (22, 204), (62, 200), (120, 210)]], [], 0),
    'U': (124, [[(20, 206), (8, 110), (10, 24), (36, 0), (74, 40), (106, 206), K, (94, 90), (94, 14), (106, 2), (124, 16)]], [], 1),
    'V': (104, [[(8, 196), (24, 204), (34, 110), (42, 4), K, (76, 90), (116, 210)]], [], 0),
    'W': (150, [[(8, 196), (24, 204), (30, 110), (40, 4), K, (62, 80), (84, 172), K, (86, 90), (96, 4), K, (124, 90), (160, 210)]], [], 0),
    'Y': (112, [[(20, 206), (12, 150), (28, 112), (62, 122), (104, 206), K, (86, 90), (66, -40), (40, -96), (12, -84), (20, -52), (62, -14), (112, 18)]], [], 1),
    'Z': (108, [[(10, 184), (30, 208), (70, 200), (112, 206), K, (62, 110), (4, 4), K, (40, 12), (74, 0), (112, 18)]], [], 1),
    '?': (70, [[(12, 168), (24, 204), (56, 208), (70, 176), (50, 128), (30, 92), (26, 60)]], [[(20, 6), (23, 3)]], 0),
    '!': (34, [[(34, 208), (24, 120), (18, 56)]], [[(12, 6), (15, 3)]], 0),
    '.': (34, [], [[(8, 5), (11, 2)]], 0),
    "'": (30, [], [[(24, 214), (22, 198), (14, 180)]], 0),
    '-': (56, [], [[(8, 62), (28, 66), (48, 63)]], 0),
    ',': (34, [], [[(14, 8), (13, -6), (2, -26)]], 0),
    '0': (72, [[(48, 206), (16, 160), (8, 60), (30, 2), (58, 40), (66, 140), (46, 205)]], [], 0),
    '1': (60, [[(14, 160), (48, 206), K, (36, 100), (24, 2)]], [], 0),
    '2': (80, [[(12, 164), (30, 204), (62, 196), (62, 146), (34, 68), (2, 4), K, (34, 11), (76, 6)]], [], 0),
    '3': (76, [[(16, 184), (42, 208), (68, 184), (52, 130), (28, 113), K, (62, 98), (62, 36), (34, 0), (2, 18)]], [], 0),
    '4': (84, [[(50, 206), (28, 140), (6, 74), K, (40, 70), (78, 78)], [(64, 132), (54, 64), (44, 0)]], [], 0),
    '5': (78, [[(78, 204), (32, 200), K, (18, 122), (50, 128), (66, 86), (48, 14), (6, 6)]], [], 0),
    '6': (72, [[(66, 204), (28, 150), (8, 60), (28, 0), (58, 30), (54, 84), (18, 70)]], [], 0),
    '7': (78, [[(10, 194), (40, 203), (80, 200), K, (50, 110), (28, 0)]], [[(24, 100), (68, 108)]], 0),
    '9': (76, [[(68, 180), (42, 206), (14, 170), (28, 122), (62, 150), (74, 196), K, (58, 90), (36, 0)]], [], 0),
    '8': (88, [[(80, 176), (56, 208), (26, 184), (44, 128), (72, 70), (56, 6), (20, 8), (14, 56), (48, 112), (84, 168)]], [], 0),
}
DOT = lambda x, y=138: [(x, y), (x + 3, y - 3)]
G['i'] = (46, G['ı'][1], [DOT(32)], 1); G['j'] = (40, G['j'][1], [DOT(32)], 1); G['İ'] = (58, G['I'][1], [DOT(56, 246)], 1)
G['ü'] = (96, G['u'][1], [DOT(32), DOT(66)], 1); G['ö'] = (78, G['o'][1], [DOT(34), DOT(66)], 1); G['Ü'] = (124, G['U'][1], [DOT(52, 244), DOT(92, 244)], 1); G['Ö'] = (120, G['O'][1], [DOT(64, 244), DOT(104, 244)], 0)
_JAWDA = lambda x: [(x, -4), (x - 3, -16), (x + 10, -26), (x + 2, -42), (x - 14, -40)]
G['ç'] = (72, G['c'][1], [_JAWDA(34)], 1); G['ş'] = (66, G['s'][1], [_JAWDA(28)], 0); G['Ç'] = (104, G['C'][1], [_JAWDA(50)], 1); G['Ş'] = (94, G['S'][1], [_JAWDA(36)], 0)
G['ğ'] = (92, G['g'][1], [[(34, 146), (46, 128), (66, 128), (84, 150)]], 1); G['Ğ'] = (112, G['G'][1], [[(54, 250), (70, 232), (92, 234), (108, 254)]], 1); G['â'] = (96, G['a'][1], [[(38, 128), (60, 152), (76, 126)]], 1)
TORSO = {**{c: [(9, 58), (24, 88), (48, 100), (74, 84)] for c in 'adgğâ'}, **{c: [(9, 56), (22, 84), (38, 96), (52, 98)] for c in 'oö'}}      # back of the round letter
TILT = .16                      # the letters are already drawn slanted; this is extra slant


def _bend(p, n=14):
    """Smooth curve through the points (centripetal Catmull-Rom)."""
    p = np.asarray(p, float)
    if len(p) == 2: return np.linspace(p[0], p[1], n)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); o = [p[:1]]
    for i in range(len(p) - 1):
        a, b, c, d = q[i:i + 4]; t0 = 0.; t1 = t0 + max(np.hypot(*(b - a)), 1e-3) ** .5; t2 = t1 + max(np.hypot(*(c - b)), 1e-3) ** .5; t3 = t2 + max(np.hypot(*(d - c)), 1e-3) ** .5; t = np.linspace(t1, t2, n)[1:, None]
        A1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b; A2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c; A3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2; B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3; o.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    return np.vstack(o)


def _arm(p):
    """Cornered stroke: pieces separated by '|', end to end."""
    L, s = [], []
    for q in p:
        if isinstance(q, str): L.append(s); s = [s[-1]]
        else: s.append(q)
    L.append(s); L = [_bend(x) if len(x) > 1 else np.asarray(x, float) for x in L]; return np.vstack([L[0]] + [x[1:] for x in L[1:]])


def _tie(a, ta, b, tb, n=16):
    """Link between two letters: leaves a in direction `ta`, enters b in direction `tb`."""
    d = np.hypot(*(b - a)); t = np.linspace(0, 1, n)[:, None]; ta, tb = ta / max(np.hypot(*ta), 1e-6) * d, tb / max(np.hypot(*tb), 1e-6) * d
    return (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * ta + (-2 * t ** 3 + 3 * t ** 2) * b + (t ** 3 - t ** 2) * tb


class Handwritten:
    def __init__(s, strokes, width): s.strokes, s.width = strokes, width

    def mask(s, extent=78, margin=None, ss=3, thickness=1.):
        """Coverage (0..1) and time written (0..1). `s.base`: row of the baseline, `s.left`: column where the text starts."""
        o = extent / 212.; margin = int(extent * .5) if margin is None else margin; W, H = int(np.ceil(s.width * o)) + 2 * margin, int(np.ceil(380 * o)) + 2 * margin; s.base, s.left = margin + 262 * o, margin
        m, z = np.zeros((H * ss, W * ss), 'f4'), np.full((H, W), 9., 'f4')
        for p, g, a, b in s.strokes:
            q = np.stack([s.left + p[:, 0] * o, s.base - p[:, 1] * o], 1) * ss; r = np.maximum(g * o * thickness * .5, .55) * ss; an = np.linspace(a, b, len(q))
            for i in range(len(q) - 1):
                R = max(r[i], r[i + 1]) + 2; x0, y0 = np.floor(np.minimum(q[i], q[i + 1]) - R).astype(int); x1, y1 = np.ceil(np.maximum(q[i], q[i + 1]) + R).astype(int) + 1; x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W * ss), min(y1, H * ss)
                if x1 <= x0 or y1 <= y0: continue
                Y, X = np.mgrid[y0:y1, x0:x1].astype('f4'); d = q[i + 1] - q[i]; l2 = max(d @ d, 1e-6); u = np.clip(((X - q[i][0]) * d[0] + (Y - q[i][1]) * d[1]) / l2, 0, 1); k = np.clip(r[i] + (r[i + 1] - r[i]) * u - np.hypot(X - q[i][0] - u * d[0], Y - q[i][1] - u * d[1]) + .5, 0, 1); m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], k)
                a0, b0, a1, b1 = x0 // ss, y0 // ss, (x1 + ss - 1) // ss, (y1 + ss - 1) // ss; t_ = an[i]; z[b0:b1, a0:a1] = np.minimum(z[b0:b1, a0:a1], np.where(cv2.resize((m[b0 * ss:min(b1 * ss, H * ss), a0 * ss:min(a1 * ss, W * ss)] > 0).astype('f4'), (a1 - a0, b1 - b0), interpolation=cv2.INTER_AREA) > 0, t_, 9.))
        return m.reshape(H, ss, W, ss).mean((1, 3)), np.minimum(z, 1.)

    def point(s, n, seed=1):
        """n points (units) at equal spacing along the lines and the times they are written."""
        r = np.random.default_rng(seed); P, T, L = [], [], []
        for p, g, a, b in s.strokes:
            d = np.hypot(*np.diff(p, axis=0).T); P.append((p[:-1], p[1:], g[:-1])); L.append(d); T.append(np.linspace(a, b, len(d)))
        l = np.concatenate(L); i = r.choice(len(l), n, p=l / l.sum()); A, B, W = (np.concatenate([x[k] for x in P]) for k in range(3)); u = r.random((n, 1)); return A[i] * (1 - u) + B[i] * u + r.normal(0, .28, (n, 2)) * W[i][:, None], np.concatenate(T)[i]


class Handwriting:
    def __init__(s, seed=3, pencil=11.5): s.seed, s.pencil = seed, pencil

    def write_out(s, text, extra=0.):
        """`extra`: extra space between letters (units)."""
        r = np.random.default_rng([s.seed] + [ord(c) for c in text]); x = 0.; strokes, draw_pass = [], []; last = None; branch = r.uniform(0, 6.3)
        for w in text.split(' '):
            last = None; draw_pass = []
            for c in w:
                if c in '.,?!': x += 9
                width, kk, delay_k, bond = G[c]; ol, turn = 1 + r.normal(0, .018), r.normal(0, .010); dy = 2.6 * np.sin(x / 260 + branch) + r.normal(0, .9)
                def near(p, vibrato=1.1):
                    p = [q if isinstance(q, str) else np.asarray(q, float) + r.normal(0, vibrato, 2) for q in p]; q = _arm(p) * ol; q[:, 0] += q[:, 1] * (TILT + turn); return q + [x, dy]
                fresh = [near(p) for p in kk]
                if fresh and last is not None and c not in 'cçsş?!':             # joined to c it reads as e, to s as 8: the pen is lifted there
                    a, ta = last; b = fresh[0][0]; tb = fresh[0][2] - b; first = kk[0][0]
                    if c in TORSO:                                              # round letters are entered from the left, following the back; the pen returns from the top
                        g_ = near(TORSO[c], .8); y0 = np.vstack([_tie(a, ta, g_[0], g_[1] - g_[0]), g_[1:]]); y0[-1] = b; fresh[0] = np.vstack([y0[-1:], fresh[0][1:]])
                    elif c in 'bfhkl' and a[1] - dy > 50:                       # from a letter ending high (o, b, v) to a tall letter: climb directly without going down
                        j = int(np.argmin(abs(fresh[0][:28, 1] - dy - 104))); fresh[0] = fresh[0][j:]; b = fresh[0][0]; y0 = _tie(a, ta, b, fresh[0][2] - b)
                    else: y0 = _tie(a, ta, b, np.array([.5, 1.]) if first[1] > 60 else tb)
                    strokes[-1] = np.vstack([strokes[-1], y0[1:], fresh[0][1:]]); fresh = fresh[1:]
                strokes += fresh
                if kk and bond: last = (strokes[-1][-1], strokes[-1][-1] - strokes[-1][-3])
                else: last = None
                draw_pass += [near(p, .6) for p in delay_k]; x += width * ol + 5 + extra + r.normal(0, 1.6) + (7 if not bond else 0)
            strokes += draw_pass; x += 58 + r.normal(0, 3)                             # dots and hooks are added when the word is finished
        # pressure: downstrokes thick, upstrokes thin; ends taper. Timing: slow on curves, short pause when the pen lifts
        o, T = [], 0.
        for p in strokes:
            d = np.diff(p, axis=0); l = np.hypot(*d.T); l = np.maximum(l, 1e-4); cum_in = np.concatenate([[0], np.cumsum(l)]); L_ = cum_in[-1]; descent = np.concatenate([(-d[:, 1] / l), [(-d[-1, 1] / l[-1])]]); g = 1 + .34 * np.clip(descent, -1, 1)
            k_ = np.ones(7) / 7; g = np.convolve(np.pad(g, 3, 'edge'), k_, 'valid') if len(g) > 7 else g; tip = np.minimum(cum_in, L_ - cum_in); g = g * (.55 + .45 * np.clip(tip / 16, 0, 1)) * (1 + .06 * np.sin(cum_in / 23 + r.uniform(0, 6)))
            if L_ < 16: g = np.full(len(p), 1.45)                               # dot
            o.append((p, g * s.pencil, T, T + L_ + 14)); T += L_ + 60
        T -= 46; return Handwritten([(p, g, a / T, min(b / T, 1.)) for p, g, a, b in o], x - 58)


def circle(rx, ry, seed=1, kind=1.14, pencil=9.):
    """Hand-drawn circle: does not return exactly to where it began, is passed quickly. Units: pixels."""
    r = np.random.default_rng(seed); a = np.linspace(0, 2 * np.pi * kind, 150) + r.uniform(1.9, 2.5); u = np.linspace(0, 1, 150); stem = 1 + .05 * np.sin(a * 2 + r.uniform(0, 6)) + .025 * np.sin(a * 3 + r.uniform(0, 6)); p = np.stack([rx * stem * (1.03 - .07 * u) * np.cos(a), ry * stem * (.95 + .09 * u) * np.sin(a)], 1)
    c, s_ = np.cos(r.normal(-.05, .05)), np.sin(r.normal(-.05, .05)); p = p @ np.array([[c, s_], [-s_, c]]); g = pencil * (.8 + .3 * np.sin(a + .6)) * np.clip(np.minimum(u, 1 - u) * 12 + .35, 0, 1); return p, g


if __name__ == '__main__':
    import sys
    e = Handwriting(); L = sys.argv[2:] or ['a b c ç d e f g ğ h ı i j k l m n o ö p r s ş t u ü v y z â', 'A B C Ç D E F G Ğ H I İ J K L M', 'N O Ö P R S Ş T U Ü V Y Z ? ! . ,']
    S = np.full((len(L) * 170 + 40, 1500), .22, 'f4')
    for i, m in enumerate(L):
        y = e.write_out(m); k, z = y.mask(78); h, w = k.shape; w = min(w, 1480); S[10 + i * 170:10 + i * 170 + min(h, S.shape[0] - 10 - i * 170), 10:10 + w] += (k[:min(h, S.shape[0] - 10 - i * 170), :w]) * .75
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 'handwriting.png', (np.clip(S, 0, 1) * 255).astype('u1'))
