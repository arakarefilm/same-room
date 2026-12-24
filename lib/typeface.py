"""The typeface of these films. No ready font: every letter is built from lines, arcs and curves.

    `y = Typeface(thickness_px=58)`
    `mask, glyph = y.mask`("Nobody was looking.", `extent=64`)   # coverage 0..1 and letter order 0..1
    `y.points`("HELLO", 200000)                            # points falling inside the letters (em units)
    `y.skeleton`("a")                                          # center lines for drawing as if written
Units: 1000 = one em. Capitals 700, lowercase 490, baseline 0.
"""
import math, functools
import numpy as np, cv2
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union
from shapely import affinity

H, X, A, D = 700.0, 490.0, 745.0, -205.0
THIN = 0.92          # horizontal stroke slightly thinner than vertical: the eye sees them as equal
OVERLAP = 9.0            # overshoot of a round letter below the baseline and above the top


def L(*p):
    return np.array(p, float).reshape(-1, 2)


def E(cx, cy, rx, ry, a0, a1, n=2.16, k=64):
    a = np.radians(np.linspace(a0, a1, k))
    c, s = np.cos(a), np.sin(a)
    f = 2.0 / n
    return np.stack([cx + rx * np.sign(c) * np.abs(c) ** f, cy + ry * np.sign(s) * np.abs(s) ** f], 1)


def Bz(*p, k=26):
    """Cubic curves end to end: p0, (c1, c2, p1), (c1, c2, p2)..."""
    p = np.array(p, float).reshape(-1, 2)
    out = [p[:1]]
    t = np.linspace(0, 1, k)[1:, None]
    for i in range(0, len(p) - 1, 3):
        a, b, c, d = p[i:i + 4]
        out.append((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d)
    return np.concatenate(out)


def J(*s):
    return np.concatenate(s)


def _letters(w):
    h = w / 2
    v = h * THIN
    b, t, xt = v, H - v, X - v
    ry, my = H / 2 - v + OVERLAP, H / 2
    xry, xm = X / 2 - v + OVERLAP, X / 2
    xo, bo = X - v + OVERLAP, v - OVERLAP
    dot_r = max(w * 0.64, 30)
    G = {}

    def add_on(label, *line, segments=None, closed=(), point=(), fine=None):
        G[label] = dict(c=[np.asarray(c, float) for c in line], segments=segments, closed=set(closed), point=list(point), fine=fine or {})

    upright = lambda x, y0=0, y1=H: L(x, y0, x, y1)

    def slanted(x0, y0, x1, y1, a=90, u=90):
        """Slanted line with extended ends; the excess is cut off by the clip box."""
        d = np.array([x1 - x0, y1 - y0], float); d /= np.hypot(*d)
        return L(x0 - d[0] * a, y0 - d[1] * a, x1 + d[0] * u, y1 + d[1] * u)

    def zigzag(*p):
        p = np.array(p, float).reshape(-1, 2)
        a = p[0] + (p[0] - p[1]) / np.hypot(*(p[0] - p[1])) * 90
        z = p[-1] + (p[-1] - p[-2]) / np.hypot(*(p[-1] - p[-2])) * 90
        return np.concatenate([[a], p[1:-1], [z]])

    band = (-999, 999, 0, H)
    # --- capitals
    add_on('A', zigzag(20, 0, 292, H - 6, 564, 0), L(110, 212, 474, 212), segments=band)
    m = 372
    add_on('B', upright(0), J(L(0, t, 205, t), E(205, (t + m) / 2, 150, (t - m) / 2, 90, -90), L(205, m, 0, m)),
         J(L(0, m, 220, m), E(220, (m + b) / 2, 178, (m - b) / 2, 90, -90), L(220, b, 0, b)))
    add_on('C', E(322, my, 322, ry, 47, 313))
    add_on('D', upright(0), J(L(0, t, 190, t), E(190, my, 330, my - v, 90, -90), L(190, b, 0, b)))
    add_on('E', upright(0), L(0, t, 382, t), L(0, 360, 340, 360), L(0, b, 390, b))
    add_on('F', upright(0), L(0, t, 375, t), L(0, 342, 328, 342))
    add_on('G', J(E(328, my, 328, ry, 45, 357), L(655, 332, 392, 332)))
    add_on('H', upright(0), upright(490), L(0, 360, 490, 360))
    add_on('I', upright(0))
    add_on('J', J(L(262, H, 262, 196), E(131, 196, 131, 196 - bo, 0, -168)))
    add_on('K', upright(0), slanted(0, 232, 408, H, 0), slanted(142, 395, 432, 0, 0), segments=(-h, 999, 0, H))
    add_on('L', upright(0), L(0, b, 366, b))
    add_on('M', upright(0), upright(610), zigzag(0, H, 305, 132, 610, H), segments=(-h, 610 + h, 0, H))
    add_on('N', upright(0), upright(500), slanted(0, H, 500, 0), segments=(-h, 500 + h, 0, H))
    add_on('O', E(356, my, 356, ry, 0, 360), closed=[0])
    m = 312
    add_on('P', upright(0), J(L(0, t, 205, t), E(205, (t + m) / 2, 184, (t - m) / 2, 90, -90), L(205, m, 0, m)))
    add_on('Q', E(356, my, 356, ry, 0, 360), L(432, 178, 662, -34), closed=[0])
    m = 326
    add_on('R', upright(0), J(L(0, t, 205, t), E(205, (t + m) / 2, 180, (t - m) / 2, 90, -90), L(205, m, 0, m)),
         slanted(208, m, 410, 0, 0), segments=(-h, 999, 0, H))
    to = H - v + OVERLAP
    S = Bz(402, 566, 372, 650, 306, to, 218, to, 106, to, 34, 616, 34, 524, 34, 424, 112, 390, 216, 361,
           332, 329, 424, 290, 424, 182, 424, 72, 336, bo, 218, bo, 112, bo, 34, 54, 8, 152)
    add_on('S', S)
    add_on('T', L(0, t, 494, t), upright(247))
    add_on('U', J(L(0, H, 0, 240), E(242, 240, 242, 240 - bo, 180, 360), L(484, 240, 484, H)))
    add_on('V', zigzag(16, H, 280, 6, 544, H), segments=band)
    add_on('W', zigzag(12, H, 214, 6, 420, H - 6, 626, 6, 828, H), segments=band)
    add_on('X', slanted(18, 0, 486, H), slanted(30, H, 498, 0), segments=band)
    add_on('Y', zigzag(12, H, 254, 306, 496, H), upright(254, 0, 320), segments=band)
    add_on('Z', L(16, t, 436, t, 4, b, 446, b), segments=(-8, 999, 0, H))
    # --- lowercase
    r = 226
    hoop = E(r, xm, r, xry, 0, 360)
    add_on('a', hoop, upright(2 * r, 0, X), closed=[0])
    add_on('b', hoop, upright(0, 0, A), closed=[0])
    add_on('c', E(r, xm, r, xry, 47, 313))
    add_on('d', hoop, upright(2 * r, 0, A), closed=[0])
    if w <= 119: add_on('e', J(L(6, 258, 2 * r, 258), E(r, xm, r, xry, 3, 316)))
    else: add_on('e', L(6, 258, 2 * r, 258), E(r, xm, r, xry, -math.degrees(math.asin(min((v - 13) / xry, .9))), 316))      # in bold the stem and bowl are drawn separately: as one line the corner stuck out
    add_on('f', J(L(104, 0, 104, 590), E(232, 590, 128, A - v - 590 + 6, 180, 74)), L(0, xt, 250, xt))
    add_on('g', hoop, J(L(2 * r, X, 2 * r, -14), E(r + 4, -14, r - 4, -14 - (D + v), 0, -152)), closed=[0])
    arch = lambda x, g: J(L(x, 262), E(x + g / 2, 280, g / 2, xo - 280, 180, 0), L(x + g, 280, x + g, 0))
    add_on('h', upright(0, 0, A), arch(0, 404))
    add_on('ı', upright(0, 0, X))
    add_on('i', upright(0, 0, X), point=[(0, 650, dot_r)])
    add_on('j', J(L(104, X, 104, -50), E(4, -50, 100, -50 - (D + v), 0, -96)), point=[(104, 650, dot_r)])
    add_on('k', upright(0, 0, A), slanted(0, 158, 322, X, 0), slanted(112, 276, 350, 0, 0), segments=(-h, 999, 0, A))
    G['k']['cut_list'] = {1: (-h, 999, 0, X)}
    add_on('l', upright(0, 0, A))
    add_on('m', upright(0, 0, X), arch(0, 350), arch(350, 350))
    add_on('n', upright(0, 0, X), arch(0, 404))
    add_on('o', E(232, xm, 232, xry, 0, 360), closed=[0])
    add_on('p', hoop, upright(0, D, X), closed=[0])
    add_on('q', hoop, upright(2 * r, D, X), closed=[0])
    add_on('r', upright(0, 0, X), J(L(0, 262), E(190, 280, 190, xo - 280, 180, 66)))
    q = lambda y: y * (X / H)
    s = Bz(296, 388, 274, 452, 226, xo, 162, xo, 82, xo, 26, 430, 26, 362, 26, 292, 84, 270, 162, 250,
           248, 228, 316, 200, 316, 126, 316, 52, 250, bo, 164, bo, 86, bo, 28, 42, 6, 112)
    add_on('s', s)
    add_on('t', J(L(104, 640, 104, 138), E(222, 138, 118, 138 - bo, 180, 278)), L(0, xt, 248, xt))
    add_on('u', J(L(0, X, 0, 206), E(202, 206, 202, 206 - bo, 180, 360), L(404, 206, 404, X)))
    add_on('v', zigzag(12, X, 210, 6, 408, X), segments=(-999, 999, 0, X))
    add_on('w', zigzag(10, X, 160, 6, 316, X - 6, 472, 6, 622, X), segments=(-999, 999, 0, X))
    add_on('x', slanted(12, 0, 366, X), slanted(20, X, 374, 0), segments=(-999, 999, 0, X))
    add_on('y', slanted(12, X, 210, 6, 90, 0), slanted(408, X, 126, D), segments=(-999, 999, D, X))
    add_on('z', L(12, xt, 326, xt, 4, b, 336, b), segments=(-8, 999, 0, X))
    # --- digits
    add_on('0', E(226, my, 226, ry, 0, 360, 2.25), closed=[0])
    add_on('1', upright(168), slanted(0, 566, 168, H - 8, 0, 60), segments=(-999, 168 + h, 0, H))
    add_on('2', J(Bz(14, 508, 26, 622, 108, to, 214, to, 326, to, 404, 628, 404, 524, 404, 420, 336, 352, 262, 278),
                L(4, b, 424, b)), segments=(-8, 999, 0, 999))
    add_on('3', Bz(20, 556, 48, 650, 118, to, 202, to, 306, to, 378, 632, 378, 536, 378, 440, 306, 380, 180, 380),
         Bz(180, 380, 320, 380, 408, 306, 408, 196, 408, 82, 322, bo, 206, bo, 106, bo, 28, 62, 4, 168))
    add_on('4', L(338, H + 60, 338, 0), J(slanted(338, H, 6, 186, 60, 0), L(446, 186)), segments=(-20, 999, 0, H))
    add_on('5', J(L(382, t, 78, t, 52, 372), Bz(52, 372, 96, 424, 150, 444, 212, 444, 326, 444, 410, 358, 410, 232,
                                             410, 96, 322, bo, 204, bo, 106, bo, 34, 58, 6, 158)))
    lower = 222
    add_on('6', E(218, lower, 218, lower - bo, 0, 360), Bz(0, lower, 0, 430, 120, 610, 330, H - 12), closed=[0], segments=(-999, 999, -99, H))
    add_on('7', L(0, t, 420, t, 138, -60), segments=(-999, 999, 0, H))
    add_on('8', E(216, (374 + to) / 2, 174, (to - 374) / 2, 0, 360), E(216, (374 + bo) / 2, 212, (374 - bo) / 2, 0, 360), closed=[0, 1])
    add_on('9', E(218, H - lower, 218, lower - bo, 0, 360), Bz(436, H - lower, 436, H - 430, 316, 90, 106, 12), closed=[0], segments=(-999, 999, 0, 999))
    # --- punctuation
    add_on('.', point=[(0, dot_r - 4, dot_r)])
    add_on(',', L(8, 40, -34, -104), point=[(0, dot_r - 4, dot_r)])
    add_on(':', point=[(0, dot_r - 4, dot_r), (0, X - dot_r, dot_r)])
    add_on(';', L(8, 40, -34, -104), point=[(0, dot_r - 4, dot_r), (0, X - dot_r, dot_r)])
    add_on('…', point=[(i * 178, dot_r - 4, dot_r) for i in range(3)])
    add_on('!', upright(0, 196, H), point=[(0, dot_r - 4, dot_r)])
    add_on('?', J(Bz(6, 536, 26, 636, 100, to, 190, to, 292, to, 366, 634, 366, 540, 366, 390, 184, 410, 184, 246), L(184, 196)),
         point=[(184, dot_r - 4, dot_r)])
    add_on("'", L(0, 470, 0, H))
    add_on('’', L(14, H, -22, 520))
    add_on('‘', L(-14, H, 22, 520))
    add_on('"', L(0, 470, 0, H), L(118, 470, 118, H))
    add_on('“', L(-14, H, 22, 520), L(108, H, 144, 520))
    add_on('”', L(14, H, -22, 520), L(136, H, 100, 520))
    add_on('-', L(0, 252, 220, 252))
    add_on('–', L(0, 252, 400, 252))
    add_on('—', L(0, 252, 700, 252))
    add_on('(', E(230, 270, 230, 520, 138, 222))
    add_on(')', E(0, 270, 230, 520, 42, -42))
    add_on('/', L(0, -80, 300, H + 40))
    add_on('+', L(0, 262, 400, 262), L(200, 62, 200, 462))
    add_on('=', L(0, 178, 400, 178), L(0, 346, 400, 346))
    add_on('×', L(0, 92, 330, 422), L(0, 422, 330, 92))
    add_on('%', E(122, 540, 122, 150, 0, 360), E(520, 160, 122, 150, 0, 360), L(540, H, 102, 0), closed=[0, 1])
    add_on('²', J(Bz(8, 612, 14, 672, 60, 704, 112, 704, 172, 704, 212, 668, 212, 618, 212, 566, 176, 534, 136, 496), L(4, 372, 226, 372)))
    add_on('°', E(100, 594, 100, 104, 0, 360), closed=[0])
    add_on('∇', L(0, t, 520, t, 260, 20, 0, t, 60, t))
    add_on('·', point=[(0, 258, dot_r)])
    # --- accented letters
    tail = lambda x: Bz(x + 4, 14, x, -14, x - 6, -36, x - 10, -58, x + 60, -52, x + 92, -86, x + 88, -124, x + 84, -170, x + 26, -194, x - 62, -180)
    spoon = lambda x, y: E(x, y + 74, 112, 84, 198, 342)

    def sign(fresh, original, extra=None, point=()):
        g = G[original]
        G[fresh] = dict(c=g['c'] + ([extra] if extra is not None else []), segments=None, closed=set(g['closed']), point=g['point'] + list(point),
                       fine={len(g['c']): .8} if extra is not None else {}, cut_list={i: g['segments'] for i in range(len(g['c']))} if g['segments'] else {})

    sign('Ç', 'C', tail(330)); sign('ç', 'c', tail(236))
    sign('Ş', 'S', tail(220)); sign('ş', 's', tail(166))
    sign('Ğ', 'G', spoon(330, 762)); sign('ğ', 'g', spoon(r, 566))
    sign('İ', 'I', point=[(0, 836, dot_r)])
    for bk, x, y in (('Ö', 356, 836), ('Ü', 242, 836), ('ö', 232, 650), ('ü', 202, 650)):
        sign(bk, {'Ö': 'O', 'Ü': 'U', 'ö': 'o', 'ü': 'u'}[bk], point=[(x - 104, y, dot_r), (x + 104, y, dot_r)])
    circumflex = lambda x, y: L(x - 96, y, x, y + 92, x + 96, y)
    sign('â', 'a', circumflex(r, 578)); sign('î', 'ı', circumflex(0, 578)); sign('û', 'u', circumflex(202, 578))
    sign('Â', 'A', circumflex(292, 764)); sign('Î', 'I', circumflex(0, 764)); sign('Û', 'U', circumflex(242, 764))
    return G


class Typeface:
    def __init__(self, thickness_px=58, gap=None):
        self.w = float(thickness_px)
        self.G = _letters(self.w)
        self.between = 182 - self.w * 0.32 if gap is None else gap

    @functools.lru_cache(None)
    def outline(self, ch):
        g = self.G.get(ch)
        if g is None:
            raise KeyError(f'not in typeface: {ch!r}')
        cut_list = g.get('cut_list') or {}
        shine = []
        for i, c in enumerate(g['c']):
            w = self.w * g['fine'].get(i, 1)
            q = c / [1, THIN]
            if i in g['closed']:
                p = Polygon(q).buffer(w / 2, join_style='round').difference(Polygon(q).buffer(-w / 2, join_style='round'))
            else:
                sharp_len = np.hypot(*np.diff(q, axis=0).T) > 1e-6
                q = np.concatenate([q[:1], q[1:][sharp_len]])
                p = LineString(q).buffer(w / 2, cap_style='flat', join_style='mitre', mitre_limit=6)
            p = affinity.scale(p, 1, THIN, origin=(0, 0))
            k = cut_list.get(i, g['segments'])
            if k:
                p = p.intersection(box(k[0], k[2], k[1], k[3]))
            shine.append(p)
        shine += [Point(x, y).buffer(rr, 24) for x, y, rr in g['point']]
        return unary_union(shine)

    @functools.lru_cache(None)
    def _side(self, ch):
        """Left and right bounds of the letter at every height (for spacing)."""
        s = self.outline(ch); x0, _, x1, _ = s.bounds
        ys = np.arange(-190, 860, 14.0)
        left, right = np.full(len(ys), np.nan), np.full(len(ys), np.nan)
        for i, y in enumerate(ys):
            k = s.intersection(LineString([(-2000, y), (3000, y)]))
            if not k.is_empty:
                left[i], _, right[i], _ = k.bounds
        return ys, left, right, x0, x1

    @functools.lru_cache(None)
    def advance(self, a, b):
        """Where b sits after a: the area of the gap between two letters stays the same."""
        if a == ' ' or b == ' ':
            return None
        ys, _, ra, _, xa = self._side(a); _, lb, _, xb, _ = self._side(b)
        d = 118
        upper = H if (a.isupper() or b.isupper() or a.isdigit() or b.isdigit()) else X
        z = (ys > 0) & (ys < upper)
        R = np.where(np.isnan(ra), xa - d, np.maximum(ra, xa - d))[z]
        Lf = np.where(np.isnan(lb), xb + d, np.minimum(lb, xb + d))[z]
        avg = float(np.mean(R - Lf)) + self.between
        full_set = ra - lb
        for k in range(1, 3):
            full_set = np.fmax(full_set, np.fmax(np.roll(ra, k) - lb, np.roll(ra, -k) - lb))
        min_val = np.nanmax(full_set) + self.between * .42 if np.any(~np.isnan(full_set)) else -1e9
        if a in '.,:;…!?·' or b in '.,:;…!?·':      # keeps punctuation from sticking to digits and letters
            min_val = max(min_val, xa - xb + self.between * (.62 if b in '.,…' and not b.isdigit() and not a.isdigit() else .78))
        return max(avg, min_val)

    def typeset(self, text, spacing_of=0.0, aligned_digits=False):
        """[(letter, x)] and total width. `spacing_of`: extra letter spacing as a fraction of the em."""
        x, on, out = 0.0, None, []
        extra = spacing_of * 1000
        for ch in text:
            if ch == ' ':
                if on is not None:
                    x += self._side(on)[4]
                x += 262 + extra * 1.6; on = None
                continue
            if on is not None:
                adv = self.advance(on, ch) + extra
                if aligned_digits and on.isdigit() and ch.isdigit():
                    adv = (self._side(on)[3] + self._side(on)[4]) / 2 + 590 + extra - (self._side(ch)[3] + self._side(ch)[4]) / 2
                x += adv
            else:
                x -= self._side(ch)[3]
            out.append((ch, x)); on = ch
        width = x + (self._side(on)[4] if on else 0)
        return out, width

    def outlines(self, text, **k):
        d, width = self.typeset(text, **k)
        return [affinity.translate(self.outline(c), x, 0) for c, x in d], width

    def mask(self, text, extent=64, margin=None, ss=5, **k):
        """Letter order map the same size as the coverage (0..1). Baseline at pixel `self.base`."""
        pol, width = self.outlines(text, **k)
        o = extent / 1000
        margin = int(extent * .35) if margin is None else margin
        W, HH = int(math.ceil(width * o)) + 2 * margin, int(math.ceil((900 + 230) * o)) + 2 * margin
        self.base = margin + 900 * o
        im = np.zeros((HH * ss, W * ss), np.uint8); nth = np.zeros((HH, W), np.float32)
        d, _ = self.typeset(text, **k)
        for i, p in enumerate(pol):
            for g in getattr(p, 'geoms', [p]):
                if g.is_empty or g.geom_type != 'Polygon':
                    continue
                hal = [np.round((np.c_[np.array(r.coords)[:, 0] * o + margin, self.base - np.array(r.coords)[:, 1] * o] * ss - .5) * 16).astype(np.int32)
                       for r in [g.exterior, *g.interiors]]
                single = np.zeros_like(im); cv2.fillPoly(single, hal, 255, shift=4); np.maximum(im, single, out=im)
            x0, _, x1, _ = p.bounds
            a, b = int(x0 * o + margin) - 2, int(x1 * o + margin) + 3
            nth[:, max(a, 0):b] = np.maximum(nth[:, max(a, 0):b], (i + .5) / len(pol))
        return cv2.resize(im, (W, HH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, nth

    def points(self, text, n, seed=0, **k):
        """n points spread evenly inside the letters; em units, x centered."""
        m, _ = self.mask(text, extent=420, margin=4, ss=2, **k)
        rng = np.random.default_rng(seed)
        p = np.cumsum(m.ravel().astype(np.float64)); i = np.searchsorted(p, rng.random(n) * p[-1])
        y, x = np.divmod(i, m.shape[1])
        return np.c_[(x + rng.random(n) - m.shape[1] / 2) / .42, (self.base - y - rng.random(n)) / .42]

    def skeleton(self, ch):
        g = self.G[ch]
        return g['c'], g['point']


if __name__ == '__main__':
    import sys
    row = ["AÂBCÇDEFGĞHIİJKLMN", "OÖPQRSŞTUÜVWXYZ 0123456789", "abcçdefgğhıijklmnoöpqrsştuüvwxyz",
             "One day you look back and nothing is the same.", "Nobody turned off the light — it has burned for 4.2 billion years!",
             "“You are trembling too…” (99.8%) 09:50:45 + 1×2=2; ?"]
    frame = np.zeros((980, 1800), np.float32); y0 = 10
    for i, s in enumerate(row):
        w = [30, 46, 58, 58, 84, 58][i]; yz = Typeface(w); m, _ = yz.mask(s, extent=[92, 78, 80, 62, 66, 56][i])
        hh, ww = m.shape; ww = min(ww, 1790); frame[y0:y0 + hh, 5:5 + ww] = np.maximum(frame[y0:y0 + hh, 5:5 + ww], m[:, :ww]); y0 += int(hh * .98)
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 'typeface.png', (255 * (1 - frame * .92)).astype(np.uint8))
