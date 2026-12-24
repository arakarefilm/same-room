"""A singing human: the air pulse of the vocal folds (LF model) passes from glottis to lips through a tube of 44 sections (Kelly-Lochbaum waveguide).
Vowels are mouth shapes: tongue position, tongue height, lip opening. The shapes are found by searching against known formant peaks. No samples.

    `y = song`([(s, semitone, duration), ...], 110., [(s, 'a'), ...], `duration`)    # one voice
    `python voice.py`                                                             # searches the vowels again and prints them
"""
import math, os
import numpy as np, numba as nb
from scipy import signal
from synth import SR, n_, lowpass, highpass, band, filtered

TARGET = {'a': (700, 1130, 2500), 'o': (470, 830, 2450), 'u': (330, 740, 2300), 'e': (520, 1750, 2520), 'i': (300, 2150, 2900), 'ö': (440, 1480, 2300)}
# search result: (tongue position 0..1, tongue gap, lip gap)
SHAPE = {}


def pipe(lang, spacing_of, lip, n=44):
    """Diameters of the vocal tract (glottis to lips)."""
    x = np.arange(n) / (n - 1); d = np.where(x < .15, .62, np.where(x < .27, 1.12, 1.5)); u = np.clip(np.abs(x - lang) / .26, 0, 1); k = .5 + .5 * np.cos(np.pi * u); d = np.where(x > .15, d + (spacing_of - d) * k, d)
    w = np.clip((x - .90) / .06, 0, 1); d = d * (1 - w) + lip * w; return np.maximum(d, .12)


def reflection(d):
    A = d * d; r = np.zeros(len(d)); r[1:] = (A[:-1] - A[1:]) / (A[:-1] + A[1:]); return r


@nb.njit(cache=True, nogil=True)
def _path(g, K, block):
    """g: glottis (SR). K: (number of blocks + 1, n) reflection coefficients. Two steps per sample."""
    n = K.shape[1]; R = np.zeros(n); L = np.zeros(n); a = np.zeros(n + 1); b = np.zeros(n + 1); y = np.empty(len(g)); lp = 0.
    for i in range(len(g)):
        q = i // block; f = (i % block) / block; o = 0.
        for _ in range(2):
            lp = .62 * R[n - 1] + .38 * lp; a[0] = L[0] * .74 + g[i]; b[n] = lp * -.88
            for j in range(1, n):
                w = (K[q, j] * (1 - f) + K[q + 1, j] * f) * (R[j - 1] + L[j]); a[j] = R[j - 1] - w; b[j] = L[j] + w
            for j in range(n): R[j] = a[j] * .9984; L[j] = b[j + 1] * .9984
            o += R[n - 1]
        y[i] = o * .5
    return y


NOSE = np.maximum(np.where(np.arange(28) / 14 < 1, .4 + 1.6 * np.arange(28) / 14, .5 + 1.5 * (2 - np.arange(28) / 14)), .45); NOSE = np.minimum(NOSE, 1.9)


@nb.njit(cache=True, nogil=True)
def _path_nose(g, D, V, block, bd):
    """Mouth and nose together. D: (blocks + 1, n) diameters, V: (blocks + 1) opening of the soft palate. When the lips close, sound exits through the nose: humming."""
    n = D.shape[1]; nb_ = len(bd); extra = n - nb_ + 1; R = np.zeros(n); L = np.zeros(n); a = np.zeros(n + 1); b = np.zeros(n + 1); bR = np.zeros(nb_); bL = np.zeros(nb_); ba = np.zeros(nb_ + 1); bb = np.zeros(nb_ + 1); y = np.empty(len(g)); lp = 0.; lb = 0.; r = np.zeros(n); br = np.zeros(nb_)
    for j in range(2, nb_): A0 = bd[j - 1] ** 2; A1 = bd[j] ** 2; br[j] = (A0 - A1) / (A0 + A1)
    for i in range(len(g)):
        q = i // block; f = (i % block) / block
        if i % 8 == 0:
            for j in range(1, n): d0 = D[q, j - 1] * (1 - f) + D[q + 1, j - 1] * f; d1 = D[q, j] * (1 - f) + D[q + 1, j] * f; r[j] = (d0 * d0 - d1 * d1) / (d0 * d0 + d1 * d1)
            v = V[q] * (1 - f) + V[q + 1] * f; Aa = (D[q, extra - 1] * (1 - f) + D[q + 1, extra - 1] * f) ** 2; Ab = (D[q, extra] * (1 - f) + D[q + 1, extra] * f) ** 2; Av = v * v; tp = Aa + Ab + Av; rL = (2 * Aa - tp) / tp; rR = (2 * Ab - tp) / tp; rN = (2 * Av - tp) / tp; A1 = bd[1] ** 2; br[1] = (Av - A1) / (Av + A1)
        o = 0.
        for _ in range(2):
            lp = .62 * R[n - 1] + .38 * lp; a[0] = L[0] * .74 + g[i]; b[n] = lp * -.88
            for j in range(1, n): w = r[j] * (R[j - 1] + L[j]); a[j] = R[j - 1] - w; b[j] = L[j] + w
            j = extra; b[j] = rL * R[j - 1] + (1 + rL) * (bL[0] + L[j]); a[j] = rR * L[j] + (1 + rR) * (R[j - 1] + bL[0]); ba[0] = rN * bL[0] + (1 + rN) * (L[j] + R[j - 1])
            lb = .55 * bR[nb_ - 1] + .45 * lb; bb[nb_] = lb * -.86
            for j in range(1, nb_): w = br[j] * (bR[j - 1] + bL[j]); ba[j] = bR[j - 1] - w; bb[j] = bL[j] + w
            for j in range(n): R[j] = a[j] * .9984; L[j] = b[j + 1] * .9984
            for j in range(nb_): bR[j] = ba[j] * .9972; bL[j] = bb[j + 1] * .9972
            o += R[n - 1] * min(1., D[q, n - 1] * 2.) + bR[nb_ - 1]
        y[i] = o * .5
    return y


@nb.njit(cache=True, nogil=True)
def _wire(f, dense, noise_at, seed, tremor):
    """Vocal folds: a new LF pulse each cycle according to tension, small variations in period and amplitude, breath noise."""
    np.random.seed(seed); y = np.empty(len(f)); p = 1.; c = 1.; g = 1.; al = om = e0 = ep = sh = de = te = 0.
    for i in range(len(f)):
        p += f[i] * c / 48000.
        if p >= 1.:
            p -= 1.; c = 1. + tremor * np.random.normal(); g = 1. + 6 * tremor * np.random.normal(); Rd = min(max(3 * (1 - dense[i]), .5), 2.7); Ra = -.01 + .048 * Rd; Rk = .224 + .118 * Rd; Rg = (Rk / 4) * (.5 + 1.2 * Rk) / (.11 * Rd - Ra * (.5 + 1.2 * Rk))
            tp = 1 / (2 * Rg); te = tp + tp * Rk; ep = 1 / Ra; sh = math.exp(-ep * (1 - te)); de = 1 - sh; rh = ((1 / ep) * (sh - 1) + (1 - te) * sh) / de; up = (te - tp) / 2 - rh; om = math.pi / tp; s = math.sin(om * te); al = math.log(-math.pi * s * up / (tp * 2)) / (tp / 2 - te); e0 = -1 / (s * math.exp(al * te))
        v = (-math.exp(-ep * (p - te)) + sh) / de if p > te else e0 * math.exp(al * p) * math.sin(om * p)
        y[i] = v * g + noise_at[i] * (.12 + .30 * max(0., math.sin(2 * math.pi * p))) * (1 - math.sqrt(dense[i])) * 1.6
    return y


def hills(d, n):
    """Formant peaks of the shape, Hz."""
    g = np.zeros(4096); g[0] = 1.; y = _path(g, np.stack([reflection(d)] * 2), 4097); H = np.abs(np.fft.rfft(y, 16384)); f = np.fft.rfftfreq(16384, 1 / SR); i = signal.argrelmax(H)[0]; return f[i[f[i] < 5200]]


def between(n=44, scale_factor=1.):
    S = {}
    for v, h in TARGET.items():
        width = (9e9, None); h = np.array(h) * scale_factor
        for lang in np.linspace(.22, .84, 26):
            for ar in np.linspace(.28, 2.9, 22):
                for du in (.35, .5, .7, .9, 1.2, 1.5, 1.9):
                    t = hills(pipe(lang, ar, du, n), n)
                    if len(t) >= 3: e = ((np.log(t[:3] / h) * [1., 1., .55]) ** 2).sum(); width = min(width, (e, (round(float(lang), 3), round(float(ar), 3), du), tuple(int(q) for q in t[:4])), key=lambda q: q[0])
        S[v] = width[1]; print(n, v, 'target', tuple(int(q) for q in h), 'found', width[2], width[1])
    return S


_cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voice_shapes.json')
def shapes():
    import json
    if not SHAPE: SHAPE.update({tuple([int(k.split()[0]), k.split()[1]]): tuple(v) for k, v in json.load(open(_cache_path, encoding='utf-8')).items()})
    return SHAPE


def song(notes, f0, mouth, duration, seed=0, female=False, tightness=.62, vibrato=.34, breath=1., power=None, extent=None, scroll=9., syllables=(), breaths=(), dark=3400., haze_amt=.0045):
    """Melody from one voice. `notes`: (s, semitone, duration). `mouth`: (s, vowel). `tightness`: 0.4 breathy, 0.8 tense. `syllables`: times where the sounds restart. `breaths`: (s, duration) audible breaths."""
    n = n_(duration); t = np.arange(n) / SR; r = np.random.default_rng(seed); N = extent or (37 if female else 44); s = np.full(n, float(notes[0][1])); vb = np.zeros(n)
    for a, m, d in notes: i, j = n_(max(a - .03, 0)), min(n_(a + d), n); s[i:] = m; u = np.clip((t[i:j] - a - .26) / .5, 0, 1); vb[i:j] = np.maximum(vb[i:j], u * u * (3 - 2 * u) * (d > .55))
    s = signal.sosfilt(signal.butter(2, scroll, fs=SR, output='sos'), s - s[0]) + s[0] - 1.3 * np.exp(-t / .05); vb = lowpass(vb, 4, 1); wobble = lambda hz: (lambda v: v / (v.std() + 1e-9))(lowpass(r.standard_normal(n), hz)); w = 2 * np.pi * np.cumsum(5.25 + .5 * r.random() + .35 * wobble(1.)) / SR
    s = s + vibrato * vb * np.sin(w) * (1 + .25 * wobble(.8)) + .055 * wobble(2.5) + .018 * wobble(14.); f = f0 * 2 ** (s / 12); last = notes[-1][0] + notes[-1][2]; z = np.minimum(t / .085, 1) ** 1.2 * (lambda u: u * u * (3 - 2 * u))(np.clip((last - t) / .38, 0, 1)); g = np.ones(n) if power is None else np.interp(t, *zip(*power))
    dense = np.clip(tightness * (.80 + .20 * g) + .05 * vb * np.sin(w + .6) + .030 * wobble(5.) - .22 * np.exp(-t / .06) - .25 * np.clip(1 - (last - t) / .35, 0, 1), .25, .9)
    for a in syllables: u = t - a; z = z * (1 - .82 * np.exp(-(u / .034) ** 2)); s = s - .5 * np.where(u > 0, np.exp(-np.clip(u, 0, None) / .035), 0)
    f = f0 * 2 ** (s / 12); x = _wire(f, dense, filtered(r.standard_normal(n), 1100., .55, 'band') * 1.3 * breath, seed + 1, haze_amt)
    B = dict(shapes()); B.setdefault((N, 'm'), (.46, .95, .06)); B.setdefault((N, 'n'), (.52, .9, .30)); block = 96; m = n // block + 2; tb = np.arange(m) * block / SR; P = np.array([B[(N, v)] for _, v in mouth]); ta = [a for a, _ in mouth]; pr = np.stack([np.interp(tb, ta, P[:, i]) for i in range(3)], 1); pr = signal.sosfilt(signal.butter(2, 5.5, fs=SR / block, output='sos'), pr - pr[0], axis=0) + pr[0]
    for a in syllables: pr[:, 2] *= 1 - .45 * np.exp(-((tb - a) / .045) ** 2)
    pr[:, 0] += .006 * np.interp(tb, t[::480], wobble(1.5)[::480]); pr[:, 1] *= 1 + .02 * np.interp(tb, t[::480], wobble(2.)[::480]); pr[:, 2] *= 1 + .03 * np.interp(tb, t[::480], wobble(1.2)[::480]); V = signal.sosfilt(signal.butter(2, 6., fs=SR / block, output='sos'), np.interp(tb, ta, [.42 if v in 'mn' else .02 for _, v in mouth]) - .02) + .02; nosed = any(v in 'mn' for _, v in mouth); Dc = np.stack([pipe(a, b, max(c, .05 if nosed else .18), N) for a, b, c in pr])
    if nosed: Dc[:, -3:] = np.maximum(np.minimum(Dc[:, -3:], np.clip(pr[:, 2], .02, 9)[:, None]), .02)
    x = x * z * g ** 1.2 * (1 + .10 * vb * np.sin(w + 1.1)); x = lowpass(x, dark, 1); h = filtered(r.standard_normal(n), 1500., .5, 'band'); hz_ = np.zeros(n)
    for a in syllables: hz_ += .05 * np.exp(-((t - a - .012) / .022) ** 2)
    y = _path_nose(x + h * hz_, Dc, np.clip(V, .02, .5), block, NOSE if not female else NOSE[::1] * .93) if nosed else _path(x + h * hz_, np.stack([reflection(q) for q in Dc]), block); y = highpass(y, 70); y = y / (np.abs(y).max() + 1e-9)
    for a, d_ in breaths: i = n_(a); m = min(n_(d_), n - i); u = np.arange(m) / m; q = r.standard_normal(m); y[i:i + m] += (filtered(q, 1250 + 900 * u, 1.3, 'band') + .5 * filtered(q, 3300 + 500 * u, 1.6, 'band')) * np.sin(np.pi * u ** 1.5) ** 1.3 * .085 * breath
    return y


def cat(duration=.38, f=(300, 340, 520), mouth=((0, 'm'), (.2, 'm'), (.3, 'u'), (.38, 'o')), seed=7, shaky=.75, n=19):
    """Same vocal tract at cat size (n: number of sections). Trembling "mrr?" with closed mouth, "meow" with open mouth: `cat`(.62, (430, 640, 410), ((0,'m'),(.07,'i'),(.22,'a'),(.45,'o'),(.6,'u')), 3, 0.)."""
    m = n_(duration + .1); t = np.arange(m) / SR; r = np.random.default_rng(seed); B = shapes(); f0 = np.interp(t, np.linspace(0, duration, len(f)), f); f0 = (lowpass(f0 - f0[0], 14) + f0[0]) * (1 + .12 * lowpass(r.standard_normal(m), 20)); z = np.minimum(t / .05, 1) * np.clip((duration - t) / .16, 0, 1) ** 1.2
    x = _wire(f0, np.clip(.62 - .25 * np.exp(-t / .05) - .25 * np.clip(1 - (duration - t) / .2, 0, 1), .3, .8), filtered(r.standard_normal(m), 2400., .6, 'band') * 1.6, seed, .007) * z * ((1 - shaky) + shaky * (.5 + .5 * np.cos(2 * np.pi * 27.5 * t)) ** 1.5)
    block = 96; q = m // block + 2; tb = np.arange(q) * block / SR; ta = [a for a, _ in mouth]; P = np.array([(.46, .95, .05) if v == 'm' else B[(44, v)] for _, v in mouth]); pr = np.stack([np.interp(tb, ta, P[:, i]) for i in range(3)], 1); V = np.interp(tb, ta, [.4 if v == 'm' else .03 for _, v in mouth])
    D = np.stack([pipe(a, b, max(c, .05), n) for a, b, c in pr]); D[:, -2:] = np.maximum(np.minimum(D[:, -2:], np.clip(pr[:, 2], .02, 9)[:, None]), .02); k = max(int(28 * n / 44), 8); u = np.arange(k) * 2 / k; y = _path_nose(lowpass(x, 6500, 1), D, V, block, np.clip(np.where(u < 1, .4 + 1.6 * u, .5 + 1.5 * (2 - u)), .45, 1.9)); y = highpass(y, 150); return y / np.abs(y).max()


if __name__ == '__main__':
    import json, time
    t0 = time.time(); S = {}
    for n, o in ((44, 1.), (45, .985), (43, 1.02), (42, 1.045), (37, 1.17), (36, 1.20), (38, 1.14), (39, 1.115)): S.update({f'{n} {k}': v for k, v in between(n, o).items()})
    json.dump(S, open(_cache_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=0); print(f'{time.time() - t0:.0f} s')
