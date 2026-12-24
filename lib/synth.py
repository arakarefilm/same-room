"""Sound engine: every sound is generated from formulas, no samples. 48 kHz, stereo array (n, 2)."""
import math, numpy as np, numba as nb
from scipy import signal

SR = 48000
rng = np.random.default_rng(7)


def n_(sn):
    return int(round(sn * SR))


def note(m):
    """MIDI number or a name like 'La3', 'Do#4' -> Hz."""
    if isinstance(m, str):
        label = m.rstrip('0123456789-'); ok = int(m[len(label):])
        ks = {'Do': 0, 'Re': 2, 'Mi': 4, 'Fa': 5, 'Sol': 7, 'La': 9, 'Si': 11}
        sharp = label.count('#') - label.count('b'); m = 12 * (ok + 1) + ks[label.rstrip('#b')] + sharp
    return 440.0 * 2 ** ((m - 69) / 12)


class Iz:
    """Timeline."""
    def __init__(s, duration):
        s.x = np.zeros((n_(duration), 2), np.float64)

    def add_on(s, y, t=0., k=1., pan=0.):
        y = np.asarray(y, np.float64)
        if y.ndim == 1:
            a = (pan + 1) * math.pi / 4; y = np.stack([y * math.cos(a), y * math.sin(a)], 1) * math.sqrt(2) * .7071
        i = n_(t)
        if i < 0:
            y, i = y[-i:], 0
        m = min(len(y), len(s.x) - i)
        if m > 0:
            s.x[i:i + m] += y[:m] * k
        return s


# --- sources
def sinus(f, duration=None, phase=0.):
    f = np.full(n_(duration), float(f)) if np.isscalar(f) else np.asarray(f, float)
    return np.sin(2 * np.pi * np.cumsum(f) / SR + phase)


def sawtooth(f, duration=None, seed=0):
    """Anti-aliased sawtooth (polyBLEP)."""
    f = np.full(n_(duration), float(f)) if np.isscalar(f) else np.asarray(f, float)
    return _saw(f / SR, np.random.default_rng(seed).random())


@nb.njit(cache=True)
def _saw(d, p):
    y = np.empty(len(d))
    for i in range(len(d)):
        dt = d[i]; p += dt
        if p >= 1:
            p -= 1
        v = 2 * p - 1
        if p < dt:
            t = p / dt; v -= t + t - t * t - 1
        elif p > 1 - dt:
            t = (p - 1) / dt; v -= t * t + t + t + 1
        y[i] = v
    return y


def noise_tex(duration, paint_color='white', seed=0, stereo=False):
    r = np.random.default_rng(seed); n = n_(duration); k = 2 if stereo else 1
    x = r.standard_normal((n, k))
    us = {'white': 0, 'pink': .5, 'brown': 1.}[paint_color]
    if us:
        X = np.fft.rfft(x, axis=0); f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1] if n > 1 else 1
        x = np.fft.irfft(X / (np.maximum(f, 18)[:, None] ** us), n, axis=0); x /= x.std() + 1e-12
    return x if stereo else x[:, 0]


def curve(points, duration, us=1.):
    """Smooth curve between [(t, value)...]."""
    t = np.arange(n_(duration)) / SR; p = np.array(points, float)
    y = np.interp(t, p[:, 0], p[:, 1])
    if us == 's':
        i = np.clip(np.searchsorted(p[:, 0], t, 'right') - 1, 0, len(p) - 2); a, b = p[i], p[i + 1]
        u = np.clip((t - a[:, 0]) / np.maximum(b[:, 0] - a[:, 0], 1e-9), 0, 1); u = u * u * (3 - 2 * u); y = a[:, 1] + (b[:, 1] - a[:, 1]) * u
    return y


def envelope(duration, a=.01, d=.2, s=.7, r=.3):
    n = n_(duration); t = np.arange(n) / SR
    y = np.where(t < a, t / max(a, 1e-6), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-6) * 3))
    k = np.clip((duration - t) / max(r, 1e-6), 0, 1)
    return y * k * k * (3 - 2 * k)


# --- filters
def _sos(x, kind_id, fc, order_n=2):
    return signal.sosfilt(signal.butter(order_n, np.clip(np.asarray(fc, float) / (SR / 2), 1e-5, .999), kind_id, output='sos'), x, axis=0)


lowpass = lambda x, fc, order_n=2: _sos(x, 'low', fc, order_n)
highpass = lambda x, fc, order_n=2: _sos(x, 'high', fc, order_n)
band = lambda x, a, b, order_n=2: _sos(x, 'band', [a, b], order_n)


@nb.njit(cache=True)
def _svf(x, g, k, kind_id):
    y = np.empty(len(x)); a = 0.; b = 0.
    for i in range(len(x)):
        G = g[i]; K = k[i]; a1 = 1 / (1 + G * (G + K)); v3 = x[i] - b
        v1 = a1 * a + G * a1 * v3; v2 = b + G * a1 * a + G * G * a1 * v3
        a = 2 * v1 - a; b = 2 * v2 - b
        y[i] = v2 if kind_id == 0 else (v1 * K if kind_id == 1 else x[i] - K * v1 - v2)
    return y


def filtered(x, fc, q=.8, kind_id='lowpass'):
    """Filter whose cutoff frequency can change over time."""
    if x.ndim == 2:
        return np.stack([filtered(x[:, i], fc, q, kind_id) for i in range(x.shape[1])], 1)
    n = len(x); fc = np.broadcast_to(np.asarray(fc, float), (n,)); q = np.broadcast_to(np.asarray(q, float), (n,))
    return _svf(x.astype(np.float64), np.tan(np.pi * np.clip(fc, 10, SR * .46) / SR), 1 / np.maximum(q, .05), {'lowpass': 0, 'band': 1, 'highpass': 2}[kind_id])


# --- instruments
def chime(freq, vary, decay, duration, phase=0.):
    """Sum of modes: bell, metal, glass, wood."""
    t = np.arange(n_(duration)) / SR; y = np.zeros(len(t)); r = np.random.default_rng(int(sum(map(float, np.atleast_1d(freq)))) % 99991)
    for f, g, d in zip(freq, vary, decay):
        if f < SR * .45:
            y += g * np.exp(-t / d) * np.sin(2 * np.pi * f * t + (r.random() * 6.28 if phase is None else phase))
    return y * np.clip((duration - t) / .06, 0, 1)


def piano(f, duration=4., speed=.6, soft=.6, seed=0):
    """Felt piano: three slightly detuned strings, two-stage decay, hammer sound."""
    n = n_(duration); t = np.arange(n) / SR; r = np.random.default_rng(seed + int(f * 10)); B = 1.1e-4 * (f / 130) ** 1.3
    y = np.zeros((n, 2)); tally = int(min(34, SR * .42 / f))
    for strand, c in enumerate((-1, 0, 1)):
        ft = f * 2 ** (c * (.55 + .4 * r.random()) / 1200)
        for k in range(1, tally + 1):
            fk = k * ft * math.sqrt(1 + B * k * k)
            if fk > SR * .43:
                break
            g = abs(math.sin(math.pi * k * .121)) / k ** (1.05 + .75 * soft) * math.exp(-k * f / (2300 + 5200 * speed) * (1 + soft))
            d1 = 5.2 / (1 + .0042 * fk) * (110 / f) ** .22; d2 = d1 * 3.4
            p = r.random() * 6.28; e = .78 * np.exp(-t / max(d1 * .42, .02)) + .22 * np.exp(-t / max(d2 * .5, .03))
            s = g * e * np.sin(2 * np.pi * fk * t + p); pan = .5 + .16 * c + .1 * math.sin(k * 1.7)
            y[:, 0] += s * (1 - pan); y[:, 1] += s * pan
    pull = band(r.standard_normal(min(n, n_(.09))), 90, 700 + 1500 * speed) * np.exp(-np.arange(min(n, n_(.09))) / SR / .012) * .16
    y[:len(pull)] += pull[:, None]
    y *= np.minimum(t / .0035, 1)[:, None] * np.clip((duration - t) / .25, 0, 1)[:, None]
    return y / (np.abs(y).max() + 1e-9) * (.25 + .75 * speed)


@nb.njit(cache=True)
def _wire(x, N, frac, damp, fb):
    L = N + 2; buf = np.zeros(L); y = np.empty(len(x)); w = 0; lp = 0.; ap = 0.; pr = 0.
    for i in range(len(x)):
        v = buf[(w - N) % L]; lp = (1 - damp) * v + damp * lp; a = frac * (lp - ap) + pr; pr = lp; ap = a
        buf[w % L] = x[i] + a * fb; y[i] = buf[w % L]; w += 1
    return y


def strand(f, duration=3., glossy=.5, decay=.996, seed=0):
    """Plucked string (Karplus-Strong)."""
    r = np.random.default_rng(seed + int(f)); P = SR / f - .5 - .5 * (1 - glossy); N = int(P); d = P - N
    x = np.zeros(n_(duration)); m = min(N, len(x)); x[:m] = lowpass(r.uniform(-1, 1, m), 1500 + 9000 * glossy)
    y = _wire(x, N, (1 - d) / (1 + d), .5 * (1 - glossy), decay); y -= y.mean()
    return y / (np.abs(y).max() + 1e-9) * np.clip((duration - np.arange(len(y)) / SR) / .1, 0, 1)


@nb.njit(cache=True)
def _spring(n, f, speed, pressure, damp, g):
    """Bowed string waveguide: the friction curve catches the string and releases it."""
    M = 8192; a = np.zeros(M); b = np.zeros(M); y = np.empty(n); l1 = 0.; w = 0; beta = .127
    for i in range(n):
        T = SR / f[i] - 1.2; Tb = T * beta; Tn = T - Tb
        i0 = int(Tn); fr = Tn - i0; vn = a[(w - i0) % M] * (1 - fr) + a[(w - i0 - 1) % M] * fr
        j0 = int(Tb); fj = Tb - j0; vb = b[(w - j0) % M] * (1 - fj) + b[(w - j0 - 1) % M] * fj
        l1 = (1 - damp) * vb + damp * l1; rb = -g * l1; rn = -vn
        dv = speed[i] - (rb + rn); s = abs(dv * (5. - 4. * pressure[i])) + .75; fr2 = s ** -4
        if fr2 > 1:
            fr2 = 1.
        vv = dv * fr2; a[w % M] = rb + vv; b[w % M] = rn + vv; y[i] = b[w % M]; w += 1
    return y


def spread(f, duration=4., speed=.16, pressure=.62, shaky=.004, a=.35, r=.5, seed=0, body=True):
    """Bowed instrument. f can be a number or an array."""
    n = n_(duration); t = np.arange(n) / SR; rr = np.random.default_rng(seed); f = np.broadcast_to(np.asarray(f, float), (n,))
    v = np.clip(t / .8, 0, 1); f = f * (1 + shaky * v * np.sin(2 * np.pi * (5.1 + .5 * rr.random()) * t + rr.random() * 6))
    z = np.minimum(t / a, 1) * np.clip((duration - t) / r, 0, 1); h = speed * z * (1 + .05 * lowpass(rr.standard_normal(n), 9) * 20 * .2)
    y = _spring(n, f, h, np.full(n, pressure), .28, .985); y = highpass(y, 60)
    if body:
        y = y * .55 + sum(k * band(y, c * .93, c * 1.07) for c, k in ((280, .9), (460, .8), (700, .5), (1150, .4), (2500, .35)))
        y = lowpass(y, 5200)
    return y / (np.abs(y).max() + 1e-9) * z ** .3


def choir(f, duration=6., vowel='a', voices_n=10, a=1.2, r=1.6, seed=0):
    """Voice-like ensemble: vibrating source + vowel formant filters."""
    fr = {'a': ((730, 1), (1090, .55), (2440, .16), (3300, .07)), 'o': ((450, 1), (800, .5), (2600, .07), (3200, .04)), 'u': ((320, 1), (700, .25), (2400, .03), (3200, .02))}[vowel]
    n = n_(duration); t = np.arange(n) / SR; y = np.zeros((n, 2)); rr = np.random.default_rng(seed + int(f))
    for i in range(voices_n):
        shift = 2 ** ((rr.normal(0, 7) + 9 * np.sin(2 * np.pi * rr.uniform(4.6, 5.9) * t + rr.random() * 6) * np.clip(t / 1.5, 0, 1) + 5 * lowpass(rr.standard_normal(n), 2) * 90) / 1200)
        k = lowpass(sawtooth(f * shift, seed=i + seed), 2600, 1) + .012 * rr.standard_normal(n)
        s = sum(g * filtered(k, fc * rr.uniform(.95, 1.05), 9, 'band') for fc, g in fr); p = rr.random()
        y[:, 0] += s * math.sqrt(1 - p); y[:, 1] += s * math.sqrt(p)
    z = np.minimum(t / a, 1) ** 1.5 * np.clip((duration - t) / r, 0, 1) ** 1.5
    return y / (np.abs(y).max() + 1e-9) * z[:, None]


def layer_tone(freqs, duration, cutoff=900, a=2., r=2.5, synth=5, spread_n=9, seed=0):
    """Wide, slow sawtooth layer (synth pad). `cutoff` is a number or a curve."""
    n = n_(duration); t = np.arange(n) / SR; y = np.zeros((n, 2)); rr = np.random.default_rng(seed)
    for f in np.atleast_1d(freqs):
        for i in range(synth):
            c = (i - (synth - 1) / 2) / max(synth - 1, 1) * 2; s = sawtooth(np.full(n, f * 2 ** (c * spread_n / 1200)) * (1 + .0006 * np.sin(2 * np.pi * rr.uniform(.05, .3) * t + rr.random() * 6)), seed=int(rr.integers(1e6)))
            p = .5 + .45 * c; y[:, 0] += s * math.sqrt(1 - p); y[:, 1] += s * math.sqrt(p)
    y = filtered(filtered(y, cutoff, .7), cutoff, .6); z = np.minimum(t / a, 1) ** 1.6 * np.clip((duration - t) / r, 0, 1) ** 1.6
    return y / (np.abs(y).max() + 1e-9) * z[:, None]


def thud(duration=2.5, f0=110, f1=34, fall_time=.06, strike=.5, decay=.7, seed=0):
    """Deep hit."""
    t = np.arange(n_(duration)) / SR; y = sinus(f1 + (f0 - f1) * np.exp(-t / fall_time)) * np.exp(-t / decay)
    y += strike * band(np.random.default_rng(seed).standard_normal(len(t)), 60, 900) * np.exp(-t / .03)
    return np.tanh(y * 1.6) * np.minimum(t / .002, 1) * np.clip((duration - t) / .1, 0, 1)


# --- space
def echo(x, duration=3., glossy=.5, on=.018, first=.25, seed=3, room=1.):
    """Synthetic hall: convolution with a noise impulse split into bands that decay at different rates."""
    n = n_(duration * 1.35); t = np.arange(n) / SR; r = np.random.default_rng(seed); h = np.zeros((n, 2))
    for lo, hi, k in ((30, 160, 1.15), (160, 500, 1.1), (500, 1500, 1.), (1500, 4500, .45 + .5 * glossy), (4500, 14000, .15 + .45 * glossy)):
        g = _sos(r.standard_normal((n, 2)), 'band', [lo, hi], 2); h += g * np.exp(-6.9 * t / (duration * k))[:, None] * (1 if hi < 4000 else .35 + .5 * glossy)
    h *= (1 - np.exp(-t / (.012 * room)))[:, None]
    for _ in range(14):
        i = n_(r.uniform(.004, .075) * room); h[i, r.integers(2)] += first * r.choice([-1, 1]) * 9 * math.exp(-i / SR / .05)
    h /= np.sqrt((h ** 2).sum(0).mean()); h = np.concatenate([np.zeros((n_(on), 2)), h])
    x = x if x.ndim == 2 else np.stack([x, x], 1)
    return np.stack([signal.fftconvolve(x[:, i], h[:, i]) for i in range(2)], 1)


def extend(x, wet):
    """Brings the dry signal to the wet length."""
    return np.concatenate([x, np.zeros((len(wet) - len(x), 2))]) if len(wet) > len(x) else x


# --- mastering
def height_at(x):
    """BS.1770 integrated loudness (LUFS, 48 kHz)."""
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    y = signal.lfilter([1., -2., 1.], [1, -1.99004745483398, .99007225036621], y, axis=0)
    b, a = n_(.4), n_(.1); c = np.cumsum(np.concatenate([np.zeros((1, 2)), y ** 2]), 0); i = np.arange(0, len(x) - b, a)
    z = ((c[i + b] - c[i]) / b).sum(1); L_ = -.691 + 10 * np.log10(z + 1e-15); z1 = z[L_ > -70]
    if not len(z1):
        return -99.
    g = -.691 + 10 * np.log10(z1.mean()) - 10; z2 = z[(L_ > -70) & (L_ > g)]
    return float(-.691 + 10 * np.log10(z2.mean()))


@nb.njit(cache=True)
def _limit(peak, ceiling, forward, release):
    n = len(peak); g = np.ones(n); k = 1.
    for i in range(n):
        m = 0.
        for j in range(i, min(n, i + forward), 8):
            if peak[j] > m:
                m = peak[j]
        h = ceiling / m if m > ceiling else 1.
        k = h if h < k else k + (h - k) * release
        g[i] = k
    return g


def finish(x, target=-15., ceiling=-1.2):
    """Loudness adjustment and peak limiting."""
    x = highpass(x, 22); x = x * 10 ** ((target - height_at(x)) / 20)
    for _ in range(2):
        t = np.abs(x).max(1); t = np.maximum.reduceat(t, np.arange(0, len(t), 8)).repeat(8)[:len(x)]
        g = _limit(t, 10 ** (ceiling / 20), 240, 1 / (SR * .09)); g = signal.fftconvolve(g, np.hanning(97) / np.hanning(97).sum(), 'same'); x = x * np.minimum(g, 1)[:, None]
        x = x * 10 ** (min(target - height_at(x), 3) / 20)
    return np.clip(x, -10 ** (ceiling / 20), 10 ** (ceiling / 20))


def save_to(pathway, x):
    import soundfile as sf
    sf.write(pathway, x.astype(np.float32), SR, subtype='PCM_24')
    print(f'{pathway}: {len(x) / SR:.1f} sn, {height_at(x):.1f} LUFS, peak {20 * math.log10(np.abs(x).max() + 1e-9):.1f} dB')
