"""The piano of SAME ROOM: no samples, only physics.

A felt-headed hammer strikes the string (force rises with a power of the compression; Chaigne and Askenfelt 1994). The two or three
strings of a note are coupled at the bridge: first they decay fast together, then they drift apart and linger (Weinreich 1977).
The bridge drives the soundboard with its hundreds of modes; the key hitting the key bed is heard through the same board.
String stiffness curve: Rigaud, David and Daudet 2013.
"""
import math
import numpy as np, numba as nb
from scipy import signal
SR, FS = 48000, 192000
_lerp_log = lambda m, a: float(np.exp(np.interp(m, (21, 36, 60, 84, 108), np.log(a))))


def measure(m):
    """String and hammer dimensions per key (share per single string)."""
    f = 440 * 2 ** ((m - 69) / 12); L = _lerp_log(m, (1.32, 1.12, .62, .17, .055)); T = _lerp_log(m, (820, 760, 690, 700, 720)); Ms = T / (4 * L * f * f)
    B = math.exp(-.0847 * m - 5.82) + math.exp(.0926 * m - 13.64)
    return dict(f=f, L=L, T=T, Ms=Ms, B=B, MH=_lerp_log(m, (6.2e-3, 4.9e-3, 2.97e-3, 2.4e-3, 2.0e-3)), K=_lerp_log(m, (1.6e8, 4e8, 4.5e9, 1.2e11, 2e12)), p=float(np.interp(m, (21, 36, 60, 96), (2.2, 2.3, 2.5, 3.))), al=float(np.interp(m, (21, 60, 84, 108), (.125, .12, .085, .06))), strand=1 if m < 30 else 2 if m < 42 else 3)


@nb.njit(cache=True)
def _strike(w, s, phi, mn, MH, K, p, v, N):
    """Contact of hammer and string: force over time."""
    M = len(w); q = np.zeros(M); d = np.zeros(M); dt = 1. / 192000; x = 0.; F = np.zeros(N); last = 0; aged = 0.
    for i in range(N):
        y = 0.
        for k in range(M): y += phi[k] * q[k]
        e = x - y; f = K * e ** p if e > 0. else 0.
        if f > 0. and e < aged: f *= .72                      # felt is softer on the way back (delayed return)
        aged = e; F[i] = f
        for k in range(M): d[k] += dt * (phi[k] * f / mn - w[k] * w[k] * q[k] - 2 * s[k] * d[k]); q[k] += dt * d[k]
        v -= dt * f / MH; x += dt * v
        if f > 0.: last = i
        elif i - last > 700 and v < 0.: break
    return F[:last + 2]


@nb.njit(cache=True)
def _wire(n, w, g, c, lam, release, sd):
    """Bridge force: each partial is the sum of a few decaying waves."""
    y = np.zeros(n)
    for k in range(len(w)):
        for j in range(c.shape[1]):
            a = abs(c[k, j]) * abs(g[k])
            if a < 1e-9: continue
            wt = (w[k] + lam[k, j].imag) / 48000; mu = math.exp(lam[k, j].real / 48000); md = mu * math.exp(-sd[k] / 48000); ph = math.atan2(c[k, j].imag, c[k, j].real)
            if g[k] < 0: ph += math.pi
            cr = math.cos(wt); ci = math.sin(wt); x = math.cos(ph) * a; z = math.sin(ph) * a
            for i in range(n):
                y[i] += z; m = mu if i < release else md; q = (x * cr - z * ci) * m; z = (x * ci + z * cr) * m; x = q
                if i & 1023 == 0 and x * x + z * z < 1e-16: break
    return y


@nb.njit(cache=True)
def _mode(n, w, s, a, ph):
    y = np.zeros(n)
    for k in range(len(w)):
        cr = math.cos(w[k]); ci = math.sin(w[k]); m = math.exp(-s[k]); x = math.cos(ph[k]) * a[k]; z = math.sin(ph[k]) * a[k]
        for i in range(n):
            y[i] += z; q = (x * cr - z * ci) * m; z = (x * ci + z * cr) * m; x = q
            if i & 255 == 0 and x * x + z * z < 1e-14: break
    return y


class Soundboard:
    """Soundboard: fixed modes, each key drives it from a different point of the bridge. Left and right microphones hear the modes with different weights."""
    def __init__(s, seed=1911, upper=9000.):
        q = np.random.default_rng(seed); f = [58.]; 
        while f[-1] < upper: f.append(f[-1] + q.exponential(1.) * (17. if f[-1] < 1200 else 14.) * .75 + 3.)
        s.f = np.array(f); M = len(f); s.eta = np.interp(np.log(s.f), np.log([60, 200, 1000, 3000, 9000]), [.030, .024, .021, .028, .040]) * q.uniform(.6, 1.5, M); s.kx, s.fx = q.uniform(.4, 1., M) * np.sqrt(s.f / 60.), q.uniform(0, 6.283, M)
        o = q.standard_normal(M); pink_noise = np.interp(np.log(s.f), np.log([60, 250, 1500]), [.96, .72, .25]); a, b = q.standard_normal(M), q.standard_normal(M); s.left, s.right = o * np.sqrt(pink_noise) + a * np.sqrt(1 - pink_noise), o * np.sqrt(pink_noise) + b * np.sqrt(1 - pink_noise)
        s.envelope = 1 / np.sqrt(1 + (82. / s.f) ** 4) / np.sqrt(1 + (s.f / 3300.) ** 2.); s.ph = q.uniform(-.35, .35, M); s.memo, s.flat = {}, {}

    def ir(s, m):
        """The key's own response: (n, 2)."""
        m = int(round(m))
        if m not in s.memo:
            x = (m - 21) / 87.; g = np.cos(s.kx * x * 2.6 + s.fx) * s.envelope * np.sqrt(s.f / 400.) ** .35; n = int(.75 * SR); w = 2 * np.pi * s.f / SR; sg = np.pi * s.f * s.eta / SR; pan = (x - .45) * .55
            y = np.stack([_mode(n, w, sg, g * s.left * (1 - pan), s.ph), _mode(n, w, sg, g * s.right * (1 + pan), s.ph)], 1); s.memo[m] = y / np.sqrt((y ** 2).sum() / 2)
        return s.memo[m]

    def fix_up(s, m, f):
        """Because modes are sparse, a single partial can be too bright or vanish; reduces the deviation from a smooth envelope by sixty percent."""
        m = int(round(m))
        if m not in s.flat:
            H = np.abs(np.fft.rfft(s.ir(m), 1 << 17, axis=0)); H = 20 * np.log10(np.sqrt((H ** 2).mean(1)) + 1e-9); lf = np.linspace(np.log2(30), np.log2(16000), 900); h = np.interp(2 ** lf, np.fft.rfftfreq(1 << 17, 1 / SR), H); a = 60; v = np.pad(h, a, 'edge'); k = np.hanning(2 * a + 1); s.flat[m] = lf, h, np.convolve(v, k / k.sum(), 'valid')
        lf, h, z = s.flat[m]; x = np.log2(f); return 10 ** (np.clip((np.interp(x, lf, z) - np.interp(x, lf, h)) * .72, -13, 13) / 20)


SOUNDBOARD = Soundboard(); TUNING = np.random.default_rng(1974).normal(0, 1.7, 128)


def bridged(m, duration, speed, soft, release=None):
    """Force a note exerts on the bridge (single channel)."""
    k = int(round(m)); m = m + TUNING[k] / 100; o = measure(m); q = np.random.default_rng(9000 + k); f0, B = o['f'], o['B']; M = int(min(90, 15500 / f0)); h = np.arange(1, M + 1); f = h * f0 * np.sqrt(1 + B * h * h); u = f < 15000; h, f = h[u], f[u]; M = len(h)
    w = 2 * np.pi * f; al = o['al'] * q.uniform(.96, 1.04); phi = np.sin(h * np.pi * al); phi = np.where(np.abs(phi) < .07, .07 * np.where(phi < 0, -1, 1), phi)       # the felt has width: the node is not fully suppressed
    inner = .32 * (f0 / 262) ** .22 + 5.6e-4 * f + 7.0e-8 * f * f; v = .60 + 3.0 * speed ** 1.25; K = o['K'] * 10 ** (-.95 * (soft - .62)) * np.exp(q.normal(0, .34)) * float(np.interp(m, (44, 62, 72, 90), (1., .42, .36, .55)))
    F = _strike(w, inner, phi, o['Ms'] / 2, o['MH'], K, o['p'], v, 4000); F = signal.resample_poly(np.r_[np.zeros(16), F, np.zeros(64)], 1, 4)
    g = o['T'] * h * np.pi / o['L'] * np.where(h % 2, 1., -1.) * phi / (o['Ms'] / 2 * w) * np.exp(-((f / 9500) ** 2)) * SOUNDBOARD.fix_up(m, f); N = o['strand']
    zeta = .42 * (f0 / 262) ** .62 * (1 + f / 760) ** .92 * np.exp(np.clip(q.normal(0, .26, M), -.4, .55)) / N; ksi = zeta * q.uniform(-.5, .5, M); det = np.array({1: [0.], 2: [-.62, .70], 3: [-.95, .12, .82]}[N]) * q.uniform(.6, 1.35, N); C, Lm = np.zeros((M, N + 2), complex), np.zeros((M, N + 2), complex)
    strike = q.uniform(.86, 1.12, N)                                            # the hammer does not hit the three strings equally
    for i in range(M):
        A = np.diag(1j * w[i] * det * 5.7779e-4 - inner[i]) - (zeta[i] + 1j * ksi[i]) * np.ones((N, N)); la, V = np.linalg.eig(A); c = np.linalg.solve(V, strike.astype(complex)); C[i, :N] = c * V.sum(0) / N; Lm[i, :N] = la
    for e in (0, 1): C[:, N + e] = .11 * np.exp(1j * q.uniform(0, 6.283, M)) * q.uniform(.3, 1.6, M); Lm[:, N + e] = -inner * q.uniform(.6, 1.1, M) + 1j * q.normal(0, 2.3, M)      # horizontal motion: weak but lasts longest, slowly beating against each other
    n = int(duration * SR); sd = np.interp(m, (28, 48, 72, 90), (5., 9., 16., 24.)) * (.6 + (f / 700) ** .5); y = _wire(n, w, g, C, Lm, n if release is None else int(release * SR), sd)
    return signal.fftconvolve(y, F)[:n], len(F) / SR


def note_(f, duration=4., speed=.6, soft=.6, seed=0, release=None, fullness=1.):
    """One note, two channels: string + key hitting the bed, both through the soundboard. `release`: time the damper lands on the string (s)."""
    m = 69 + 12 * math.log2(f / 440); q = np.random.default_rng(seed * 131 + int(m * 10)); y, tc = bridged(m, duration, speed, soft, release); n = len(y); ir = SOUNDBOARD.ir(m); y = y / (np.abs(y).max() + 1e-12)
    # keybed and action: short broadband impulse; also wakes the low modes of the soundboard
    j = int(.09 * SR); u = np.arange(j) / SR; b = q.standard_normal(j); vr = signal.sosfilt(signal.butter(2, [55, 1500], 'band', fs=SR, output='sos'), b) * np.exp(-u / q.uniform(.0030, .0075)) * 1.5 + signal.sosfilt(signal.butter(2, [1400, 5200], 'band', fs=SR, output='sos'), b[::-1]) * np.exp(-u / .0022) * .5
    vr *= 1 - np.exp(-u / q.uniform(.0006, .0022)); d = np.zeros(n); a = int(q.uniform(.001, .006) * SR); e = min(j, n - a); d[a:a + e] += vr[:e] * (.030 + .055 * speed) * fullness
    for fr, gn, ta in ((92, .9, .030), (143, .8, .026), (227, .6, .020), (388, .45, .013), (705, .30, .008), (1240, .16, .005)):      # wood of the key and case
        fr *= 1 + .06 * q.standard_normal(); L = min(n - a, int(ta * 9 * SR)); d[a:a + L] += np.sin(2 * np.pi * fr * np.arange(L) / SR) * np.exp(-np.arange(L) / SR / ta) * gn * (.015 + .022 * speed) * q.uniform(.35, 1.7) * fullness
    if release is not None and release < duration - .1:                               # damper felt touches the string
        a = int(release * SR); L = min(n - a, int(.16 * SR)); u = np.arange(L) / SR; d[a:a + L] += signal.sosfilt(signal.butter(2, [90, 800], 'band', fs=SR, output='sos'), q.standard_normal(L)) * np.exp(-u / .030) * (1 - np.exp(-u / .008)) * .012 * fullness
    ev = lambda v: np.stack([signal.fftconvolve(v, ir[:, i])[:n] for i in (0, 1)], 1); p = lambda v: v / (np.abs(v[:int(.6 * SR)]).max() + 1e-12); s = np.clip((duration - np.arange(n) / SR) / .25, 0, 1)
    strike = ev(d); strike += np.stack([d, d], 1) * np.abs(strike).max() / (np.abs(d).max() + 1e-12) * .12                    # ratio of strike to body depends on the key and velocity
    x = p(ev(y)) + p(strike) * float(np.interp(m, (30, 58, 80), (.17, .25, .37))) * (.75 + .6 * speed) * q.uniform(.65, 1.45); return x * s[:, None] * (.25 + .75 * speed)


_damper_sine = None
def pedal_echo(x, level_amt=.25, seed=22):
    """With the pedal down all other strings wake faintly: a long, pale halo from the first partials of 88 strings."""
    global _damper_sine
    if _damper_sine is None:
        q = np.random.default_rng(seed); m = np.arange(28, 100); f = np.concatenate([(440 * 2 ** ((m - 69 + TUNING[m] / 100) / 12)) * k * np.sqrt(1 + 3e-4 * k * k) for k in (1, 2, 3, 4)]) * 2 ** (q.normal(0, 2.2, 4 * len(m)) / 1200); f = f[f < 5000]; n = int(5.5 * SR); a = (f / 250) ** -.04 * q.uniform(.4, 1.4, len(f)); s = (.75 + f / 1300) / SR
        _damper_sine = np.stack([_mode(n, 2 * np.pi * f / SR, s, a * q.uniform(.4, 1.2, len(f)), q.uniform(0, 6.283, len(f))) for _ in (0, 1)], 1); _damper_sine /= np.sqrt((_damper_sine ** 2).sum(0))
    v = np.stack([signal.fftconvolve(x[:, i], _damper_sine[:, i])[:len(x)] for i in (0, 1)], 1); g = lambda z: np.sqrt((z ** 2).mean()) + 1e-12
    return x + v * (level_amt * g(x) / g(v))


def microphone(x, seed=5, tape=1.):
    """Close pair of microphones, small room (early reflections and a half-second tail), then a light trace of tape."""
    q = np.random.default_rng(seed); n = int(.55 * SR); ir = np.zeros((n, 2)); ir[0] = 1.
    for ms, g in ((3.1, .30), (5.4, .24), (7.9, -.19), (11.2, .17), (14.6, -.13), (19.3, .12), (24.8, .09), (31.7, -.08)):
        for c in (0, 1): ir[int(ms * (1 + .07 * q.standard_normal()) * SR / 1000), c] += g * q.uniform(.6, 1.25)
    t = np.arange(n) / SR; k = q.standard_normal((n, 2)) * np.exp(-t / .085)[:, None] * (t > .008)[:, None] * .016; k = signal.sosfilt(signal.butter(1, [160, 5200], 'band', fs=SR, output='sos'), k, axis=0); ir += k
    y = np.stack([signal.fftconvolve(x[:, i], ir[:, i])[:len(x)] for i in (0, 1)], 1)
    if tape > 0:
        T = len(y) / SR; tt = np.arange(int(T * 100) + 2) / 100.; yv = lambda hz, s: (lambda v: v / v.std())(signal.sosfiltfilt(signal.butter(2, hz, fs=100., output='sos'), np.random.default_rng(s).standard_normal(len(tt) + 200))[:len(tt)])
        oy = (yv(.45, 31) * .00060 + yv(5.5, 32) * .00010) * tape; shift = np.interp(np.arange(len(y)) / SR, tt, np.cumsum(oy - oy.mean()) / 100.); z = np.clip(np.arange(len(y)) / SR - shift, 0, T - 1 / SR); y = np.stack([_read(y[:, i], z * SR) for i in (0, 1)], 1)
        p = np.abs(y).max() + 1e-12; y = np.tanh(y / p * .85) * p / .85; h = signal.sosfilt(signal.butter(1, [500, 9000], 'band', fs=SR, output='sos'), np.random.default_rng(33).standard_normal(y.shape), axis=0); y = signal.sosfilt(signal.butter(1, 9500, fs=SR, output='sos'), y, axis=0) + h * p * 2.0e-3 * tape      # barely perceptible tape hiss
    return signal.sosfilt(signal.butter(2, 38, 'high', fs=SR, output='sos'), y, axis=0)


@nb.njit(cache=True)
def _read(x, z):
    """Cubic interpolated read."""
    n = len(x); y = np.empty(len(z))
    for i in range(len(z)):
        j = int(z[i]); u = z[i] - j; a = x[max(j - 1, 0)]; b = x[j]; c = x[min(j + 1, n - 1)]; d = x[min(j + 2, n - 1)]; y[i] = b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    return y


def pedal(q, lift):
    """Pedal: going down the felts leave the strings (a low breath, a slight creak), coming up they touch again."""
    n = int(.42 * SR); u = np.arange(n) / SR; b = q.standard_normal(n); a, c = (150, 1100) if lift else (55, 420)
    y = signal.sosfilt(signal.butter(2, [a, c], 'band', fs=SR, output='sos'), b) * np.sin(np.pi * np.clip(u / (.24 if lift else .36), 0, 1)) ** 2 * (.6 if lift else 1.)
    f = 610 * (1 + .10 * np.sin(2 * np.pi * 7 * u) + .25 * u); y += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-((u - .15) / .035) ** 2) * .05 * q.uniform(0, 1); return y
