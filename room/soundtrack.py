"""The sound of SAME ROOM. It does to the ear what is done to the eye: nothing changes suddenly.
A piano plays a lullaby. As the room changes, the third of the lullaby slowly drops a semitone over ninety seconds (major to minor; halfway is the sound of the makam) and the melody forgets its notes.
The clock turns from wood to small metal, the bird to a cricket, the sea to wind. At the end the mother's own voice hums the same lullaby, cut off when the lamp goes out.

    `python soundtrack.py [--out file_path.wav]`
"""
import math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.join(D, '..', 'lib')]
import numpy as np
from synth import *
import voice, piano as P, timeline, captions

S = timeline.DURATION; CUTS, S0, S1 = timeline.FIRST_CUT, *timeline.QUIET; K = lambda t: float(np.clip((t - 4) / 86, 0, 1)); yk = lambda a, b, k: a * (1 - k) + b * k; nn = lambda a: note(a.replace('Sib', 'La#').replace('Lab', 'Sol#').replace('Reb', 'Do#').replace('Mib', 'Re#')); R = np.random.default_rng


# ---------------------------------------------------------------- sounds of the room
_tally = [0]
def tick(k, suffix_tag, power=1.):
    """Clock tick: the wheel locks, drops, pushes; three small hits in fifteen milliseconds. k=0 large wooden case, k=1 small metal case. No two are alike, none rings."""
    _tally[0] += 1; q = R(5000 + _tally[0]); n = n_(.15); u = np.arange(n) / SR; y = np.zeros(n); thin_mix = .89 if suffix_tag else 1.
    A = ((188, .55, .026), (322, .75, .019), (566, .55, .012), (930, .40, .007), (1540, .26, .004)); M = ((520, .40, .011), (1130, .55, .008), (1960, .45, .006), (3050, .30, .004), (4700, .14, .0025))
    for a, g in ((0., .40), (.0056, 1.), (.0137, .34)):
        i = n_(a * q.uniform(.85, 1.15)) if a else 0; m = n - i; w = u[:m]; c = band(q.standard_normal(m) * np.exp(-w / yk(.0009, .0006, k)), yk(420, 1300, k), yk(3000, 6200, k)) * yk(1.1, .9, k)
        for (f0, g0, s0), (f1, g1, s1) in zip(A, M): c = c + yk(g0, g1, k) * q.uniform(.75, 1.25) * np.sin(2 * np.pi * yk(f0, f1, k) * thin_mix * q.uniform(.985, 1.015) * w) * np.exp(-w / yk(s0, s1, k)) * .62
        y[i:] += c * g * q.uniform(.8, 1.15)
    return y * np.clip((.15 - u) / .03, 0, 1) * power


def bird(f0, seed):
    q = R(seed); y = np.zeros(n_(1.3)); t = 0.
    for _ in range(q.integers(2, 6)):
        d = q.uniform(.06, .16); m = n_(d); u = np.linspace(0, 1, m); f = f0 * (1 + q.uniform(-.12, .2) + q.uniform(-.22, .3) * u + .05 * np.sin(u * q.uniform(8, 40))); i = n_(t)
        if i + m < len(y): y[i:i + m] += sinus(f) * np.sin(np.pi * u) ** 1.4 * q.uniform(.4, 1)
        t += d + q.uniform(.02, .1)
    return y


def cricket(duration, seed):
    t = np.arange(n_(duration)) / SR; q = R(seed); y = 0
    for i in range(4): f = q.uniform(4100, 4900); hz = q.uniform(1.4, 2.1); g = np.clip(np.sin(2 * np.pi * hz * t + q.random() * 6) * 3 - 1, 0, 1); y = y + np.sin(2 * np.pi * f * t) * g * (.5 + .5 * np.sin(2 * np.pi * q.uniform(26, 34) * t)) ** 2 * q.uniform(.4, 1)
    return y


def purr(duration, seed, start=0.):
    """Sleeping cat: a throat vibrating around 25 Hz; thin on the inhale, thick on the exhale."""
    q = R(seed); n = n_(duration); t = np.arange(n) / SR; y_ = (t + start + .9) / 1.8; al = y_ % 2 < 1; breathing = np.sin(np.pi * np.clip((y_ % 1.0) / .95, 0, 1)) ** .7 * np.where(al, 1., .72); ph = 2 * np.pi * np.cumsum(np.where(al, 23.5, 26.) + lowpass(q.standard_normal(n), 4) * 14) / SR; y = 0
    for k in range(2, 17): fk = k * 25.; y = y + np.cos(k * ph + (q.random() - .5) * 1.1) * (np.exp(-((fk - 105) / 55) ** 2) + .7 * np.exp(-((fk - 235) / 90) ** 2) + .12)
    pul = (.5 + .5 * np.cos(ph - .5)) ** 2.4; y = y * .2 * (.35 + .65 * pul) + lowpass(band(q.standard_normal(n), 130, 700), 800) * (.12 + pul) * 1.5; return y * breathing * np.clip(t / .15, 0, 1) * np.clip((duration - t) / .2, 0, 1)


def pencil(v, seed):
    """Handwriting on paper: eight or nine soft strokes of the hand per second. It does not follow letter by letter, that would crackle; it follows the overall flow of the speed and the gaps between words."""
    q = R(seed); m = n_((len(v) - 1) / 400 + .10); h = np.interp(np.arange(m) / SR * 400, np.arange(len(v)), v, right=0.); h = np.clip(lowpass(h, 5.5, 2), 0, None); h /= h.max() + 1e-9; t = np.arange(m) / SR
    el = np.abs(np.sin(np.pi * np.cumsum(7.6 + 3.4 * np.clip(lowpass(q.standard_normal(m), 3.5) * 60, -1, 1)) / SR)) ** .8; e = h ** .8 * (.42 + .58 * el) * np.clip(1 + .5 * lowpass(q.standard_normal(m), 3.) * 60, .35, 1.5); fc = 1250 + 1500 * el * h; g = q.standard_normal(m)
    y = (filtered(g, fc, .8, 'band') + .25 * filtered(g, 420., 1.2, 'band')) * e; return lowpass(lowpass(y, 3600, 1), 5200, 1) * np.clip(t / .03, 0, 1)


def line(seed):
    """A circle in a single stroke of red pencil."""
    q = R(seed); m = n_(.27 * q.uniform(.8, 1.25)); u = np.arange(m) / m; e = np.sin(np.pi * np.clip(u / .96, 0, 1)) ** .6 * (.72 + .28 * np.abs(np.cos(u * 6.6 + seed))); g = q.standard_normal(m); y = (filtered(g, 900 + 1900 * e, .85, 'band') + .5 * filtered(g, 300., 1.4, 'band')) * e; return lowpass(y, 4600, 1)


# ---------------------------------------------------------------- lullaby (six-eight; four two-bar phrases)
N1 = [(0, 'La4', 2), (2, 'Sib4', 1), (3, 'Do5', 3), (6, 'La4', 2), (8, 'Sol4', 1), (9, 'Fa4', 3)]
N2 = [(0, 'Sol4', 2), (2, 'La4', 1), (3, 'Sib4', 2), (5, 'Sol4', 1), (6, 'La4', 6)]
N3 = [(0, 'La4', 2), (2, 'Sib4', 1), (3, 'Do5', 2), (5, 'Re5', 1), (6, 'Do5', 2), (8, 'La4', 1), (9, 'Fa4', 3)]
N4 = [(0, 'Sol4', 2), (2, 'Sib4', 1), (3, 'La4', 2), (5, 'Sol4', 1), (6, 'Fa4', 6)]
LEFT_ = {1: (('Fa2', 'Do3', 'La3'), ('Re3', 'La3', 'Fa3')), 2: (('Sib2', 'Fa3', 'Re3'), ('Do3', 'Sol3', 'Mi3')), 3: (('La2', 'Do3', 'Fa3'), ('Sib2', 'Fa3', 'Re3')), 4: (('Do3', 'Sol3', 'Mi3'), ('Fa2', 'Do3', 'La3'))}
SENTENCES = {1: N1, 2: N2, 3: N3, 4: N4}
# (time, phrase, eighth note duration, forgotten notes)
PLAY_NOTES = [(2.0, 1, 1 / 3, ()), (8.0, 2, 1 / 3, ()), (16.0, 3, 1 / 3, ()), (22.0, 4, 1 / 3, ()), (34.0, 1, .35, ()), (43.0, 2, .36, (2,)), (52.0, 3, .37, (3, 5)), (61.0, 4, .39, (1, 3)), (70.0, 1, .42, (1, 3, 4)), (78.5, 2, .46, (1, 2, 3))]
DOWNSAMPLES = ('La', 'Re', 'Mi')                                                          # degrees that drop a semitone in minor


def sound_pos(label, k):
    """k=0 major, k=1 minor; in between the note is partway."""
    f = nn(label); return f * 2 ** (-k / 12) if label.rstrip('0123456789') in DOWNSAMPLES else f


def _note(a): return P.note_(*a)


def _beat(a):
    """Edit hit: chord and deep boom, as long as the state lasts."""
    A, g, duration, seed = a; z = duration + 1.6; y = Iz(z); gm = Iz(z); q = R(seed)
    for i, no in enumerate(A): y.add_on(P.note_(nn(no), z, .74 if g > .5 else .56, .46 if g > .5 else .6, i + 40, None, 1.4), .009 * i + abs(q.normal(0, .005)), .36 if i < 2 else .27)
    if g > .46: gm.add_on(thud(1.6, 88, 36, .05, .35, .3), 0, .36 if g > .7 else .21)
    m = n_(z); e = np.clip((duration - np.arange(m) / SR) / .12 + 1, 0, 1)[:, None]; return y.x[:m] * e * g, gm.x[:m] * e * g


# first state F major, last state F minor
AK = {99.: (('Fa1', 'Fa2', 'Do4', 'Lab4', 'Do5'), .74), 101.: (('La1', 'La2', 'Do4', 'Fa4', 'Do5'), .60), 103.: (('Reb2', 'Lab2', 'Fa4', 'Lab4', 'Reb5'), .56), 104.: (('Do2', 'Sol3', 'Mi4', 'Do5'), .42), 105.: (('Sib1', 'Sib2', 'Reb4', 'Fa4'), .42),
      105.5: (('La1', 'Do5', 'Fa5'), .25), 106.: (('Reb5', 'Fa5'), .27), 106.5: (('Do3', 'Mi5'), .28), 107.: (('Reb3', 'Fa5'), .30), 107.5: (('Do2', 'Mi5', 'Sol5'), .36)}


def mother():
    """The mother's hum: third and fourth phrases of the lullaby, mouth closed. Her age is in the voice: she does not quite hit the note, runs out of breath, the voice trembles faintly."""
    q = R(61); e = .415; b = [(no[:-1] + str(int(no[-1]) - 1), u) for _, no, u in N3 + N4]; f0 = nn('La3'); t = .55; L = []
    for i, (no, u) in enumerate(b): L.append((t, 12 * math.log2(nn(no) / f0) + q.normal(0, .10), u * e)); t += u * e * q.uniform(.95, 1.07) + (.30 if i == 6 else 0.)
    last = L[-1][0] + L[-1][2]; g = [(0, .55), (1.6, .9), (3.0, 1.), (L[6][0] + .9, .8), (L[7][0] - .30, .04), (L[7][0] + .06, .7), (L[9][0], .95), (L[11][0], .85), (last, .45)]
    y = voice.song(L, f0, [(0, 'm'), (last + 1, 'm')], last + .8, 9, True, tightness=.46, vibrato=.22, breath=1.6, extent=39, scroll=6., dark=3200., breaths=[(.03, .46), (L[7][0] - .40, .34)], power=g, haze_amt=.006); return y, last


# ---------------------------------------------------------------- the whole film
def main_part():
    t0 = time.time(); timing = lambda label: print(f'  {label} {time.time() - t0:.1f} s', flush=True); r = R(5); qm = R(77)
    dry, wet, pk, pi_ = (Iz(S + 1) for _ in range(4)); LOW_NOTES, NARROW = [], []           # `pk`, `pi_`: the piano's own path; miked at the very end and added to the others
    def play(f, a, duration, speed, soft_, seed, kk_in, ki_in, foot=True, release=None):
        a = a + qm.normal(0, .009); b = None if release is None else max(release + .10 - a, .5); LOW_NOTES.append(((f, duration if b is None else min(duration, b + 1.6), min(speed * qm.uniform(.85, 1.16), 1.), float(np.clip(soft_ + qm.uniform(-.09, .10), .05, 1.)), seed, b, 1.4), a, kk_in, ki_in))
        if foot: pk.add_on(P.pedal(qm, True), a - .10, .020 * kk_in / .24); pk.add_on(P.pedal(qm, False), a + .12, .026 * kk_in / .24)
    def sentence(a, c, e, forget, k, power=1., left=True, end_at=None, far=0.):
        """One phrase of the lullaby. Stress at the start of the bar; a small swell within the melody."""
        L = SENTENCES[c]; last = a + 12 * e
        for i, (v, no, u) in enumerate(L):
            if i in forget: continue
            h = (.40 if v % 6 == 0 else .31 if v % 3 == 0 else .26) * (1 + .12 * math.sin(math.pi * v / 12)) * power; play(sound_pos(no, k), a + v * e * (1 + .035 * (v / 12) ** 2) + r.normal(0, .016) + .014 * (v % 3 != 0), max(u * e + 2.6, 3.4), h, yk(.56, .82, k), a and int(a * 7) + i, yk(.25, .15, max(k, far)), yk(.12, .28, max(k, far)), False)
        if left:
            for m in (0, 1):
                A = LEFT_[c][m]; b = a + 6 * e * m; bt = b + 6 * e if m == 0 else (end_at or last + 1.5); play(sound_pos(A[0], k), b, 7., .36 * power, .62 + .15 * k, int(b * 3), yk(.23, .15, k), yk(.10, .22, k), m == 0, bt)
                for j, no in enumerate(A[1:]): play(sound_pos(no, k), b + 3 * e + .02 * j, 6., .22 * power, .74 + .12 * k, int(b * 3) + 5 + j, yk(.18, .12, k), yk(.12, .24, k), False, bt)
    # --- room hum, bird, cricket
    n = n_(S + 1); t = np.arange(n) / SR; k = np.clip((t - 4) / 86, 0, 1); g1, g2 = noise_tex(S + 1, 'pink', 1, True), noise_tex(S + 1, 'brown', 2, True)
    wave = (.45 + .55 * np.clip(np.sin(2 * np.pi * t / 8.3) + .35 * np.sin(2 * np.pi * t / 5.1 + 1), 0, 2) / 1.35)[:, None]; sea = filtered(g1, 520 + 420 * wave[:, 0], .6) * wave * .05
    es = (.5 + .5 * np.sin(2 * np.pi * t / 13.7) * np.sin(2 * np.pi * t / 5.9 + 2))[:, None]; wind = filtered(g1, 240 + 260 * es[:, 0], 1.6, 'band') * (.3 + es) * .11; room = lowpass(g2, 150) * .02 + sea * (1 - k[:, None]) + wind * k[:, None]; kz = Iz(S + 1); q = 1.2
    while q < 92:
        if r.random() < (1 - K(q)) ** 1.1: kz.add_on(bird(r.uniform(2300, 3900), int(q * 100)), q, r.uniform(.012, .034), r.uniform(-.2, .9))
        q += r.uniform(1.3, 3.4)
    cr = cricket(S + 1, 4)[:, None] * [.55, .85] * .0062 * (k[:, None] ** 3); timing('backdrop')
    # --- clock: pulls back where the questions begin, then returns
    for i in range(int(S)):
        dg = r.uniform(.78, 1.16) * (1 - .34 * math.exp(-((i - 46) / 15) ** 2))
        if i < timeline.LAMP_OFF[0] + 1 and not (S0 - .2 < i < CUTS + 5.9) and not (100 <= i < 116) and not (timeline.YEARS[0] <= i < 144): y = tick(K(i) if i < S0 else 1., i % 2, dg); dry.add_on(y, i, .088 * (1 - .42 * min(max((i - 30) / 45, 0), 1)) if i < 113 else .088 * max(1 - (i - 116) / 44, .35), -.12); wet.add_on(y, i, .045)
    # --- the lullaby being forgotten
    for a, c, e, un in PLAY_NOTES: sentence(a, c, e, un, K(a + 2) ** .9)
    play(nn('Fa2'), 86.0, 6., .30, .85, 860, .14, .26, False); play(sound_pos('La4', 1.), 87.2, 5., .24, .88, 861, .10, .28, False)
    u = 11.; y = layer_tone([nn('Fa1'), nn('Do2'), nn('Fa#2')], u, curve([(0, 150), (u, 1300)], u), 6., .04, 5, 14, 3); dry.add_on(y, S0 - u, .15); y = highpass(noise_tex(3., 'pink', 9, True), 900) * (np.linspace(0, 1, n_(3.)) ** 3)[:, None]; dry.add_on(y, S0 - 3., .032)
    # --- edit: in the first state the lullaby returns with all its notes
    sentence(94.0, 1, .30, (), 0., 1.5, True, 99.0); sentence(97.6, 2, .30, (3, 4), 0., 1.3, False)
    KG = [x for x in timeline.EDIT if x[0] >= CUTS]
    for i, (a, ne) in enumerate(KG):
        b = KG[i + 1][0] if i + 1 < len(KG) else a + 6; first = 'first' in ne
        if a == CUTS: NARROW.append(((('Fa1', 'Fa2', 'Do4', 'Fa4'), .92, b - a, int(a)), a, .34))
        if a in AK: NARROW.append(((*AK[a], b - a, int(a * 2)), a, .2))
        if a < 115.6:                                                                  # that state's own room
            m = n_(b - a); o = (sea[n_(3):n_(3) + m] * 1.6 if first else wind[n_(80):n_(80) + m] * 1.5 + cricket(b - a, 4)[:m, None] * [.0065, .0085]); dry.add_on(o * np.minimum(np.arange(m) / 200, 1)[:, None], a, 1. if b - a > .8 else .3)
            for x in np.arange(math.ceil(a), b): dry.add_on(tick(0. if first else 1., int(x) % 2, (.19 if first else .14) if a < 108 else .09), x, 1, -.12)
    dry.add_on(bird(3000, 77), 95.1, .05, .5); dry.add_on(bird(3500, 78), 97.2, .04, -.3)
    for a, sr_, no in ((108., 3., 'Do5'), (113., 1., 'La4')): dry.add_on(purr(sr_, int(a), a), a, .125); play(nn(no), a + .02, 5., .34, .85, int(a), .22, .3, False)      # cat: a single note and a purr; neither on the cushion
    for a, no in ((111., 'Reb2'), (114., 'Do2')): play(nn(no), a + .02, 6., .3, .9, int(a), .15, .13, False)
    m_ = purr(78., 3, 1.); tm = 1. + np.arange(len(m_)) / SR; dry.add_on(m_ * np.interp(tm, [1, 4, 14, 74, 79], [0, 1, 1, .0, 0]) ** 1.3, 1., .034, -.35); timing('edit')          # a barely audible purr from the start; no one notices it stop
    # --- last state: lullaby in minor, in fragments
    sentence(116.4, 1, .40, (1,), 1.); sentence(122.2, 4, .42, (1, 3), 1.); play(sound_pos('La4', 1.), 126.9, 5., .30, .85, 1269, .16, .30, False)
    play(nn('Do5'), 129.25, 6., .30, .85, 3, .20, .30, False)                           # photograph: the room falls silent
    Y0, Y1 = timeline.YEARS; a_ = Y0; ii = 0
    while a_ < Y1 - .02:                                                               # years: the hits soften as they speed up, merging into a single breath
        u_ = (a_ - Y0) / (Y1 - Y0); h_ = 1.4 + 8.6 * math.sin(math.pi * min(u_ * 1.06, 1.)) ** 1.5; v_ = (1.4 / h_) ** .55; y = lowpass(tick(.35 * u_, ii % 2, 1.), 900 + 5200 * v_ ** 2, 1); dry.add_on(y, a_, .115 * v_, -.12 + .1 * math.sin(ii)); wet.add_on(y, a_, .050 * v_); a_ += 1 / h_; ii += 1
    m_ = n_(Y1 - Y0); w_ = np.arange(m_) / m_; e_ = np.sin(np.pi * w_ ** .9) ** 1.6
    for c_ in (0, 1): dry.add_on(filtered(R(880 + c_).standard_normal(m_), 260 + 1300 * e_, .8, 'band') * e_, Y0, .036, -.6 + 1.2 * c_)
    for m, (no, d) in enumerate(zip(('Fa3', 'La3', 'Do4', 'Fa4', 'Lab4', 'Do5'), (0, .95, 1.85, 2.70, 3.50, 4.30))): play(nn(no), Y0 + .1 + d, 7., .30 + .015 * m, .74, 60 + m, .19, .30, m == 0)
    # --- the mother hums; the piano only touches the start of each bar
    y, last = mother(); A0 = timeline.LAMP_OFF[0] - last + .12; dry.add_on(y * np.clip((timeline.LAMP_OFF[0] + .05 - A0 - np.arange(len(y)) / SR) / .05, 0, 1), A0, .240, .06); wet.add_on(y, A0, .030); print(f'  humming {A0:.2f}-{A0 + last:.2f}')
    for a, A in ((A0 + .55, ('La2', 'Fa3', 'Do4')), (A0 + 3.05, ('Sib2', 'Fa3', 'Re4')), (A0 + 5.9, ('Do3', 'Sib3', 'Mi4')), (A0 + 8.45, ('Fa2', 'Do3', 'La3'))):
        for j, no in enumerate(A): play(nn(no), a + (0., .62, 1.24)[j], 6.5, (.30, .22, .22)[j], .80, int(a) + j, .10, .20, j == 0)
    sentence(timeline.TITLE_TIME[0], 4, .40, (), 0., .95, True, S, .4)
    click = lambda f: chime([f, f * 2.3, f * 4.1], [1, .6, .4], [.008, .005, .003], .08) + band(r.standard_normal(n_(.08)), 1500, 7000) * np.exp(-np.arange(n_(.08)) / SR / .0016) * .5
    dry.add_on(click(1500), timeline.LAMP_TIME, .22, -.6); wet.add_on(click(1500), timeline.LAMP_TIME, .10, -.6); dry.add_on(click(1100), timeline.LAMP_OFF[0], .34, -.6)
    # --- pencil: speed, from the text on screen
    HR = captions.motion(); ke = len(HR) - len(timeline.LABELS); KL = [(a, pencil(v, 300 + i)) for i, (a, T, kind, v) in enumerate(HR) if kind == 'typeface']
    for a, y in KL:
        if not S0 <= a < CUTS: dry.add_on(y, a, .015 * r.uniform(.8, 1.15))
    for i, e in enumerate(timeline.LABELS): dry.add_on(line(400 + i), e[0], .050 * r.uniform(.6, 1.25), (e[2][0] / 960 - 1) * .7); dry.add_on(chime([760 * 1.028 ** i, 1530 * 1.028 ** i], [1, .3], [.022, .01], .15), e[0], .035, (e[2][0] / 960 - 1) * .7)
    timing('pencil')
    with ProcessPoolExecutor(6) as h:
        for y, (_, a, kk_in, ki_in) in zip(h.map(_note, [q[0] for q in LOW_NOTES], chunksize=4), LOW_NOTES): pk.add_on(y, a, kk_in); pi_.add_on(y, a, ki_in)
        for (y, gm), (_, a, w) in zip(h.map(_beat, [q[0] for q in NARROW]), NARROW): pk.add_on(y, a); pi_.add_on(y, a, w); dry.add_on(gm, a); wet.add_on(gm, a, w)
    timing(f'{len(LOW_NOTES)} note, {len(NARROW)} hit_beat')
    # --- mix
    PK, PI = (P.microphone(P.pedal_echo(v)) for v in (pk.x, pi_.x)); GP = 10 ** ((height_at(pk.x) + 1.5 - height_at(PK)) / 20); dry.x += PK * GP; wet.x += PI * GP; timing('microphone')
    W = echo(wet.x, 2.8, .45, .02); x = extend(dry.x, W) + W * .5; x = x[:n]; backdrop = room + kz.x; backdrop = backdrop + echo(kz.x, 2.2, .6)[:n] * .25; z = np.ones(n)
    for a, b, v, ga, gb in ((CUTS, 115.6, 0., .01, 1.5), (129., 152.5, .12, .5, 2.)): z *= 1 - (1 - v) * np.clip((t - a) / ga, 0, 1) * np.clip((b - t) / gb, 0, 1)      # in the edit each state's own sound replaces the bed; in the photo the room falls silent
    x = x + cr * (1 - (1 - .12) * np.clip((t - 129.) / .5, 0, 1) * np.clip((138.5 - t) / 3., 0, 1))[:, None] * np.where((t >= CUTS) & (t < 115.6), 0., np.where(t > 116, np.clip((timeline.TITLE_TIME[0] + 1.6 - t) / 4, 0, 1), 1))[:, None]      # the insects accompany the mother, the wind stops
    x = x + backdrop * z[:, None] * np.where(t > 116, np.clip((timeline.TITLE_TIME[0] + 1.6 - t) / 4, 0, 1), 1)[:, None]; x = x * (1 - np.clip((t - S0) / .03, 0, 1) * np.clip((CUTS - t) / .002, 0, 1))[:, None]        # full silence
    for a, y in KL:                                                                    # when the room falls silent only the pencil is heard
        if S0 <= a < CUTS: j = n_(a); x[j:j + len(y)] += y[:, None] * .042
    x = x[:n_(S)] * np.clip((S - t[:n_(S)]) / .8, 0, 1)[:, None]; save_to(sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(D, 'sound.wav'), finish(x, -15., -1.3)); timing('done')


if __name__ == '__main__': main_part()
