"""Packs the film into one index.html that plays by itself: no server, no download, no library.

    python web/build.py --frames FOLDER [--sound en=a.wav --sound tr=b.wav] [--quality 70] [--out index.html]

FOLDER holds the baked moments that room/room.py renders (day_046.00.npy and so on).
Light goes in as AVIF on a log curve, distances and handwriting as lossless WebP, sound as MP3.
"""
import argparse, base64, functools, glob, importlib, io, json, math, os, re, subprocess, sys
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, 'room'), os.path.join(ROOT, 'lib')]
GAIN, PEAK, NEAR = 120., 26., .62              # log curve of the light; largest inverse distance (1/m)
WHITE, RED = (.985, .955, .885), (.80, .085, .055)
OPENING = {'en': [('Same Room', 190, .5, .500, .5), ('Click to start, with sound.', 56, .5, .640, 1.9), ('F is full screen. L is Turkish.', 40, .5, .720, 3.4)],
           'tr': [('Aynı Oda', 190, .5, .500, .5), ('Başlamak için tıkla. Sesi aç.', 56, .5, .640, 1.7), ('F tam ekran. L İngilizce.', 40, .5, .720, 3.2)]}


class Page:
    """Collects the files that go into the page."""
    def __init__(self): self.files = {}

    def add(self, key, data, kind): self.files[key] = (kind, data)

    def picture(self, key, pixels, **options):
        b = io.BytesIO(); Image.fromarray(pixels).save(b, **options); self.add(key, b.getvalue(), 'image/' + options['format'].lower())

    def html(self):
        whole, done, out = sum(len(d) for _, d in self.files.values()), 0, []
        for k, (t, d) in self.files.items(): done += len(d); out.append(f'<script type="text/plain" id="{k}" data-type="{t}">{base64.b64encode(d).decode()}</script><script>arrived({done / whole:.3f})</script>')
        return '\n'.join(out)


# ---------------------------------------------------------------- baked light and distances

def moments(folder, name):
    """{second: file} of one kind of baked picture."""
    return {float(re.search(r'_([\d.]+)\.npy$', f).group(1)): f for f in glob.glob(os.path.join(glob.escape(folder), name + '_[0-9]*.npy'))}


def light(page, key, linear, quality):
    e = np.log1p(GAIN * np.clip(linear.astype('f4'), 0, PEAK)) / math.log1p(GAIN * PEAK)
    page.picture(key, (e * 255 + .5).astype('u1'), format='AVIF', quality=quality, subsampling='4:4:4', speed=4)


def distance(page, key, position):
    """Every pixel's distance from the lens, 12 bits. 0 means outside the window."""
    y = position[..., 1]; inverse = np.where(y > 11, 0, 1 / np.maximum(y + 5.2, .5)); q = np.clip(inverse / NEAR * 4095 + .5, 0, 4095).astype('u2')
    page.picture(key, np.dstack([q >> 4, (q & 15) << 4, 0 * q]).astype('u1'), format='WEBP', lossless=True, quality=80, method=6)


def slopes(position):
    """Left, right, top and bottom slope of the view, read back from the positions themselves."""
    h, w = position.shape[:2]; u, v = (np.arange(w) + .5) / w, (np.arange(h) + .5) / h; U, V = np.meshgrid(u, v); inside = position[..., 1] < 11
    d = position[..., 1][inside] + 5.2; out = []
    for axis, s, base in ((0, U, 0.), (2, V, 1.5)):
        a = np.stack([1 - s[inside], s[inside]], 1); out += [float(x) for x in np.linalg.lstsq(a, (position[..., axis][inside] - base) / d, rcond=None)[0]]
    return [round(x, 6) for x in out]


def bake(page, folder, quality, every):
    got = {k: moments(folder, k) for k in ('day', 'sun', 'near', 'sea', 'photo', 'cat', 'catsun', 'catnear', 'lamp', 'night', 'photolamp', 'sky')}
    load = lambda f: np.load(f).astype('f4'); film = {'moments': {}, 'rays': {}}; key = lambda k, t: f'{k}-{int(round(t)):03d}'
    for whole, sun, a, b in (('day', 'sun', 'fill', 'sun'), ('cat', 'catsun', 'catfill', 'catsun')):
        for t in sorted(got[whole]):                                   # sunlight is kept apart: the leaves cut it while the film plays
            x = load(got[whole][t]); s = np.minimum(load(got[sun][t]), x); light(page, key(a, t), x - s, quality); light(page, key(b, t), s, quality)
        film['moments'][a] = film['moments'][b] = sorted(got[whole])
    for k, a in (('near', 'near'), ('catnear', 'catnear')):
        for t in sorted(got[k]): distance(page, key(a, t), load(got[k][t]))
        film['moments'][a] = sorted(got[k]); film['rays']['room' if k == 'near' else 'cat'] = slopes(load(got[k][min(got[k])]))
    photo = sorted(got['photo']); photo = [t for i, t in enumerate(photo) if t % every == 0 or t in (photo[0], photo[-1])]; film['moments']['photo'] = photo
    for t in photo: light(page, key('photo', t), load(got['photo'][t]), quality)
    film['moments']['coast'] = sorted(got['sea'])
    for t in film['moments']['coast']: page.picture(key('coast', t), (np.clip(load(got['sea'][t])[..., 0], 0, 1) * 255 + .5).astype('u1'), format='WEBP', quality=86, method=6)
    for k, a in (('lamp', 'lamp'), ('night', 'night'), ('photolamp', 'photolamp')): light(page, a, load(next(iter(got[k].values()))), quality)
    page.picture('sky', (np.clip(load(next(iter(got['sky'].values())))[..., 0], 0, 1) * 255 + .5).astype('u1'), format='WEBP', quality=90, method=6)
    return film


# ---------------------------------------------------------------- handwriting

def module(name, language):
    """The timeline picks its language when it is imported, so import it afresh."""
    os.environ['FILM_LANGUAGE'] = language
    for m in ('timeline', 'captions'): sys.modules.pop(m, None)
    return importlib.import_module(name)


def stroke(page, key, cover, when, x, y, blur, **more):
    """Red: where the wax is. Green: when the pencil was there. The shadow is the same, blurred and small."""
    page.picture('ink-' + key, (np.dstack([cover, when, 0 * cover]).clip(0, 1) * 255 + .5).astype('u1'), format='WEBP', lossless=True, quality=80, method=6)
    b, w = cv2.GaussianBlur(cover, (0, 0), blur), cv2.GaussianBlur(cover * when, (0, 0), blur); w = np.where(b > 1e-4, w / np.maximum(b, 1e-4), 1); s = np.dstack([np.clip(b * 1.9, 0, 1), w, 0 * b]).astype('f4')
    s = cv2.resize(s, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); page.picture('shade-' + key, (s.clip(0, 1) * 255 + .5).astype('u1'), format='WEBP', lossless=True, quality=80, method=6)
    return dict(ink='ink-' + key, shade='shade-' + key, box=[int(x), int(y), cover.shape[1], cover.shape[0]], **more)


def line(page, key, captions, text, height, x, base, **more):
    hand = captions.EL.write_out(text); cover, when = hand.mask(height, margin=46); e = height / 212
    x0, y0 = x * 1920 - hand.width * e / 2 - hand.left, base * 1080 - hand.base; X, Y = math.floor(x0), math.floor(y0)
    return stroke(page, key, captions.scroll(cover, x0 - X, y0 - Y), when, X, Y, 13, tint=WHITE, dark=.62, grain=1., **more)


def words(page, language):
    captions, timeline = module('captions', language), sys.modules['timeline']; lines, labels = [], []
    for i, (a, b, text, height, x, base) in enumerate(captions.sentences()): lines.append(line(page, f'{language}{i:02d}', captions, text, height, x, base, t0=a, t1=b, draw=captions.writing_time(text)))
    for i, (a, text, _, (x, y)) in enumerate(timeline.LABELS):
        hand = captions.EL.write_out(f'{i + 1}. {text}'); cover, when = hand.mask(50, margin=26, thickness=1.25)
        labels.append(stroke(page, f'{language}l{i:02d}', cover, when, x - hand.width * 50 / 212 / 2 - hand.left, y - hand.base, 7, tint=WHITE, dark=.66, grain=1., t0=a + .06, draw=.30))
    opening = [line(page, f'{language}o{i}', captions, text, height, x, base, t0=t, draw=captions.writing_time(text)) for i, (text, height, x, base, t) in enumerate(OPENING[language])]
    return dict(title=OPENING[language][0][0], lines=lines, labels=labels, opening=opening)


def circles(page):
    """The red pencil circles around everything that changed."""
    from handwriting import circle
    timeline = module('timeline', 'en'); out = []
    for i, (a, _, (cx, cy, rx, ry), _) in enumerate(timeline.LABELS):
        p, thick = circle(rx, ry, 20 + i, pencil=8.5); low = np.floor(p.min(0) - 24).astype(int); w, h = np.ceil(p.max(0) - low + 24).astype(int); q = p - low; n = len(q); at = np.linspace(0, 1, n) ** .8
        Y, X = np.mgrid[:h, :w].astype('f4') + .5; cover, when = np.zeros((h, w), 'f4'), np.ones((h, w), 'f4')
        for j in range(n - 1):
            r = (thick[j] + thick[j + 1]) / 4; d = q[j + 1] - q[j]; x0, y0 = np.floor(np.minimum(q[j], q[j + 1]) - r - 2).astype(int).clip(0); x1, y1 = np.ceil(np.maximum(q[j], q[j + 1]) + r + 3).astype(int); s = np.s_[y0:y1, x0:x1]
            u = np.clip(((X[s] - q[j][0]) * d[0] + (Y[s] - q[j][1]) * d[1]) / max(d @ d, 1e-6), 0, 1); v = np.clip(r - np.hypot(X[s] - q[j][0] - u * d[0], Y[s] - q[j][1] - u * d[1]) + .5, 0, 1); cover[s] = np.maximum(cover[s], v); when[s] = np.where(v > 0, np.minimum(when[s], at[j]), when[s])
        out.append(stroke(page, f'c{i:02d}', cover, when, cx + low[0], cy + low[1], 5, tint=RED, dark=.38, grain=1.6, t0=a, draw=.24))
    return out


# ---------------------------------------------------------------- numbers the player needs, straight from the film's own tables

def numbers(film):
    timeline = module('timeline', 'en'); import landscape, film as movie; n, waves, phases = movie._waves()
    name = lambda s: s.replace('k-', 'cat-')
    film.update(length=timeline.DURATION, last=timeline.CHANGES_END, cuts=[[a, name(n)] for a, n in timeline.EDIT], years=timeline.YEARS, evening=timeline.EVENING, lampOn=timeline.LAMP_TIME, lampOff=timeline.LAMP_OFF, photoLamp=timeline.PHOTO_LAMP,
                changes=timeline.CHANGES, birds=timeline.BIRDS, ear=timeline.EAR, earAt=timeline.EAR_AT, tail=timeline.TAIL, tailAt=timeline.TAIL_AT, circlesEnd=timeline.LABELS_END, toSun=[round(float(x), 6) for x in movie.SUN], sea=landscape.SEA,
                haze=[round(float(landscape.haze(timeline.everything(t)['landscape'])), 5) for t in range(int(timeline.CHANGES_END) + 1)], waves=waves, phases=phases, pack=dict(gain=GAIN, peak=PEAK, near=NEAR), pinned=['lamp', 'night', 'photolamp', 'sky'])
    return film


def main():
    a = argparse.ArgumentParser(); a.add_argument('--frames', required=True); a.add_argument('--sound', action='append', default=[]); a.add_argument('--quality', type=int, default=70); a.add_argument('--photo-every', type=float, default=4); a.add_argument('--out', default=os.path.join(ROOT, 'index.html')); a = a.parse_args()
    page = Page(); film = numbers(bake(page, a.frames, a.quality, a.photo_every)); film['circles'] = circles(page); film['text'] = {k: words(page, k) for k in ('en', 'tr')}
    for s in a.sound:
        language, wav = s.split('=', 1); page.add('sound-' + language, subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-map_metadata', '-1', '-c:a', 'libmp3lame', '-b:a', '192k', '-f', 'mp3', '-'], check=True, stdout=subprocess.PIPE).stdout, 'audio/mpeg')
    read = lambda *p: open(os.path.join(HERE, *p), encoding='utf-8').read()
    shaders = ',\n'.join(f'{json.dumps(f)}: {json.dumps(read("shaders", f))}' for f in sorted(os.listdir(os.path.join(HERE, 'shaders'))))
    html = read('page.html')
    for mark, text in (('/*FILM*/', json.dumps(film, separators=(',', ':'), ensure_ascii=False)), ('/*PLAYER*/', read('player.js').replace('/*SHADERS*/', shaders)), ('<!--DATA-->', page.html())): assert html.count(mark) == 1, mark; html = html.replace(mark, text)
    open(a.out, 'w', encoding='utf-8', newline='\n').write(html); size = {}
    for k, (_, d) in page.files.items(): k = re.match(r'[a-z]+', k).group(); size[k] = size.get(k, 0) + len(d)
    print(f'{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB,', ', '.join(f'{k} {v / 1e6:.2f}' for k, v in sorted(size.items(), key=lambda z: -z[1])))


if __name__ == '__main__': main()
