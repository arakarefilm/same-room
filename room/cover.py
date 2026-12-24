"""The cover: the room as it was and the room as it is, in one picture, divided by the film's red pencil.
  FRAMES=frame/full python cover.py cover.jpg                    for the page
  FRAMES=frame/full python cover.py thumbnail.jpg "What changed?"   with a line of handwriting
"""
import math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.join(D, '..', 'lib')]
import numpy as np, cv2
from renderer import Renderer
from film import Film
import captions

W, H = 1920, 1080
FIRST, LAST = 96., 117.                       # the edit shows the room as it was, then as it is
TOP, BOTTOM = 1012., 932.                     # where the dividing line meets the edges


def grain(h, w, seed=4):
    """Paper: the wax catches on its ridges."""
    r = np.random.default_rng(seed); n = sum(a * cv2.resize(r.random((int(h / s) + 2, int(w / s) + 2)).astype('f4'), (w, h), interpolation=cv2.INTER_CUBIC) for s, a in ((1.4, .55), (3., .45))); return np.clip((n - .16) / .46, 0, 1)


def wax(picture, cover, tint, dark, blur, rough):
    """Lays a pencil stroke and its soft shadow over a finished picture (0..1)."""
    k = cover * (1 - rough * (1 - grain(*cover.shape))); s = np.clip(cv2.GaussianBlur(cover, (0, 0), blur) * 1.9, 0, 1) * dark * (1 - k); a = (k + s * (1 - k))[..., None]
    return picture * (1 - a) + np.array(tint) * k[..., None]


def divide():
    """How much of each pixel belongs to the last state, and the wobbling line between the two."""
    r = np.random.default_rng(9); y = np.arange(H); wobble = np.interp(y, np.linspace(0, H, 14), r.normal(0, 5., 14)); wobble = np.convolve(np.pad(wobble, 60, 'edge'), np.ones(121) / 121, 'valid')
    x = TOP + (BOTTOM - TOP) * y / H + wobble; X = np.arange(W) + .5; d = (X[None] - x[:, None]) * math.cos(math.atan2(TOP - BOTTOM, H)); thick = 4.6 + 1.3 * np.sin(y / 170. + 1)[:, None]
    return np.clip(d + .5, 0, 1).astype('f4'), np.clip(thick - abs(d) + .5, 0, 1).astype('f4')


def main():
    c = Renderer(W, H, [D]); f = Film(c); f.captioner.draw_frame = lambda *a: None; shots = []
    for t in (FIRST, LAST): f.frame(t); shots.append(c.read_at().astype('f4') / 255)
    side, stroke = divide(); p = shots[0] * (1 - side[..., None]) + shots[1] * side[..., None]; p = wax(p, stroke, (.80, .085, .055), .45, 5, .38)
    if len(sys.argv) > 2:
        height = 176; hand = captions.EL.write_out(sys.argv[2]); cover, _ = hand.mask(height, margin=60, thickness=1.18); h, w = cover.shape; x, y = int(W / 2 - hand.width * height / 212 / 2 - hand.left), int(.905 * H - hand.base); m = np.zeros((H, W), 'f4')
        y1, x1 = min(y + h, H), min(x + w, W); m[max(y, 0):y1, max(x, 0):x1] = cover[max(-y, 0):y1 - y, max(-x, 0):x1 - x]; p = wax(p, m, (.985, .955, .885), .80, 16, .13)
    cv2.imwrite(sys.argv[1], (np.clip(p, 0, 1) * 255 + .5).astype('u1')[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == '__main__': main()
