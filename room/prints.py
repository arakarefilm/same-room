"""Prints the calendar leaf and radio dial with our own letters (no shapely inside Blender). Output: `data/calendar.npy`, `data/dial.npy`"""
import os, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D, '..', 'lib'))
import numpy as np
from typeface import Typeface
W, H = 300, 420; A = np.ones((H, W, 3), 'f4') * [.95, .92, .84]
def stamp(m, extent, y, paint_color, thickness=70):
    k, _ = Typeface(thickness).mask(m, extent=extent, margin=2); h, w = k.shape; x = (W - w) // 2; y0 = int(y - h / 2); A[y0:y0 + h, x:x + w] = A[y0:y0 + h, x:x + w] * (1 - k[..., None]) + np.array(paint_color) * k[..., None]
A[:74] = [.66, .13, .1]; stamp('ARALIK', 40, 34, (.97, .94, .86), 90); stamp('24', 210, 205, (.12, .1, .1), 104); stamp('Perşembe', 40, 345, (.66, .13, .1), 80); A[388:390, 40:260] = .5
np.save(os.path.join(D, 'data', 'calendar.npy'), A.astype('f4')); print('calendar', A.shape)


def dial():
    """Old radio dial: 100 x 70 mm, 16 pixels per millimeter. Three bands; each band has a scale, station names and numbers."""
    P = 16; W, H = 100 * P, 70 * P; y, x = np.mgrid[0:H, 0:W].astype('f4'); u, v = x / P - 50, 35 - y / P                       # mm, center is zero
    r = np.clip(np.hypot(u / 62, (v + 6) / 48), 0, 1)[..., None] ** 1.6; A = np.array([.965, .885, .675]) * (1 - r) + np.array([.845, .690, .425]) * r
    DARK, GINGER, EDGE_COL = np.array([.215, .125, .055]), np.array([.60, .13, .085]), np.array([.45, .31, .14])
    def paint(m, paint_color, a=1.): A[:] = A * (1 - a * m[..., None]) + paint_color * a * m[..., None]
    line = lambda d, thickness: np.clip((thickness / 2 - np.abs(d)) * P + .5, 0, 1)                                                     # d: distance to the line (mm), soft edged
    spacing_of = lambda q, a, b: np.clip((q - a) * P + .5, 0, 1) * np.clip((b - q) * P + .5, 0, 1)
    def stamp(m, mm, cx, cy, paint_color, thickness=70, between=.06, a=.95):
        """Prints the text centered at (cx, cy) with a cap height of `mm`."""
        yz = Typeface(thickness); extent = mm * P / .70; k, _ = yz.mask(m, extent=extent, margin=3, spacing_of=between); h, w = k.shape; x0 = int(round((cx + 50) * P - w / 2)); y0 = int(round((35 - cy) * P + mm * P / 2 - yz.base)); a0, b0 = max(x0, 0), max(y0, 0); a1, b1 = min(x0 + w, W), min(y0 + h, H)
        q = k[b0 - y0:b1 - y0, a0 - x0:a1 - x0, None] * a; A[b0:b1, a0:a1] = A[b0:b1, a0:a1] * (1 - q) + paint_color * q; return w / P
    STRIPS = [(19.5, 'U', ('ANKARA', 'VARŞOVA', 'MOSKOVA'), ('150', '200', '250', '300', '350')), (3.0, 'O', ('İSTANBUL', 'ATİNA', 'VİYANA', 'ROMA'), ('550', '700', '900', '1200', '1600')), (-13.5, 'K', ('LONDRA', 'PARİS', 'KAHİRE', 'TOKYO'), ('49', '41', '31', '25', '19', '16'))]
    for yy, glyph, names, number in STRIPS:
        paint(line(v - yy, .28) * spacing_of(u, -38, 44), DARK, .9)
        for i in range(42):
            q = -38 + i * 2.; uz = 2.3 if i % 10 == 0 else 1.7 if i % 5 == 0 else 1.05; paint(line(u - q, .30 if i % 5 == 0 else .2) * spacing_of(v, yy, yy + uz), DARK, .9)
        n = len(names)
        for i, m in enumerate(names): stamp(m, 2.55, -30 + (66 / (n - 1)) * i, yy + 5.0, DARK, 74, .05)
        for i, m in enumerate(number): stamp(m, 1.75, -36 + (78 / (len(number) - 1)) * i, yy - 2.6, GINGER, 66, .03, .85)
        stamp(glyph, 3.3, -44, yy + 1.6, GINGER, 90)
    stamp('KENDİ STİLİNDE', 1.7, 0, -26.5, DARK, 60, .55, .8)
    for q in (-1, 1): paint(line(v + 26.5, .22) * spacing_of(u * q, 21, 42), EDGE_COL, .9)
    for d in (1.6, 2.5): paint(np.maximum(line(50 - np.abs(u) - d, .24) * (np.abs(v) < 35 - d), line(35 - np.abs(v) - d, .24) * (np.abs(u) < 50 - d)), EDGE_COL, .8)
    np.save(os.path.join(D, 'data', 'dial.npy'), (np.clip(A, 0, 1) * 255 + .5).astype('u1')); print('dial', A.shape); return A


if __name__ == '__main__':
    A = dial()
    if len(sys.argv) > 1: import cv2; cv2.imwrite(sys.argv[1], (A[..., ::-1] * 255).astype('u1'))
