"""SAME ROOM: blends the keyframes; adds the light shaft, leaf shadow, dust, steam, pendulum, breathing, sea, night and text live.
  `python film.py video --width 1920 --fps 60 --start 0 --last 30 --out a.mp4`      (can start from any moment)
Keyframes: the `FRAMES` environment variable or the `frame` folder here.
"""
import os, sys, glob, math
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, os.path.join(D, '..', 'lib')]
import numpy as np
from renderer import *
import timeline, landscape as MZ
import captions

FRAMES = os.environ.get('FRAMES', os.path.join(D, 'frame'))
CAMERA = dict(near=(0., -5.2, 1.5), mm=28., slope=(-.53, .193)); SCREEN_W = 36 / CAMERA['mm']; MIDDLE = sum(CAMERA['slope']) / 2
SUN = np.array([.62, .76, -.19]); SUN = SUN / np.linalg.norm(SUN)
DUST_COUNT = 1500
soft_step = lambda a, b, x: float(np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)))


def on_screen(x, y, z):
    """World point -> screen (0..1, top to bottom) and screen width per meter."""
    d = y - CAMERA['near'][1]; return .5 + x / d / SCREEN_W, .5 - ((z - CAMERA['near'][2]) / d - MIDDLE) / (SCREEN_W * 9 / 16), 1 / d / SCREEN_W


def _waves(n=44):
    """Wind sea: waves between 0.7 and 20 m, toward the eye and slightly right. (kx, ky, angular speed, slope) and initial phase."""
    r = np.random.default_rng(4); L = np.geomspace(.7, 20., n) * r.uniform(.93, 1.07, n); y = -math.pi / 2 + .35 + r.normal(0, .62, n); k = 2 * math.pi / L; e = math.sqrt(.052 / n)
    return n, ', '.join(f'vec4({a * math.cos(b):.6f}, {a * math.sin(b):.6f}, {math.sqrt(9.81 * a):.6f}, {e:.6f})' for a, b in zip(k, y)), ', '.join(f'{x:.5f}' for x in r.uniform(0, 6.2832, n))


# The live sea behind the window. At each point the wave slopes are summed; the closer to the slope that reflects the sun into the eye, the brighter (Cox-Munk).
SEA = '''in vec2 uv; out vec4 o; uniform float t, power, air; uniform vec4 al; uniform vec2 extent;
const int N = %d; const vec4 D[N] = vec4[N](%s); const float F[N] = float[N](%s);
void main(){ float top = 0., rip = 0.; float da = (al.y - al.x)/extent.x, db = (al.z - al.w)/extent.y; vec3 s = normalize(vec3(.172, 1., .42));
  for(int q = 0; q < 4; q++){ vec2 u = uv + (vec2(q & 1, q >> 1) - .5)*.5/extent; float a = mix(al.x, al.y, u.x), b = max(-mix(al.z, al.w, u.y), .0010), R = 14./b; vec2 p = vec2(a*R, R), ay = vec2(R*da, R*R/14.*db)*.42, e = vec2(0.); float v = .0045;
    for(int i = 0; i < N; i++){ vec4 d = D[i]; vec2 z = d.xy*ay; float g = exp(-.5*dot(z, z)); e += normalize(d.xy)*d.w*g*cos(dot(d.xy, p) - d.z*t + F[i]); v += .25*d.w*d.w*(1. - g*g); }     // waves smaller than a point become roughness
    vec3 h = normalize(vec3(-a, -1., b)) + s; vec2 f = -h.xy/h.z - e; float haze = exp(-air*R); top += exp(-.5*dot(f, f)/v)/(6.2832*v)/(b + .012)*haze; rip -= e.y*haze; }
  o = vec4(vec3(1., .87, .64)*top*.25*power, clamp(rip*.6, -.5, .7)); }''' % _waves()
CIRCLES = '''in vec2 uv; out vec4 o; uniform sampler2D k; uniform float r;
void main(){ ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(k, 0) - 1; vec4 s = vec4(0.); float t = 0.; int n = int(ceil(r)); for(int y = -n; y <= n; y++) for(int x = -n; x <= n; x++){ float w = clamp(r + .5 - length(vec2(x, y)), 0., 1.); if(w > 0.){ s += w*texelFetch(k, clamp(p + ivec2(x, y), ivec2(0), m), 0); t += w; } } o = s/t; }'''
daylight_at = lambda t: timeline.light_up(t)[0]


class Film:
    label, duration, fps = 'same-room', timeline.DURATION, 60
    PASSES = ('day', 'sun', 'near', 'lamp', 'night', 'cat', 'catsun', 'catnear', 'photo', 'photolamp', 'sea', 'sky')

    def __init__(s, c, exposure=1.05, shafts=.026, dust=.8):
        s.c, s.exposure, s.shafts, s.dust = c, exposure, shafts, dust; s.h, s.shaft_map = Target(c, c.w, c.h), Target(c, c.w // 2, c.h // 2); s.captioner = captions.Captioner(c); s.cache = {}; s.keep = set(); s.dn, s.half_target2 = Target(c, 760, 228), Target(c, 760, 228)
        s.entries = {g: sorted((float(os.path.basename(f)[len(g) + 1:-4]), f) for f in glob.glob(os.path.join(FRAMES, g + '_*.npy')) if not f.endswith('.write_out.npy')) for g in s.PASSES}
        s.blank = c.make_texture(2, 2, 4, 'f2', np.zeros((2, 2, 4), 'f2'))
        if not s.entries['day']: raise SystemExit(f'missing keyframe: {FRAMES}')
        s.dust_prog = c.prog('dust.frag', 'dust.vert'); s.dust_vao = c.ctx.vertex_array(s.dust_prog, [])

    # --- keyframes
    def texel_map(s, pathway):
        if pathway not in s.cache:
            a = np.load(pathway); a = np.dstack([a, np.ones(a.shape[:2], a.dtype)]); f4 = 'near' in os.path.basename(pathway)
            if len(s.cache) > 16:
                for y in [y for y in s.cache if y not in s.keep][:6]: s.cache.pop(y).release()
            s.cache[pathway] = s.c.make_texture(a.shape[1], a.shape[0], 4, 'f4' if f4 else 'f2', a.astype('f4' if f4 else 'f2'), sampling_filter='nearest' if f4 else 'linear')
        return s.cache[pathway]

    def pair(s, g, t):
        L = s.entries[g]
        if not L: return s.blank, s.blank, 0.
        i = max([j for j, (x, _) in enumerate(L) if x <= t + 1e-6] or [0]); j = min(i + 1, len(L) - 1); (x0, f0), (x1, f1) = L[i], L[j]; s.keep |= {f0, f1}
        return s.texel_map(f0), s.texel_map(f1), 0. if x1 <= x0 else min(max((t - x0) / (x1 - x0), 0.), 1.)

    # --- one frame (the night base is needed only while the day fades)
    def frame(s, t, dt=0.):
        c = s.c; s.keep = set()                             # all textures of this frame: keeps a texture in use from being deleted when the cache is emptied
        ne = [n for a, n in timeline.EDIT if a <= t][-1]; variant = 1 if ne[:2] == 'k-' else 2 if ne == 'photo' else 0
        ti = t if ne == 'take' else timeline.CHANGES_END * timeline.years_at(t) if ne == 'photo' else 0. if 'first' in ne else timeline.CHANGES_END; k = timeline.everything(ti)
        a0, a1, blend = s.pair(('day', 'cat', 'photo')[variant], ti); b0, b1, _ = s.pair(('sun', 'catsun', 'none')[variant], ti) if variant < 2 else (s.blank, s.blank, 0.); y0, y1, near_mix = s.pair(('near', 'catnear', 'near')[variant], ti) if variant < 2 else (s.blank, s.blank, 0.)
        lm = s.pair('photolamp' if variant == 2 else 'lamp', 99)[0]; gk = s.pair('sky', 99)[0]; gc = s.pair('night', 99)[0] if daylight_at(t) < 1 and variant == 0 and s.entries['night'] else a1; daylight, lam = timeline.light_up(t); d0, d1, sea_blend = s.pair('sea', ti); live = bool(s.entries['sea']) and variant == 0 and daylight > .5 and k['landscape'] < .97
        bird = min([(t - a) / .95 for a in timeline.BIRDS if t > a - .5] + [9.], key=lambda v: abs(v - .5)); light_up = dict(t=t, bird=bird, to_sun=tuple(SUN))
        if live: c.draw_pass(SEA, s.dn, t=t, power=.0105 * (1 - soft_step(.06, .50, k['landscape'])), air=MZ.haze(k['landscape']) / 1000, al=MZ.SEA, extent=(760., 228.)); c.draw_pass(CIRCLES, s.half_target2, k=s.dn, r=4.1)
        ks = 1 - k['cat']; kx, ky, kp = on_screen(-1.40, -1.2, .56); sx, sy, sp = on_screen(-.42, -.06, 1.765); cx, cy, cp = on_screen(-.40, -1.635, .6); ratio = (16 / 9, 1.)
        cat = (.5, .55, .28, .3) if variant == 1 else (kx, ky, .19 * kp, .13 * kp * 16 / 9); (kux, kuy, cubic_coef), (kyx, kyy, kyb) = timeline.EAR[variant == 1], timeline.TAIL[variant == 1]
        if t < timeline.LAMP_OFF[2]:
            if variant == 0: c.draw_pass('shafts.frag', s.shaft_map, near=y0, **light_up)
            c.draw_pass('scene.frag', s.h, variant=variant, a0=a0, a1=a1, b0=b0, b1=b1, near=y0, near2=y1, near_mix=float(near_mix), lam=lm, draw_pass=gc, blend=float(blend), shaft_map=s.shaft_map, sea_map=s.half_target2, dm0=d0, dm1=d1, sky_map=gk, sea_blend=float(sea_blend), live=float(live), branch=MZ.SEA, **light_up,
                  breath=.034 * ks * math.sin(2 * math.pi * t / 3.6) * (1.2 if variant == 1 else 1) * (variant < 2), daylight=float(daylight), lamp=float(lam), lamp_power=(1.7, 1.7, timeline.PHOTO_LAMP)[variant], pendulum=math.sin(math.pi * t), steam=float((1 - k['glass_cup']) * (ne != 'last')), small=1.2 / (sp * c.w),
                  breeze=1.6 if variant == 0 else 0., shaft_power=s.shafts, has_cat=float(ks) * (variant < 2), ear=(kux, kuy, cubic_coef, timeline.twitch(t, timeline.EAR_AT)), tail=(kyx, kyy, kyb, timeline.twitch(t, timeline.TAIL_AT, .55, 2.2)), cat=cat, clock=(sx, sy, sp * 16 / 9, 0.), tea=(cx, cy, cp * 16 / 9, 0.), ratio=ratio)
            if variant == 0 and daylight > .02 and s.dust:
                gz = soft_step(0, 1, daylight); r = np.array([1., .80, .54]) * s.dust * .85 * gz * gz; c.send(s.dust_prog, dict(near=y0, extent=(float(c.w), float(c.h)), paint_color=tuple(r), **light_up)); s.h.fb.use(); s.h.fb.viewport = (0, 0, c.w, c.h); c._mode('add_on'); c.ctx.enable(moderngl.PROGRAM_POINT_SIZE); s.dust_vao.render(moderngl.POINTS, DUST_COUNT); c.ctx.disable(moderngl.BLEND)
        else: s.h.erase(0, 0, 0, 1)
        c.last.apply_to(s.h, t, spill=.05, spread=.7, saturated=1.1, power=1.13, vignette=.42, grain=.018, exposure=s.exposure)
        s.captioner.draw_frame(t, max(daylight, .35 * float(lam) + .25, .25))          # handwriting last, over the finished image: keeps its edge from blowing out in the tone curve


if __name__ == '__main__': run_film(Film)
