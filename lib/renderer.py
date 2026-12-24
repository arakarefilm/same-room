"""Headless renderer: shader passes, bloom, tone mapping, text, video output.

A film file provides:
    `class Film:`
        `label, duration, fps` = 'my-film', 60.0, 60
        `def __init__(s, c)`: ...           # `c`: `Renderer`
        `def frame(s, t, dt)`: ...           # calls `c.last.apply_to`(...); the result is `c.screen_out`
    `if __name__ == '__main__': run_film(Film)`
Commands:  `film.py frame 12.5 40 --width 1920`      single frames
           `film.py stripe --count 24`             timecoded frame strip
           `film.py video --width 960 --fps 30`     draft or final render (partial with `--start`, `--last`)
"""
import os, sys, re, math, time, argparse, subprocess
import numpy as np, moderngl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from typeface import Typeface

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_ITEMS = '#version 430\nout vec2 uv;\nvoid main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p*2. - 1., 0., 1.); }\n'


# ---- reading from the GPU: when the GPU is far behind (a slow or shared machine) the driver could skip the read without an error, leaving memory garbage in the array.
# Each read is verified with sentinel bytes; if they are unchanged, the GPU is awaited and the read repeated.
_EB = {'f1': 1, 'u1': 1, 'i1': 1, 'nu1': 1, 'ni1': 1, 'f2': 2, 'u2': 2, 'i2': 2, 'nu2': 2, 'ni2': 2, 'f4': 4, 'u4': 4, 'i4': 4}


class _Fence:
    """Waits for the GPU to finish all submitted work. On a shared machine glFinish returns silently after ~10-16 s; the read that follows can return the old buffer contents (the previous frame). The fence passes only when the work is done."""
    f = None

    def _acquire(s):
        import ctypes as C
        if sys.platform.startswith('linux'):
            e = C.CDLL('libEGL.so.1').eglGetProcAddress; T = C.CFUNCTYPE
        else:
            e = C.WinDLL('opengl32').wglGetProcAddress; T = C.WINFUNCTYPE
        e.restype = C.c_void_p; e.argtypes = [C.c_char_p]; y = [e(x) for x in (b'glFenceSync', b'glClientWaitSync', b'glDeleteSync')]
        if not all(y):
            raise RuntimeError('NO FENCE FUNCTIONS')
        s.f = T(C.c_void_p, C.c_uint, C.c_uint)(y[0]), T(C.c_uint, C.c_void_p, C.c_uint, C.c_uint64)(y[1]), T(None, C.c_void_p)(y[2])

    def __call__(s, duration=900.):
        if s.f is None:
            s._acquire()
        place_fence, copper, erase = s.f; f = place_fence(0x9117, 0); t0 = time.time()                       # duration is counted in attempts, not wall clock: the process can be paused and resumed
        if not f:
            raise RuntimeError('COULD NOT PLACE FENCE')
        try:
            for k in range(int(duration) + 1):
                r = copper(f, 1, 1000000000)
                if r in (0x911A, 0x911C):
                    if time.time() - t0 > 6:                  # the GPU is shared with another process: during this time the driver may also skip draw commands, check the frames of that moment
                        print(f'LONG WAIT {time.time() - t0:.1f} s', flush=True)
                    return time.time() - t0
                if r != 0x911B or k == int(duration):
                    raise RuntimeError(f'GPU WAIT FAILED: {r:#x}, {time.time() - t0:.0f} s')
        finally:
            erase(f)


wait_for = _Fence()


def _robust(ctx, write_out, num_bytes):
    b = bytearray(num_bytes); n = os.urandom(16); near = sorted({max(0, (num_bytes - 16) * i // 8) for i in range(9)}) if num_bytes >= 512 else []
    for y in near:
        b[y:y + 16] = n
    t0, k = time.time(), 0
    while True:
        wait_for(); write_out(b); e = ctx.error
        if e == 'GL_NO_ERROR' and not any(b[y:y + 16] == n for y in near):
            if k:
                print(f'READING {k} retries, {time.time() - t0:.1f} s', flush=True)
            return b
        k += 1
        if k > 200:
            raise RuntimeError(f'GPU READ FAILED: {e}, {num_bytes} num_bytes, {k} trial')
        time.sleep(.25)


def _ensure_reads():
    if getattr(moderngl, '_robust', 0):
        return
    moderngl._robust = 1

    def fb(s, viewport=None, components=3, attachment=0, alignment=1, dtype='f1', clamp=False):
        v = viewport or (0, 0, *s.size); w, h = v[-2:]; sat = (w * components * _EB[dtype] + alignment - 1) // alignment * alignment
        return _robust(s.ctx, lambda b: s.read_into(b, viewport, components, attachment=attachment, alignment=alignment, dtype=dtype), sat * h)

    def make_texture(s, level=0, alignment=1):
        o = [max(1, x >> level) for x in s.size]; sat = (o[0] * s.components * _EB[s.dtype] + alignment - 1) // alignment * alignment
        return _robust(s.ctx, lambda b: s.read_into(b, level, alignment=alignment) if len(o) == 2 else s.read_into(b, alignment=alignment), sat * int(np.prod(o[1:])))
    moderngl.Framebuffer.read = fb; moderngl.Texture.read = make_texture
    moderngl.Texture3D.read = lambda s, alignment=1: make_texture(s, 0, alignment)


_ensure_reads()


class Target:
    def __init__(s, c, w, h, k=4, kind_id='f2', count=1, depth_of=False, sampling_filter='linear', repeats=False):
        s.w, s.h = w, h
        s.textures = [c.make_texture(w, h, k, kind_id, sampling_filter=sampling_filter, repeats=repeats) for _ in range(count)]
        s.depth_maps = c.ctx.depth_texture((w, h)) if depth_of else None
        s.fb = c.ctx.framebuffer(s.textures, s.depth_maps)
        s.d = s.textures[0]

    def erase(s, *paint_color):
        s.fb.clear(*(paint_color or (0, 0, 0, 0)))
        return s


class PingPong:
    """Two targets read and written in turn (for simulation and accumulation)."""
    def __init__(s, c, *a, **k):
        s.a, s.b = Target(c, *a, **k), Target(c, *a, **k)

    def flip(s):
        s.a, s.b = s.b, s.a


class Renderer:
    def __init__(s, w=1920, h=1080, paths=()):
        extra = {'backend': 'egl'} if sys.platform.startswith('linux') else {}
        s.ctx = moderngl.create_standalone_context(require=430, **extra)
        s.w, s.h = w, h
        s.scale_factor = h / 1080
        s.paths = [*paths, os.path.join(ROOT_DIR, 'glsl')]
        s._p, s._empty = {}, s.ctx.vertex_array
        s._vao, s._prog_units = {}, {}
        s.last = Finish(s)
        s.screen_out = Target(s, w, h, 4, 'f1')
        s.caption_set = CaptionSet(s)

    # --- source
    def _open(s, m, seen=None):
        seen = seen if seen is not None else set()

        def place_fence(x):
            label = x.group(1)
            if label in seen:
                return ''
            seen.add(label)
            for y in s.paths:
                f = os.path.join(y, label)
                if os.path.exists(f):
                    return s._open(open(f, encoding='utf-8').read(), seen)
            raise FileNotFoundError(label)
        return re.sub(r'^\s*#include\s+"([^"]+)"', place_fence, m, flags=re.M)

    def _code(s, m, extra=''):
        if m.endswith(('.frag', '.vert', '.comp', '.glsl')) and '\n' not in m:
            m = f'#include "{m}"'
        m = s._open(m)
        return m if m.lstrip().startswith('#version') else f'#version 430\n{extra}\n{m}'

    def prog(s, fs, vs=None, gs=None, extra='', **k):
        an = (fs, vs, gs, extra, str(k))
        if an not in s._p:
            s._p[an] = s.ctx.program(vertex_shader=s._code(vs, extra) if vs else ALL_ITEMS, fragment_shader=s._code(fs, extra) if fs else None,
                                     geometry_shader=s._code(gs, extra) if gs else None, **k)
        return s._p[an]

    def compute(s, cs, extra=''):
        if (cs, extra) not in s._p:
            s._p[(cs, extra)] = s.ctx.compute_shader(s._code(cs, extra))
        return s._p[(cs, extra)]

    def make_texture(s, w, h, k=4, kind_id='f2', data_dir=None, sampling_filter='linear', repeats=False, mip=False):
        d = s.ctx.texture((w, h), k, None if data_dir is None else np.ascontiguousarray(data_dir).tobytes(), dtype=kind_id)
        if sampling_filter == 'linear' and kind_id not in ('u4', 'i4', 'u2', 'i2', 'u1', 'i1'):
            d.filter = (moderngl.LINEAR, moderngl.LINEAR)
        else:
            d.filter = (moderngl.NEAREST, moderngl.NEAREST)
        d.repeat_x = d.repeat_y = repeats
        if mip:
            d.build_mipmaps(); d.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); d.anisotropy = 8
        return d

    def buffer_of(s, data_dir=None, num_bytes=None):
        return s.ctx.buffer(np.ascontiguousarray(data_dir).tobytes()) if data_dir is not None else s.ctx.buffer(reserve=num_bytes)

    def _units(s, p):
        """A permanent, separate unit for every sampler of the program. A sampler not supplied keeps its old unit; two types landing on the same unit silently invalidated the draw."""
        b = s._prog_units.get(p)
        if b is None:
            b = s._prog_units[p] = {}
            for label in p:
                u = p[label]; t = getattr(u, 'gl_type', 0)
                if isinstance(u, moderngl.Uniform) and (0x8B5D <= t <= 0x8B64 or t in (0x8DC0, 0x8DC1, 0x8DC2, 0x8DC3, 0x8DC4, 0x8DC5) or 0x8DC9 <= t <= 0x8DD8 or 0x9108 <= t <= 0x910D) and u.array_length == 1:
                    b[label] = len(b); u.value = b[label]
        return b

    def send(s, p, uni):
        thickness = s._units(p); unit_vec = len(thickness)
        for label, v in uni.items():
            u = p.get(label, None)
            if isinstance(v, Target):
                v = v.d
            if isinstance(v, (moderngl.Texture, moderngl.Texture3D, moderngl.TextureArray, moderngl.TextureCube)):
                if u is None:
                    continue
                if label in thickness:
                    v.use(thickness[label]); continue
                v.use(unit_vec); u.value = unit_vec; unit_vec += 1
            elif u is not None:
                if isinstance(v, np.ndarray):
                    u.write(v.astype('i4' if v.dtype.kind in 'iu' else 'f4').tobytes())
                else:
                    u.value = v

    def draw_pass(s, p, target, tile=1, blending=None, **uni):
        """Full screen pass. `tile`>1: the work is split into tiles so the display driver does not time out."""
        if isinstance(p, str):
            p = s.prog(p)
        fb = target.fb if isinstance(target, Target) else target
        s.send(p, uni); fb.use()
        fb.viewport = (0, 0, *fb.size)
        if p not in s._vao:
            s._vao[p] = s.ctx.vertex_array(p, [])
        s._mode(blending)
        if tile == 1:
            s._vao[p].render(moderngl.TRIANGLES, 3)
        else:
            w, h = fb.size
            for j in range(tile):
                for i in range(tile):
                    x0, y0 = w * i // tile, h * j // tile
                    fb.scissor = (x0, y0, w * (i + 1) // tile - x0, h * (j + 1) // tile - y0)
                    s._vao[p].render(moderngl.TRIANGLES, 3); wait_for()
            fb.scissor = None
        s.ctx.disable(moderngl.BLEND)

    def _mode(s, k):
        if k is None:
            s.ctx.disable(moderngl.BLEND); return
        s.ctx.enable(moderngl.BLEND)
        s.ctx.blend_func = {'add_on': (moderngl.ONE, moderngl.ONE), 'transparent_mat': (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA),
                            'on': (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)}[k]

    def operate(s, p, x, y=1, z=1, picture=None, **uni):
        """Compute shader. `picture`: `{unit_vec: make_texture}`"""
        s.send(p, uni)
        for b, d in (picture or {}).items():
            d.bind_to_image(b, read=True, write=True)
        p.run(x, y, z)
        s.ctx.memory_barrier(); s._work = getattr(s, '_work', 0) + 1
        if s._work % 8 == 0:                       # keeps thousands of jobs from piling up on the GPU during a long warm-up: on a slow card some were dropped and the read timed out
            wait_for()

    def read_frame(s):
        """Reads the output. A single-use signature is stamped at the bottom of the frame on the GPU; if missing from the data read, the frame is stale and is read again."""
        w, h = s.w, s.h; n = w * h * 3
        if not hasattr(s, '_signature'):
            s._signature = Target(s, w, h + 4, 4, 'f1')
        for k in range(60):
            r = os.urandom(3); s.ctx.copy_framebuffer(s._signature.fb, s.screen_out.fb); s._signature.fb.clear(*(x / 255 for x in r), 1., viewport=(0, h, w, 4)); b = s._signature.fb.read(components=3, alignment=1)
            if b[n:] == r * (w * 4):
                if k:
                    print(f'STALE FRAME, {k} retries', flush=True)
                return b[:n]
            time.sleep(.5)
        raise RuntimeError('COULD NOT READ FRAME: signature not found')

    def read_at(s, target=None):
        if target is None:
            return np.frombuffer(s.read_frame(), np.uint8).reshape(s.h, s.w, 3)
        fb = target.fb
        return np.frombuffer(fb.read(components=3, alignment=1), np.uint8).reshape(fb.size[1], fb.size[0], 3)


DOWNWARD = '''in vec2 uv; out vec4 o; uniform sampler2D k; uniform int first;
float lu(vec3 c){ return dot(c, vec3(.2126,.7152,.0722)); }
vec3 al(vec2 d){ vec3 c = max(textureLod(k, uv + d/vec2(textureSize(k,0)), 0.).rgb, 0.); return any(isnan(c)) || any(isinf(c)) ? vec3(0.) : min(c, vec3(4e3)); }
void main(){
  vec3 a=al(vec2(-2,2)),b=al(vec2(0,2)),c=al(vec2(2,2)),d=al(vec2(-2,0)),e=al(vec2(0)),f=al(vec2(2,0)),g=al(vec2(-2,-2)),h=al(vec2(0,-2)),i=al(vec2(2,-2));
  vec3 j=al(vec2(-1,1)),l=al(vec2(1,1)),m=al(vec2(-1,-1)),n=al(vec2(1,-1));
  if(first==1){ // firefly suppression
    vec3 G[5] = vec3[5]((a+b+d+e)*.25,(b+c+e+f)*.25,(d+e+g+h)*.25,(e+f+h+i)*.25,(j+l+m+n)*.25); float w[5] = float[5](.125,.125,.125,.125,.5);
    vec3 s=vec3(0.); float t=0.; for(int q=0;q<5;q++){ float z=w[q]/(1.+lu(G[q])*.25); s+=G[q]*z; t+=z; } o=vec4(s/t,1.); return; }
  o = vec4(e*.125+(a+c+g+i)*.03125+(b+d+f+h)*.0625+(j+l+m+n)*.125, 1.); }'''
UPWARD = '''in vec2 uv; out vec4 o; uniform sampler2D k; uniform sampler2D lower; uniform float spread;
void main(){ vec2 e = 1./vec2(textureSize(lower,0)); vec3 s = vec3(0.);
  for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){ float w = (x==0?2.:1.)*(y==0?2.:1.)/16.; s += w*textureLod(lower, uv + vec2(x,y)*e, 0.).rgb; }
  o = vec4(mix(textureLod(k, uv, 0.).rgb, s, spread), 1.); }'''
FINISH = '''#include "common.glsl"
in vec2 uv; out vec4 o;
uniform sampler2D hdr, glow; uniform float exposure, spill, saturated, power, vignette, grain, drift, t, fading, black_level; uniform vec3 paint_color, shadows; uniform int tone; uniform vec2 resolution_of;
void main(){
  vec2 q = vec2(uv.x, 1. - uv.y);              // output is read top to bottom
  vec2 d = q - .5; vec3 c;
  if(drift > 0.){ float r2 = dot(d, d); c = vec3(texture(hdr, .5 + d*(1. + drift*r2)).r, texture(hdr, q).g, texture(hdr, .5 + d*(1. - drift*r2)).b); }
  else c = texture(hdr, q).rgb;
  c = max(c, 0.); c = mix(c, textureLod(glow, q, 0.).rgb, spill);
  c *= exposure*paint_color; float v = dot(d*vec2(resolution_of.x/resolution_of.y, 1.)*.9, d*vec2(resolution_of.x/resolution_of.y, 1.)*.9); c *= 1./pow(1. + vignette*v, 2.);
  c = tone == 0 ? agx(c, saturated, power) : (tone == 1 ? aces(c) : sat(c));
  if(tone != 0){ float l = light_up(c); c = l + saturated*(c - l); c = pow(max(c, 0.), vec3(power)); }
  c = max(c - black_level, 0.)/(1. - black_level) + shadows*(1. - sat(light_up(c)*4.));
  c = srgb(sat(c))*fading;
  ivec3 s = ivec3(gl_FragCoord.xy, int(t*977.)); vec3 r = h33(s), r2 = h33(s + 91);
  float g = (r.x + r.y + r.z + r2.x - 2.)*.5, L = light_up(c);       // approximate bell curve
  c += g*grain*(.35 + 1.1*sqrt(sat(L))*(1. - .55*L)) ;
  c += (r2 + r - 1.)/255.;                                        // triangular dither against banding
  o = vec4(sat(c), 1.); }'''


class Finish:
    """Prepares the HDR image for the screen."""
    FRONT = dict(exposure=1., spill=.06, spread=.72, saturated=1.08, power=1.05, vignette=.25, grain=.022, drift=.0, paint_color=(1., 1., 1.), shadows=(0., 0., 0.),
              tone='agx', fading=1., black_level=0.)

    def __init__(s, c, coat=7):
        s.c, s.coat, s.chain_list = c, coat, []
        w, h = c.w, c.h
        for _ in range(coat):
            w, h = max(w // 2, 2), max(h // 2, 2)
            s.chain_list.append((w, h))
        s.down_targets = [Target(c, *b) for b in s.chain_list]
        s.outputs_t = [Target(c, *b) for b in s.chain_list[:-1]]
        for x in s.down_targets + s.outputs_t:
            x.d.repeat_x = x.d.repeat_y = False

    def glow_over(s, hdr, spread=.72):
        c, k = s.c, hdr
        for i, x in enumerate(s.down_targets):
            c.draw_pass(DOWNWARD, x, k=k, first=int(i == 0)); k = x
        lower = s.down_targets[-1]
        for i in range(s.coat - 2, -1, -1):
            c.draw_pass(UPWARD, s.outputs_t[i], k=s.down_targets[i], lower=lower, spread=spread); lower = s.outputs_t[i]
        return s.outputs_t[0]

    def apply_to(s, hdr, t=0., target=None, **a):
        a = {**s.FRONT, **a}
        b = s.glow_over(hdr, a.pop('spread')) if a['spill'] > 0 else s.outputs_t[0]
        a['tone'] = {'agx': 0, 'aces': 1, 'flat': 2}[a['tone']]
        s.c.draw_pass(FINISH, target or s.c.screen_out, hdr=hdr, glow=b, t=float(t), resolution_of=(float(s.c.w), float(s.c.h)), **a)
        return target or s.c.screen_out


CAPTION_VS = '''uniform vec4 box_shape; out vec2 q; void main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); q = p; vec2 k = box_shape.xy + p*box_shape.zw; gl_Position = vec4(k.x*2. - 1., FLIP_Y(k.y*2. - 1.), 0., 1.); }'''
CAPTION_FS = '''in vec2 q; out vec4 o; uniform sampler2D m; uniform float fade_in, fade_end, fringe; uniform vec4 paint_color;
void main(){ vec2 a = texture(m, q).rg; float s = a.g;
  float g = smoothstep(0., 1., (fade_in*(1. + fringe) - s*1.)/fringe); float k = 1. - smoothstep(0., 1., (fade_end*(1. + fringe) - s)/fringe);
  o = paint_color*(a.r*g*k); }'''


class CaptionSet:
    """Timed screen text. Letters appear softly from left to right. Sizes are relative to 1080p."""
    def __init__(s, c):
        s.c, s.entries, s.kit_set, s.cache = c, [], {}, {}

    def add_on(s, t0, t1, text, extent=52, x=.5, y=.84, align='middle', thick=50, spacing_of=.015, paint_color=(1., 1., 1.), fade_start=1.1, out=.8,
             fringe=.9, row=1.5, aligned_digits=False):
        for i, m in enumerate(text.split('\n')):
            s.entries.append(dict(t0=t0 + i * .35, t1=t1, m=m, extent=extent, x=x, y=y + i * row * extent / 1080, align=align, thick=thick, spacing_of=spacing_of,
                                paint_color=paint_color, fade_start=fade_start, out=out, fringe=fringe, aligned_digits=aligned_digits))
        return s

    def mask(s, e):
        an = (e['m'], e['extent'], e['thick'], e['spacing_of'], e['aligned_digits'])
        if an not in s.cache:
            y = s.kit_set.setdefault(e['thick'], Typeface(e['thick']))
            m, h = y.mask(e['m'], extent=e['extent'] * s.c.scale_factor, spacing_of=e['spacing_of'], aligned_digits=e['aligned_digits'])
            s.cache[an] = (s.c.make_texture(m.shape[1], m.shape[0], 2, 'f2', np.stack([m, h], -1).astype('f2')), m.shape, y.base)
            if len(s.cache) > 400:
                s.cache.pop(next(iter(s.cache)))[0].release()
        return s.cache[an]

    def draw_frame(s, t, target, intensity=1., flip=False, variant='add_on'):
        """`variant` `'add_on'`: as light into the HDR target; `'on'`: over the final image. `flip`: if the target is top to bottom."""
        c = s.c
        for e in s.entries:
            if not (e['t0'] <= t < e['t1']):
                continue
            s.single(e, target, intensity, min((t - e['t0']) / e['fade_start'], 1.), max((t - e['t1'] + e['out']) / e['out'], 0.), flip, variant)

    def single(s, e, target, intensity=1., fade_in=1., fade_end=0., flip=False, variant='add_on'):
        c = s.c
        d, (h, w), base = s.mask(e)
        px = e['x'] * c.w - {'middle': w / 2, 'left': 0.35 * e['extent'] * c.scale_factor, 'right': w - .35 * e['extent'] * c.scale_factor}[e['align']]
        py = e['y'] * c.h - base
        p = c.prog(CAPTION_FS, CAPTION_VS.replace('FLIP_Y', '' if flip else '-'))
        r = [k * intensity for k in e['paint_color']]
        c.send(p, dict(m=d, box_shape=(round(px) / c.w, round(py) / c.h, w / c.w, h / c.h), fade_in=float(fade_in), fade_end=float(fade_end), fringe=e['fringe'], paint_color=(*r, 1.)))
        fb = target.fb if isinstance(target, Target) else target
        fb.use(); fb.viewport = (0, 0, *fb.size); c._mode(variant)
        if p not in c._vao:
            c._vao[p] = c.ctx.vertex_array(p, [])
        c._vao[p].render(moderngl.TRIANGLE_STRIP, 4)
        c.ctx.disable(moderngl.BLEND)


class Recorder:
    def __init__(s, pathway, w, h, fps, crf=16, speed='medium', sound=None, audio_start=0., encoder='x264'):
        k = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-']
        if sound:
            k += ['-ss', str(audio_start), '-i', sound, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '320k', '-shortest']
        k += ['-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
        k += (['-c:v', 'libx264', '-preset', speed, '-crf', str(crf), '-x264-params', 'aq-mode=3:aq-strength=0.9:deblock=-1,-1'] if encoder == 'x264' else
              ['-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr', '-multipass', 'fullres', '-cq', str(crf), '-b:v', '0', '-spatial-aq', '1', '-temporal-aq', '1', '-aq-strength', '8', '-rc-lookahead', '32', '-bf', '3', '-b_ref_mode', 'middle', '-profile:v', 'high'])
        upper = os.environ.get('MAX_BITRATE')                # e.g. 60M: keeps sand and grain from bloating the file
        if upper:
            k += ['-maxrate', upper, '-bufsize', f'{int(upper[:-1]) * 2}{upper[-1]}']
        s.p = subprocess.Popen(k + ['-movflags', '+faststart', pathway], stdin=subprocess.PIPE)

    def write_out(s, a):
        s.p.stdin.write(a.tobytes() if isinstance(a, np.ndarray) else a)

    def seal(s):
        s.p.stdin.close(); r = s.p.wait()
        if r:
            raise RuntimeError(f'ffmpeg {r}')


def stamp_text(im, text, extent=26):
    """Stamps a timecode on the preview strip."""
    m, _ = stamp_text.y.mask(text, extent=extent, margin=5)
    h, w = m.shape; b = im[-h:, :w].astype(np.float32)
    im[-h:, :w] = (b * .35 * (1 - m[..., None]) + 255 * m[..., None]).astype(np.uint8)
    return im


stamp_text.y = Typeface(80)


def run_film(Film, argv=None):
    import cv2
    a = argparse.ArgumentParser()
    a.add_argument('command', choices=['frame', 'stripe', 'video']); a.add_argument('t', nargs='*', type=float)
    a.add_argument('--width', type=int); a.add_argument('--fps', type=float); a.add_argument('--start', type=float, default=0); a.add_argument('--last', type=float)
    a.add_argument('--count', type=int, default=24); a.add_argument('--columns', type=int, default=4); a.add_argument('--out'); a.add_argument('--crf', type=float, default=16)
    a.add_argument('--speed', default='medium'); a.add_argument('--sound'); a.add_argument('--encoder', default='x264'); a.add_argument('--adjust', action='append', default=[])
    a = a.parse_args(argv)
    width = a.width or {'frame': 1920, 'stripe': 640, 'video': 960}[a.command]
    extent = int(round(width * 9 / 16 / 2)) * 2
    c = Renderer(width, extent, [os.path.dirname(os.path.abspath(sys.argv[0]))])
    f = Film(c, **{k: float(v) for k, v in (x.split('=') for x in a.adjust)})
    fps = a.fps or f.fps
    last = min(a.last or f.duration, f.duration)
    if a.command == 'video':
        pathway = a.out or f'{f.label}-{width}.mp4'
        k = Recorder(pathway, width, extent, fps, a.crf, a.speed, a.sound, a.start, a.encoder)
        i0, i1 = int(round(a.start * fps)), int(round(last * fps)); t0 = time.time(); last_report = t0
        for i in range(i0, i1):
            f.frame(i / fps, 1 / fps); k.write_out(c.read_frame())
            if time.time() - last_report > 20:
                last_report = time.time(); h = (i - i0 + 1) / (last_report - t0); print(f'{i / fps:7.2f} s  {h:.1f} frames/s  remaining {(i1 - i) / h / 60:.1f} min', flush=True)
        k.seal(); print(f'{pathway}  {i1 - i0} frame  {time.time() - t0:.0f} s', flush=True); return
    ts = a.t if a.command == 'frame' else list(np.linspace(a.start, last, a.count, endpoint=False) + (last - a.start) / a.count / 2)
    frame_list = []
    for t in ts:
        t0 = time.time(); f.frame(t, 1 / fps); im = c.read_at().copy(); ms = (time.time() - t0) * 1000
        if a.command == 'frame':
            pathway = f'{a.out or f.label}-{t:06.2f}.png'; cv2.imwrite(pathway, im[..., ::-1]); print(pathway, f'{ms:.0f} ms', flush=True)
        else:
            frame_list.append(stamp_text(im, f'{int(t // 60)}:{t % 60:04.1f}', max(18, width // 24)))
    if a.command == 'stripe':
        while len(frame_list) % a.columns:
            frame_list.append(np.zeros_like(frame_list[0]))
        s = np.concatenate([np.concatenate(frame_list[i:i + a.columns], 1) for i in range(0, len(frame_list), a.columns)])
        pathway = a.out or f'{f.label}-stripe.jpg'; cv2.imwrite(pathway, s[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print(pathway, s.shape)
