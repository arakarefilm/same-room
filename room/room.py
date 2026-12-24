"""SAME ROOM: the room is built and its light computed here. No ready models, textures or light maps.
Objects are in separate files: `walls`, `furniture`, `armchair`, `cat`, `rug`, `photo` (material and mesh helpers `kit.py`, wood `wood.py`).

  `blender -b -P room.py -- --start 0 --last 92 --width 1920 --samples 256 --passes day sun near --out frame --piece 0/3`    keyframes
  `blender -b -P room.py -- --t 0 --region armchair --only_one armchair --width 960 --samples 48 --png look.png`                   quick preview

Existing frames are skipped; an interrupted job resumes with the same command (`--redo` redraws from scratch). `--only_one` builds only the named objects.
"""
import bpy, sys, os, math, time, argparse, importlib
import numpy as np
from math import pi, sin, cos, radians
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import timeline, landscape as MZ
from kit import *

FOCUS = 4.35
_cat = CHAIR['R'] @ np.array([0, -.075, .52]) + CHAIR['near']
REGIONS = {                       # name: (point looked at, zoom, focus distance). The camera is always in the same place; only the framing narrows.
    'whole': (None, 1., FOCUS), 'cat': (_cat + [0, 0, .03], 3.6, 4.12), 'armchair': ((-1.42, -1.25, .55), 2.7, 4.0), 'weave_mat': ((-1.78, -1.45, .55), 7., 3.8), 'rug': ((.12, -1.5, .02), 2.0, 3.7),
    'rug2': ((-.75, -2.0, .02), 5., 3.2), 'console_table': ((1.25, -.35, .45), 2.6, 4.8), 'radio': ((.95, -.25, .72), 7., 4.85), 'window_frame': ((1.25, 0, 1.45), 2.3, 5.1), 'curtain': ((.55, 0, 1.2), 4., 5.1),
    'picture_frame': ((-1.62, 0, 1.68), 3.7, 5.18), 'clock': ((-.42, 0, 1.72), 5., 5.1), 'side_table': ((-.42, -1.6, .42), 3.2, 3.6), 'glass_cup': ((-.40, -1.63, .55), 11., 3.55), 'slipper': ((-.9, -2.0, .03), 6., 3.15),
    'herb': ((2.33, -.6, .75), 3.4, 4.6), 'lamp': ((-2.36, -.52, 1.45), 4.4, 4.7), 'basket': ((1.75, -1.25, .12), 4.5, 3.95), 'photo': ((1.215, -.27, .688), 14.4, 4.93)}


# ---------------------------------------------------------------- scene, light, output
def lights_setup(passes, lamp_pos):
    sc = bpy.context.scene; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[1].default_value = 0.
    def light_up(label, kind_id, power, paint_color, near=(0, 0, 0), direction=None, **k):
        l = bpy.data.lights.new(label, kind_id); l.energy = power; l.color = paint_color
        for a, v in k.items(): setattr(l, a, v)
        o = bpy.data.objects.new(label, l); sc.collection.objects.link(o); o.location = near
        if direction is not None: from mathutils import Vector; o.rotation_euler = Vector(direction).to_track_quat('-Z', 'Y').to_euler()
        o.visible_camera = False; return o
    if 'sun' in passes: light_up('sun', 'SUN', 21., (1., .8, .56), direction=SUN, angle=radians(.75))
    if 'sky' in passes:
        light_up('sky1', 'AREA', 150., (.72, .86, 1.), (LEFT_X - .06, -2.95, 1.68), (1, .12, -.18), shape='RECTANGLE', size=1.45, size_y=2.6)
        light_up('sky2', 'AREA', 62., (.74, .87, 1.), (1.25, .36, 1.62), (0, -1, -.12), shape='RECTANGLE', size=1.5, size_y=1.2)
        light_up('hallway', 'AREA', 9., (1., .9, .78), (.6, -6.2, 2.2), (0, 1, -.25), shape='RECTANGLE', size=2.4, size_y=1.2)
    if 'lamp' in passes: light_up('bulb', 'POINT', 34., (1., .62, .3), lamp_pos, shadow_soft_size=.045)


def camera_setup(region='whole'):
    c = bpy.data.cameras.new('k'); o = bpy.data.objects.new('k', c); bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera = o
    o.location = CAMERA['near']; o.rotation_euler = (pi / 2, 0, 0); c.sensor_width = 36; target, f, focus = REGIONS[region]; c.lens = CAMERA['mm'] * f
    if target is None: c.shift_y = sum(CAMERA['slope']) / 2 * CAMERA['mm'] / 36
    else: h = np.asarray(target, float) - np.array(CAMERA['near']); c.shift_x = h[0] / h[1] * c.lens / 36; c.shift_y = h[2] / h[1] * c.lens / 36
    c.dof.use_dof = True; c.dof.focus_distance = focus; c.dof.aperture_fstop = 1.7 * f; c.clip_start = .05
    if region == 'photo': c.dof.aperture_fstop = 1.7 * f * .55        # in a crop close to the photo the background blurs more
    return c


def clear_scene():
    for d in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.hair_curves, bpy.data.lights, bpy.data.cameras, bpy.data.worlds):
        for x in list(d): d.remove(x)


THINGS = [('walls', 'room'), ('walls', 'curtain'), ('walls', 'picture_frames'), ('walls', 'clock'), ('walls', 'lamp'), ('walls', 'foreground'), ('furniture', 'parquet'), ('furniture', 'side_table'), ('furniture', 'console_table'), ('furniture', 'herb'), ('furniture', 'living'),
        ('rug', 'rug'), ('armchair', 'armchair'), ('armchair', 'blanket'), ('cat', 'cat'), ('photo', 'photo'), ('basket', 'basket')]


def build(t, only_one=None):
    """Builds the room as it is at time t. `only_one`: file or object names (`walls`, `armchair`, `cat` ...)."""
    p = timeline.everything(t); p['t'] = t; clear_scene(); duration = []; ly = np.array([-2.36, -.52, float(mix(1.5, 1.3, p['lamp'])) + .11])
    for file_path, label in THINGS:
        if only_one and file_path not in only_one and label not in only_one: continue
        if not os.path.exists(os.path.join(D, file_path + '.py')): continue
        t0 = time.time(); getattr(importlib.import_module(file_path), label)(p); duration.append(f'{label} {time.time() - t0:.1f}')
    print('  setup:', ' '.join(duration), flush=True); return p, ly


DEVICE = 'optix'
def configure(width, extent, samples):
    s = bpy.context.scene; s.render.engine = 'CYCLES'; c = s.cycles
    if DEVICE != 'cpu':
        pr = bpy.context.preferences.addons['cycles'].preferences; cards = []
        for kind_id in {'optix': ('OPTIX', 'CUDA'), 'auto': ('OPTIX', 'CUDA', 'METAL')}.get(DEVICE, (DEVICE.upper(),)):        # a cloud container may lack the OptiX library; then CUDA
            try: pr.compute_device_type = kind_id
            except TypeError: continue
            pr.get_devices(); cards = [d for d in pr.devices if d.type == kind_id]
            if cards: break
        if not cards: print('Error: no GPU found; for CPU use --device cpu', flush=True); os._exit(3)
        c.device = 'GPU'
        for d in pr.devices: d.use = d.type == kind_id
        if not configure.__dict__.get('de'): configure.de = 1; print(f'Render device: {kind_id}, {", ".join(d.name for d in cards)}', flush=True)
    else: c.device = 'CPU'; s.render.threads_mode = 'FIXED'; s.render.threads = int(os.environ.get('KERNEL', 14))        # when the GPU is busy
    c.samples = samples; c.use_adaptive_sampling = False; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = DEVICE != 'cpu'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'; c.seed = 3; c.use_animated_seed = False
    c.max_bounces = 10; c.diffuse_bounces = 6; c.glossy_bounces = 4; c.transmission_bounces = 8; c.transparent_max_bounces = 16; c.sample_clamp_indirect = 6.; c.caustics_reflective = False; c.caustics_refractive = False; c.blur_glossy = 1.; c.use_light_tree = True; c.pixel_filter_type = 'BLACKMAN_HARRIS'; c.filter_width = 1.4
    r = s.render; r.resolution_x, r.resolution_y, r.resolution_percentage = width, extent, 100; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.exr_codec = 'ZIP'; r.image_settings.color_mode = 'RGB'; r.use_persistent_data = False; s.view_settings.view_transform = 'Standard'; s.frame_set(1)


def pull(pathway):
    """Renders the scene, returns linear light values (h, w, 3)."""
    draw_pass = os.path.splitext(pathway)[0] + f'.{os.getpid()}.exr'; bpy.context.scene.render.filepath = draw_pass; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(draw_pass); w, h = im.size
    a = np.empty(w * h * im.channels, 'f4'); im.pixels.foreach_get(a); bpy.data.images.remove(im); os.remove(draw_pass); return a.reshape(h, w, -1)[::-1, :, :3]


def write_out(pathway, a, kind_id='f2'):
    g = pathway[:-4] + '.write_out.npy'; np.save(g, a.astype(kind_id)); os.replace(g, pathway)


def agx(c, exposure=1.05, saturation=1.1, power=1.13):
    """Same tone curve as `film.py`: makes the preview resemble the real look."""
    G = np.array([[.842479, .0784336, .0792237], [.0423283, .8784686, .0791661], [.0423757, .0784336, .879143]]); v = np.clip(np.log2(np.maximum((np.maximum(c, 0) * exposure) @ G.T, 1e-10)), -12.47393, 4.026069); v = (v + 12.47393) / 16.5; x2 = v * v; x4 = x2 * x2
    v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + .4298 * x2 + .1191 * v - .00232; v = np.maximum(v, 0) ** power; l = v @ [.2126, .7152, .0722]; v = l[..., None] + saturation * (v - l[..., None]); return np.clip(v @ np.linalg.inv(G).T, 0, 1)


def png(pathway, a):
    h, w = a.shape[:2]; im = bpy.data.images.new('screen_out', w, h); im.colorspace_settings.name = 'Non-Color'; im.pixels.foreach_set(np.dstack([a[::-1], np.ones((h, w))]).astype('f4').ravel()); im.filepath_raw = os.path.abspath(pathway); im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)


def remove_lights():
    for l in list(bpy.data.lights): bpy.data.lights.remove(l)


def ready_img(pathway, width):
    """Does the frame exist at the requested width? Keeps small draft frames out of the large render."""
    try: return np.load(pathway, mmap_mode='r').shape[1] == width
    except Exception: return False


def coarse_to_fine(ts):
    """Ends and sparse moments first, then the ones between: even if the job stops halfway, the frames at hand cover the film from start to end."""
    s, n, label = [], len(ts), 1
    while label < n: label *= 2
    while label >= 1: s += [i for i in [*range(0, n, label), n - 1] if i not in s]; label //= 2
    return [ts[i] for i in dict.fromkeys(s)]


# pass: (region, lights, sample multiplier). `day`: all daylight · `sun`: direct sun only (leaf shadow is multiplied with this in `film.py`) · `lamp`: lamp only · `night`: only skylight from the windows · `near`: room position of every pixel
PASSES = {'day': ('whole', ('sun', 'sky'), 1), 'sun': ('whole', ('sun',), .25), 'lamp': ('whole', ('lamp',), 2), 'night': ('whole', ('sky',), 1), 'near': ('whole', (), 0), 'cat': ('cat', ('sun', 'sky'), 2), 'catsun': ('cat', ('sun',), .5), 'catnear': ('cat', (), 0),
         'photo': ('photo', ('sky',), 1.5), 'photolamp': ('photo', ('lamp',), 1.5)}


def setup_pass(g, width, extent, samples, ly, region=None):
    """With the scene ready, sets up the camera, light and settings of a pass."""
    b, glow_k, c_ = PASSES[g]; remove_lights(); configure(width, extent, max(int(samples * c_), 24)); camera_setup(region or b); lights_setup(glow_k, ly); s = bpy.context.scene; c = s.cycles; mz = bpy.data.objects.get('landscape')
    if mz: mz.hide_render = g in ('sun', 'catsun', 'lamp')
    if g in ('sun', 'catsun'): c.max_bounces = 0
    if g in ('near', 'catnear'):
        m = M('near'); e = m.d('Emission', {'Color': m.near()}); m.t.links.new(e.outputs[0], m.o.inputs[0]); s.view_layers[0].material_override = m.m; c.samples = 1; c.use_denoising = False
        s.render.image_settings.color_depth = '32'; s.camera.data.dof.use_dof = False; c.pixel_filter_type = 'BOX'; c.filter_width = .01


def main():
    global DEVICE
    a = argparse.ArgumentParser(); a.add_argument('--t', nargs='+', type=float); a.add_argument('--start', type=float, default=0.); a.add_argument('--last', type=float, default=0.); a.add_argument('--stride', type=float, default=1.); a.add_argument('--redo', action='store_true')
    a.add_argument('--width', type=int, default=960); a.add_argument('--samples', type=int, default=96); a.add_argument('--passes', nargs='+', default=['day', 'sun']); a.add_argument('--out', default='frame'); a.add_argument('--fur', type=float, default=1., help='hair count multiplier'); a.add_argument('--device', default='auto'); a.add_argument('--piece', default='0/1', help='i/n: the i-th of n processes of the job')
    a.add_argument('--png', help='quick preview: passes the result through the tone curve and writes it to this file'); a.add_argument('--region', choices=list(REGIONS)); a.add_argument('--only_one', nargs='+'); a.add_argument('--ratio', type=float, default=9 / 16); a.add_argument('--exposure', type=float, default=1.05)
    a = a.parse_args(sys.argv[sys.argv.index('--') + 1:]); DEVICE = a.device; import kit; kit.FUR = a.fur; extent = int(round(a.width * a.ratio)); s = bpy.context.scene
    if a.png:                       # multiple moments or passes are stacked vertically, not side by side
        L = []; g = [x for x in a.passes if x != 'sun'] or ['day']
        for t in a.t or [0.]:
            t0 = time.time(); _, ly = build(t, a.only_one); tk = time.time() - t0
            for q in g: t1 = time.time(); setup_pass(q, a.width, extent, a.samples, ly, a.region); L.append(agx(pull(os.path.abspath(a.png)).astype(float), a.exposure)); s.view_layers[0].material_override = None; print(f'PREVIEW t={t} {q} build {tk:.1f} s, render {time.time() - t1:.1f} s', flush=True)
        png(a.png, np.concatenate(L)); return
    drawn_out = os.path.abspath(os.path.join(D, a.out)); os.makedirs(drawn_out, exist_ok=True); ts = a.t if a.t is not None else coarse_to_fine([round(a.start + i * a.stride, 3) for i in range(int(round((a.last - a.start) / a.stride)) + 1)]); pi_, pn = map(int, a.piece.split('/'))
    for t in ts[pi_::pn]:
        draw_pass = [g for g in a.passes if (a.t is not None or g != 'near' or t % 4 < 1e-6) and (a.redo or not ready_img(os.path.join(drawn_out, f'{g}_{t:06.2f}.npy'), a.width))]      # a position pass every 4 s is enough
        if not draw_pass: continue
        t0 = time.time(); _, ly = build(t, a.only_one); tk = time.time() - t0
        for g in draw_pass:
            t1 = time.time(); setup_pass(g, a.width, extent, a.samples, ly); pathway = os.path.join(drawn_out, f'{g}_{t:06.2f}.npy'); write_out(pathway, pull(pathway), 'f4' if 'near' in g else 'f2'); s.view_layers[0].material_override = None
            if g == 'day': write_out(os.path.join(drawn_out, f'sea_{t:06.2f}.npy'), MZ.mask())      # `film.py` puts the live sea here
            if g == 'day' and t >= timeline.CHANGES_END: write_out(os.path.join(drawn_out, f'sky_{t:06.2f}.npy'), MZ.sky_mask())      # where the stars will show at night
            print(f'FRAME {g} t={t} build {tk:.1f} s, render {time.time() - t1:.1f} s', flush=True)


if __name__ == '__main__': main()
