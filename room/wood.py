"""SAME ROOM: wood material. All wooden objects use it.

A board is built like a slice cutting through the annual rings of a trunk: the distance to the axis (lateral distance
combined with cut depth) drifts slowly along the grain. As the cut approaches and leaves the axis, the rings become a
cathedral pattern; far from the axis they become straight grain."""
from kit import *
from kit import _sm, _ellipsoid, _capsule

RING = .0068      # annual ring spacing (m)
TORSO = .23        # spacing between neighboring "trunks" (m); folded with a sine, so no seam shows

def wood(label, bright, dark, rough=.42, scaled=1., coat=.0, pores=.35, roughness_noise=None, dirty=.25, wear=()):
    """Wood: u runs along the grain (meters). `wear`: (x, y, radius) spots dulled by feet on the floor."""
    s = M(label); uvn = s.d('SeparateXYZ', {'Vector': s.uv()})
    bright, dark = np.asarray(bright, float), np.asarray(dark, float)
    add_on = lambda a, b: s.mat('ADD', a, b); multiply = lambda a, b: s.mat('MULTIPLY', a, b)
    U = multiply(uvn.outputs[0], scaled ** .6); V = multiply(uvn.outputs[1], scaled)

    def noise_tex(fu, fv, shift, det=2.):
        """Noise with separate frequencies in u and v, zero mean."""
        x = s.d('CombineXYZ', {'X': multiply(U, fu), 'Y': multiply(V, fv), 'Z': shift}).outputs[0]
        return s.mat('SUBTRACT', s.noise_at(x, 1., det, .55), .5)

    tone = s.roughness_noise(roughness_noise).outputs['Fac'] if roughness_noise else 0.
    # ---- three-dimensional ring field
    a = add_on(V, multiply(noise_tex(.9, .8, 3.1), .14))
    a = multiply(s.mat('SINE', multiply(a, pi / TORSO)), TORSO / pi)
    d = s.mat('MULTIPLY_ADD', noise_tex(1.9, 2.2, 7.7, 1.), .15, .028)
    d = add_on(d, multiply(noise_tex(.6, .3, 11.3, 0.), .09)); d = add_on(d, multiply(tone, .012))
    if roughness_noise: d = add_on(d, .055)                                          # parquet: cut far from the axis, calmer grain
    r = s.mat('SQRT', add_on(multiply(a, a), multiply(d, d)))
    r = add_on(r, multiply(noise_tex(5., 24., 1.9), .011)); r = add_on(r, multiply(noise_tex(24., 170., 5.3), .0022))
    t = multiply(r, 1 / RING)
    t = add_on(t, multiply(s.mat('SINE', multiply(t, 1.9)), .22)); t = add_on(t, multiply(s.mat('SINE', s.mat('MULTIPLY_ADD', t, .71, 1.)), .5))
    f = s.mat('FRACT', t)
    draw_pass = multiply(s.between(f, .28, .9), s.between(f, .9, 1., 1., 0.))               # opens softly from earlywood to latewood, closes sharply
    hk = s.d('TexWhiteNoise', {'W': s.mat('FLOOR', t)}, noise_dimensions='1D').outputs['Value']
    draw_pass = multiply(draw_pass, s.mat('MULTIPLY_ADD', hk, .65, .4))
    # ---- tone: rings, broad mottling, fine longitudinal fibers
    fiber = noise_tex(9., 340., 9.1, 1.); wide = noise_tex(1.6, 11., 4.4)
    k = s.mat('MULTIPLY_ADD', draw_pass, -.36 if roughness_noise else -.5, .71 if roughness_noise else .74)
    k = add_on(k, multiply(wide, .8 if roughness_noise else 1.1)); k = add_on(k, multiply(fiber, .7)); k = add_on(k, multiply(tone, .2))
    c = s.blend(s.between(k, 0., 1.), dark, bright)
    # pores: tiny dark streaks stretched along the grain, dense in earlywood
    g = s.between(noise_tex(70., 900., 2.2, 1.), .09, .2); g = multiply(g, s.mat('SUBTRACT', 1., multiply(draw_pass, .6)))
    c = s.blend(multiply(g, min(pores * 1.7, .85)), c, dark * .42)
    y = s.noise_at(s.near(), 2.7, 4, .6); c = s.blend(multiply(s.between(y, .48, .75), dirty * .8), c, dark * .65)
    p = s.mat('MULTIPLY_ADD', s.noise_at(s.near(), 7., 5, .65), .3, rough - .13)
    p = add_on(p, multiply(g, .18)); p = add_on(p, multiply(draw_pass, -.05))
    if wear:                      # where people sit and step, the polish is gone and the color slightly bleached
        P = s.d('SeparateXYZ', {'Vector': s.near()}); m = 0.
        for ax, ay, ar in wear:
            dx = s.mat('SUBTRACT', P.outputs[0], ax); dy = s.mat('SUBTRACT', P.outputs[1], ay)
            m = add_on(m, s.between(s.mat('SQRT', add_on(multiply(dx, dx), multiply(dy, dy))), ar * .15, ar, 1., 0.))
        m = multiply(s.between(m, 0., 1.), s.between(s.noise_at(s.near(), 9., 6, .7), .36, .66))
        c = s.blend(multiply(m, .45), c, np.minimum(bright * 1.25 + .012, 1)); p = add_on(p, multiply(m, .16))
    if not roughness_noise:                     # edges touched by hand are lightened and shiny (not on parquet, so the joints don't gleam)
        bn = s.d('Bevel', {'Radius': .007}, samples=4).outputs[0]; gn = s.d('NewGeometry').outputs['Normal']
        point = s.d('VectorMath', {0: bn, 1: gn}, operation='DOT_PRODUCT').outputs['Value']
        e = multiply(s.between(s.mat('SUBTRACT', 1., point), .012, .11), s.between(s.noise_at(s.near(), 13., 5, .65), .4, .64))
        c = s.blend(multiply(e, .6), c, np.minimum(bright * 1.35 + .015, 1)); p = add_on(p, multiply(e, -.07))
    h = s.mat('MULTIPLY_ADD', g, -.8, add_on(multiply(fiber, .8), multiply(draw_pass, .25)))
    return s.adjust(paint_color=c, rough=p, normal=s.bump(h, .2, .0005), coat=coat, coat_rough=.2, reflect=.42).m
