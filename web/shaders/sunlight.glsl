// Morning sun through the window on the left, which is outside the frame: glazing bars, leaves, a bird now and then.
// The room, the shafts in the air and the dust all read the same light from here.
uniform float t, bird;
uniform vec3 toSun;

// Side view of a bird: body, head, tail and two beating wings.
float birdShape(vec2 e, float flap) {
  float d = length((e - vec2(0., .02*e.x))*vec2(1., 3.4)) - .5;
  d = min(d, length(e - vec2(-.47, .05)) - .125);
  d = min(d, max(abs(e.y) - .05 - .1*(e.x - .4), max(.3 - e.x, e.x - .82)));
  for (int i = 0; i < 2; i++) {
    float a = flap*(i == 0 ? 1. : .8) + (i == 0 ? .18 : -.05);
    vec2 w = e - vec2(-.08 + .1*float(i), .04), axis = normalize(vec2(.42, a));
    float u = dot(w, axis), v = dot(w, vec2(-axis.y, axis.x)), reach = .3 + abs(a)*1.05;
    d = min(d, max(abs(v) - .40*(1. - .85*u/reach), max(-u, u - reach)));
  }
  return d;
}

// Follows a point back towards the sun, to the plane of the window (y, z). s: how far that was.
vec2 toWindow(vec3 P, out float s) { s = (P.x + 2.8)/toSun.x; return P.yz - toSun.yz*s; }

// 0: light gets through, 1: a leaf is in the way.
float leaves(vec2 q, float s, int layers) {
  float soft = .030 + .021*s, k = 0.;
  vec2 wind = vec2(sin(t*.52) + .5*sin(t*1.13 + 1.), .4*sin(t*.71 + 2.) + .3*sin(t*1.47));
  for (int i = 0; i < layers; i++) {
    float size = .19 + .07*float(i);
    vec2 g = spin(.5 + float(i)*.9)*(q + wind*(.012 + .01*float(i)) + float(i)*3.7);
    ivec2 h = ivec2(floor(g/size));
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      ivec2 c = h + ivec2(x, y);
      vec3 r = hash3(ivec3(c, i));
      if (r.z < .42) continue;
      vec2 m = (vec2(c) + .2 + .6*r.xy)*size;
      float a = r.x*6.28 + .22*sin(t*(.8 + r.y) + r.z*20.);
      vec2 e = spin(a)*(g - m);
      float L = size*(.42 + .2*r.y);
      k = max(k, smoothstep(soft, -soft, length(e*vec2(1., 2.3 + 1.2*abs(e.x)/L)) - L*.52));
    }
  }
  float branch = smoothstep(soft*1.2, 0., abs(q.y - 1.95 - .16*sin(q.x*1.7 + 1.) - .02*wind.x) - .012), wing = 0.;
  if (bird > -.5 && bird < 1.5) {
    vec2 m = vec2(mix(-1.1, -4.8, bird), 1.70 + .22*bird + .07*sin(bird*7.));
    float b = .03 + .006*s;
    wing = smoothstep(b, -b, birdShape((q - m)*vec2(1., 1.1)/.40, sin(t*30.))*.40);
  }
  float crown = smoothstep(-.35, .35, noise2(q*1.15 + vec2(4., 1.) + wind*.02) - .36 + .25*smoothstep(1.2, 2.2, q.y));
  return max(max(k*crown, branch*.7), wing);
}

// The window opening and its bars. 1: glass.
float panes(vec2 q, float s) {
  float soft = .012 + .010*s;
  float a = smoothstep(-soft, soft, min(q.x + 4.25, -1.65 - q.x))*smoothstep(-soft, soft, min(q.y - .95, 2.4 - q.y));
  for (int i = 1; i < 4; i++) a *= 1. - smoothstep(soft, -soft, abs(q.x - mix(-4.25, -1.65, float(i)/4.)) - .020);
  return a*(1. - smoothstep(soft, -soft, abs(q.y - 1.72) - .020));
}
