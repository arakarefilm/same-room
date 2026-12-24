// Puts one frame of the room together: blends the two nearest baked moments, then adds everything that has to be alive.
in vec2 uv; out vec4 color;
uniform sampler2D near0, near1, fill0, fill1, sun0, sun1, lampLight, nightLight, shafts, water, coast0, coast1, sky;
uniform int view;                            // 0 the room, 1 the cat, 2 the photograph
uniform float bakeMix, nearMix, coastMix, live, daylight, lamp, lampGain, breath, breeze, shaftGain, catHere, pendulum, steam, hair;
uniform vec4 cat, ear, tail, clock, tea, sea;
uniform vec2 aspect;

vec3 light(sampler2D map, vec2 p) { return unpack(texture(map, p).rgb); }

// A small local twitch: an ear, the tip of the tail.
vec2 twitch(vec2 p, vec4 k) { vec2 d = (p - k.xy)*aspect/k.z; return -k.w*exp(-dot(d, d))*vec2(.35, 1.)*k.z*.12/aspect; }

void main() {
  vec2 p = vec2(uv.x, 1. - uv.y), q = p, d = (p - cat.xy)/cat.zw;
  q -= (p - cat.xy)*breath*exp(-dot(d, d)*1.3)*vec2(.5, 1.);
  if (catHere > .01) q += (twitch(p, ear) + twitch(p, tail))*catHere;

  vec3 P = view == 2 ? vec3(0.) : mix(place(near0, q), place(near1, q), nearMix);

  // The curtain stirs from the inside of its folds; its edges stay where they are.
  if (view == 0 && breeze > 0. && abs(P.y + .115) < .085 && P.z < 2.27 && abs(abs(P.x - 1.25) - .74) < .30) {
    float inner = smoothstep(.02, .10, min(abs(abs(P.x - 1.25) - .45), abs(abs(P.x - 1.25) - .95))), a = (2.27 - P.z)/2.2;
    q.x += breeze*inner*a*a*(sin(t*.83 + P.z*2.3 + P.x*3.) + .6*sin(t*1.31 - P.z*3.7 + 1.) + .35*sin(t*2.1 + P.x*9.))/1920.;
  }

  vec3 shade = mix(light(fill0, q), light(fill1, q), bakeMix), sun = vec3(0.);
  if (view != 2) sun = mix(light(sun0, q), light(sun1, q), bakeMix);

  // How much of this pixel looks out through the glass.
  float outside = 0.;
  if (view == 0 && p.x > .58 && p.x < .80 && p.y < .42) {
    vec2 e = .75/vec2(textureSize(near0, 0));
    outside = .25*(step(11., place(near0, q + e).y) + step(11., place(near0, q - e).y) + step(11., place(near0, q + e*vec2(1., -1.)).y) + step(11., place(near0, q - e*vec2(1., -1.)).y));
  }
  if (view == 0 && P.y > .5) { shade += sun; sun = vec3(0.); }

  if (live > .5 && outside > 0.) {
    vec2 w = vec2((mix(rays.x, rays.y, p.x) - sea.x)/(sea.y - sea.x), (sea.z - mix(rays.z, rays.w, p.y))/(sea.z - sea.w));
    if (w.x > 0. && w.x < 1. && w.y > 0. && w.y < 1.) {
      float m = outside*mix(texture(coast0, w).r, texture(coast1, w).r, coastMix);
      vec4 L = texture(water, w);
      shade = shade*(1. + L.a*m) + L.rgb*m;
    }
  }

  // Leaves outside the left window move, so their shadows are cast here and not in the bake.
  float open = 1.;
  if (view != 2 && P.y < .5 && P.y > -7. && max(sun.r, max(sun.g, sun.b)) > .001) { float s; vec2 e = toWindow(P, s); open = 1. - .86*leaves(e, s, 3); }
  vec3 day = shade + sun*open*1.08*vec3(1.01, 1., .985);

  // Evening: the sun reddens and leaves, and what remains is the blue from the window.
  float left = smoothstep(0., 1., daylight), eye = mix(1.7, 1., lamp);
  vec3 base = view == 0 ? light(nightLight, q) : shade;
  vec3 night = vec3(luma(base))*vec3(.36, .52, 1.)*.5 + base*vec3(.3, .42, .7)*.5;
  night *= mix(.34*eye, .30, outside);
  night += vec3(luma(sun))*vec3(.3, .5, 1.)*open*.011*eye*eye;
  if (outside > 0. && daylight < 1.) {                // stars, and a few lit houses below the mountain
    vec2 A = vec2(mix(rays.x, rays.y, p.x), mix(rays.z, rays.w, p.y));
    float clear = texture(sky, vec2((A.x - sea.x)/(sea.y - sea.x), .5 - A.y/.36)).r;
    night *= mix(1., .42, clear*outside);
    vec3 dots = vec3(0.);
    vec2 g = A*330.;
    ivec2 h = ivec2(floor(g));
    vec3 r = hash3(ivec3(h, 77));
    vec2 m = fract(g) - .2 - .6*r.xy;
    float star = r.z > .80 ? exp(-dot(m, m)*30.)*pow((r.z - .80)/.20, 2.6) : 0.;
    dots += clear*star*vec3(.85, .92, 1.1)*.55*(.8 + .2*sin(t*(1.5 + 3.*r.x) + r.y*40.));
    for (int i = 0; i < 11; i++) {
      vec3 e = hash3(ivec3(i, 5, 41));
      vec2 c = vec2(mix(.165, .325, e.x), -.004 - .020*e.y), f = (A - c)*vec2(1., 1.1)/.00125;
      dots += (1. - clear)*exp(-dot(f, f))*vec3(1., .62, .28)*(.35 + .5*e.z)*(.9 + .1*sin(t*3.*e.z + e.x*30.));
    }
    night += dots*outside;
  }
  vec3 c = mix(night*smoothstep(-.9, 0., daylight), day*mix(vec3(1., .60, .38), vec3(1.), smoothstep(.12, .92, daylight)), left*left);
  if (lamp > 0.) { vec3 L = light(lampLight, q)*lamp*lampGain; c += L/(1. + luma(L)*.16); }
  if (view == 2) c *= 1.75*vec3(1.05, 1., .93);      // leaning in towards the photograph

  if (view == 0) {
    c += texture(shafts, uv).r*shaftGain*left*left*mix(vec3(1., .52, .26), vec3(1., .80, .54), smoothstep(.12, .92, daylight));

    // The pendulum of the wall clock: a rod and a brass disc.
    vec2 s = clock.xy + vec2(0., .05), e = (p - clock.xy)*aspect/clock.z, u = spin(.115*pendulum)*e;
    vec3 around = mix(light(fill0, s) + light(sun0, s), light(fill1, s) + light(sun1, s), bakeMix);
    float lum = max(luma(around), .012)*2.6*mix(daylight, 1., .25);
    float rod = smoothstep(hair, 0., abs(u.x) - .0022)*step(.03, u.y)*step(u.y, .262), disc = smoothstep(hair, 0., length(u - vec2(0., .262)) - .037);
    vec2 n = (u - vec2(0., .262))/.037;
    float shine = .45 + .9*smoothstep(-.9, .7, -n.x*.75 - n.y*.55) + 1.6*exp(-dot(n - vec2(-.38, -.35), n - vec2(-.38, -.35))*14.) - .35*smoothstep(.72, .95, length(n));
    vec3 brass = vec3(.86, .56, .22);
    c = mix(c, brass*lum*.8, rod*.9);
    c = mix(c, brass*lum*shine, disc);

    // Steam from the tea: a thin double thread that comes apart as it climbs.
    vec2 b = (p - tea.xy)*aspect/tea.z;
    float v = -b.y;
    if (steam > .001 && v > -.01 && v < .46 && abs(b.x) < .3) {
      float w = b.x + .02*sin(v*22. - t*1.5)*v*5. + (noise2(vec2(v*7. - t*.55, t*.23)) - .5)*.14*smoothstep(0., .3, v);
      float wide = .011 + .11*v, body = exp(-pow(w/wide, 2.)*1.6);
      float f = layered2(vec2(w*34./(1. + v*3.), v*13. - t*1.25) + layered2(vec2(w*18., v*8. - t*.9), 3)*1.6, 5);
      f = smoothstep(.40, .82, f);
      c += vec3(1., .96, .9)*f*body*smoothstep(-.005, .03, v)*smoothstep(.46, .08, v)*.62*steam*(.3 + luma(day)*.5 + lamp*.2);
    }
    c *= 1. - .30*smoothstep(.72, 1.02, p.y);          // the floor nearest the lens falls into shade, under the handwriting
  }
  color = vec4(max(c, 0.), 1.);
}
