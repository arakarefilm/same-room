#include "common.glsl"
#include "shadows.glsl"
// Combines the keyframes; adds light, shadow and small motions live. `variant`: 0 room, 1 crop to the cat, 2 crop to the photograph.
in vec2 uv; out vec4 o;
uniform sampler2D a0, a1, b0, b1, near, near2, lam, draw_pass, shaft_map, sea_map, dm0, dm1, sky_map; uniform int variant; uniform float blend, near_mix, sea_blend, live, breath, daylight, lamp, lamp_power, pendulum, steam, small, breeze, shaft_power, has_cat;
uniform vec4 cat, clock, tea, branch, ear, tail; uniform vec2 ratio;

vec2 tick(vec2 q, vec4 k){ vec2 d = (q - k.xy)*ratio/k.z; return -k.w*exp(-dot(d, d))*vec2(.35, 1.)*k.z*.12/ratio; }      // small, local twitch

void main(){
  vec2 p = vec2(uv.x, 1. - uv.y), q = p, d = (p - cat.xy)/cat.zw; q -= (p - cat.xy)*breath*exp(-dot(d, d)*1.3)*vec2(.5, 1.);
  if(has_cat > .01){ q += tick(p, ear)*has_cat + tick(p, tail)*has_cat; }
  vec3 P = mix(texture(near, q).xyz, texture(near2, q).xyz, near_mix);
  if(variant == 0 && breeze > 0. && abs(P.y + .115) < .085 && P.z < 2.27 && abs(abs(P.x - 1.25) - .74) < .30){        // curtain: the folds ripple from inside, the edge stays put
    float inner = smoothstep(.02, .10, min(abs(abs(P.x - 1.25) - .45), abs(abs(P.x - 1.25) - .95))), a = (2.27 - P.z)/2.2; q.x += breeze*inner*a*a*(sin(t*.83 + P.z*2.3 + P.x*3.) + .6*sin(t*1.31 - P.z*3.7 + 1.) + .35*sin(t*2.1 + P.x*9.))/1920.; }

  vec3 g = mix(texture(a0, q).rgb, texture(a1, q).rgb, blend), s = min(mix(texture(b0, q).rgb, texture(b1, q).rgb, blend), g);      // all light and the direct sun within it
  float outer = 0.;                             // behind the glass: soft-edged margin
  if(variant == 0 && abs(P.x - 1.25) < 9. && p.x > .58 && p.x < .80 && p.y < .42){ vec2 e = .75/vec2(textureSize(near, 0)); outer = .25*(step(11., texture(near, q + e).y) + step(11., texture(near, q - e).y) + step(11., texture(near, q + e*vec2(1., -1.)).y) + step(11., texture(near, q - e*vec2(1., -1.)).y)); }
  if(variant != 1) s *= step(P.y, .5);
  if(live > .5 && outer > 0.){                      // live sea: only behind the glass, where water shows
    vec2 w = vec2(((p.x - .5)*1.285714 - branch.x)/(branch.y - branch.x), (branch.z - ((.5 - p.y)*.7232143 - .1685))/(branch.z - branch.w));
    if(w.x > 0. && w.x < 1. && w.y > 0. && w.y < 1.){ float m = outer*mix(texture(dm0, w).r, texture(dm1, w).r, sea_blend); vec4 L = texture(sea_map, w); g = g*(1. + L.a*m) + L.rgb*m; } }

  float go = 1.; if(variant != 2 && P.y < .5 && P.y > -7.){ float s_; vec2 e = to_window(P, s_); go = 1. - .86*leaves(e, s_, 3); }
  vec3 in_shadow = g - s, day = in_shadow + s*go*1.08*vec3(1.01, 1., .985);
  // evening: the sun reddens and withdraws; what remains is the navy filtering through the window
  float gz = smoothstep(0., 1., daylight), eye = mix(1.7, 1., lamp); vec3 gt = variant == 0 ? texture(draw_pass, q).rgb : in_shadow;      // `eye`: adjusts to the dark when the lamp goes out
  vec3 night = vec3(light_up(gt))*vec3(.36, .52, 1.)*.5 + gt*vec3(.3, .42, .7)*.5; night *= mix(.34*eye, .30, outer); night += vec3(light_up(s))*vec3(.3, .5, 1.)*go*.011*eye*eye;
  if(outer > 0.){                                     // night sky: stars, a few houses at the foot of the mountain
    vec2 A = vec2((p.x - .5)*1.285714, (.5 - p.y)*.7232143 - .1685); float gk = texture(sky_map, vec2((A.x - branch.x)/(branch.y - branch.x), .5 - A.y/.36)).r; night *= mix(1., .42, gk*outer); vec3 extra = vec3(0.);
    vec2 iz = A*330.; ivec2 h = ivec2(floor(iz)); vec3 r = h33(ivec3(h, 77)); vec2 m = fract(iz) - .2 - .6*r.xy; float y = r.z > .80 ? exp(-dot(m, m)*30.)*pow((r.z - .80)/.20, 2.6) : 0.; extra += gk*y*vec3(.85, .92, 1.1)*.55*(.8 + .2*sin(t*(1.5 + 3.*r.x) + r.y*40.));
    for(int i = 0; i < 11; i++){ vec3 e = h33(ivec3(i, 5, 41)); vec2 c = vec2(mix(.165, .325, e.x), -.004 - .020*e.y); vec2 f = (A - c)*vec2(1., 1.1)/.00125; extra += (1. - gk)*exp(-dot(f, f))*vec3(1., .62, .28)*(.35 + .5*e.z)*(.9 + .1*sin(t*3.*e.z + e.x*30.)); }
    night += extra*outer; }
  vec3 c = mix(night*smoothstep(-.9, 0., daylight), day*mix(vec3(1., .60, .38), vec3(1.), smoothstep(.12, .92, daylight)), gz*gz);
  vec3 L = texture(lam, q).rgb*lamp*lamp_power; c += L/(1. + light_up(L)*.16);                                     // keeps the lit lampshade from blowing out to flat white
  if(variant == 2) c *= 1.75*vec3(1.05, 1., .93);                                                                   // the eye leaning toward the photograph

  if(variant == 0){
    c += texture(shaft_map, uv).r*shaft_power*gz*gz*mix(vec3(1., .52, .26), vec3(1., .80, .54), smoothstep(.12, .92, daylight));
    // pendulum
    vec2 e = (p - clock.xy)*ratio/clock.z, u = turn(.115*pendulum)*e; vec3 perimeter = mix(textureLod(a0, clock.xy + vec2(0., .05), 0.).rgb, textureLod(a1, clock.xy + vec2(0., .05), 0.).rgb, blend); float lum = max(light_up(perimeter), .012)*2.6*mix(daylight, 1., .25);
    float stem = smoothstep(small, 0., abs(u.x) - .0022)*step(.03, u.y)*step(u.y, .262), dk = length(u - vec2(0., .262)) - .037, di = smoothstep(small, 0., dk); vec2 n = (u - vec2(0., .262))/.037;
    float shine = .45 + .9*smoothstep(-.9, .7, -n.x*.75 - n.y*.55) + 1.6*exp(-dot(n - vec2(-.38, -.35), n - vec2(-.38, -.35))*14.) - .35*smoothstep(.72, .95, length(n)); vec3 pir = vec3(.86, .56, .22);
    c = mix(c, pir*lum*.8, stem*.9); c = mix(c, pir*lum*shine, di);
    // tea steam: two thin wisps, dispersing as they rise
    vec2 b = (p - tea.xy)*ratio/tea.z; float v = -b.y; if(steam > .001 && v > -.01 && v < .46){
      float w = b.x + .02*sin(v*22. - t*1.5)*v*5. + (noise2(vec2(v*7. - t*.55, t*.23)) - .5)*.14*smoothstep(0., .3, v), width = .011 + .11*v, l = exp(-pow(w/width, 2.)*1.6);
      float f = fbm2(vec2(w*34./(1. + v*3.), v*13. - t*1.25) + fbm2(vec2(w*18., v*8. - t*.9), 3)*1.6, 5); f = smoothstep(.40, .82, f); c += vec3(1., .96, .9)*f*l*smoothstep(-.005, .03, v)*smoothstep(.46, .08, v)*.62*steam*(.3 + light_up(day)*.5 + lamp*.2); } }
  if(variant == 0) c *= 1. - .30*smoothstep(.72, 1.02, p.y);            // under the text: the floor near the camera darkens
  o = vec4(max(c, 0.), 1.); }
