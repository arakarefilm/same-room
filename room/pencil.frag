#include "common.glsl"
// Wax pencil: the paper texture leaves gaps in the line here and there. When erased, air blowing from the left turns the writing to dust (`flecks.vert` carries the dust).
in vec2 uv; out vec4 o; uniform sampler2D yz; uniform vec4 box_shape; uniform vec3 paint_color; uniform float u, erase, dark, scale_factor, grain_amt;
void main(){
  vec2 p = gl_FragCoord.xy, q = (p - box_shape.xy)/box_shape.zw; if(any(lessThan(q, vec2(0.))) || any(greaterThan(q, vec2(1.)))) discard;
  vec4 a = texture(yz, q); if(a.r + a.b < .004) discard; vec2 g = p/scale_factor;
  float ac = smoothstep(a.g - .012, a.g + .004, u), n = noise2(g*.55)*.55 + noise2(g*1.35 + 7.)*.45, paper_mask = smoothstep(.16, .62, n + (a.r - .55)*.5);
  float start = .06 + .62*q.x + .30*noise2(g*.16 + 3.) + .12*n, thickness = erase > 0. ? 1. - smoothstep(0., .16, erase - start) : 1.;
  float k = a.r*ac*mix(1., .50 + .50*paper_mask, .62*grain_amt/1.6 + .1)*thickness, s = a.b*smoothstep(a.a - .06, a.a + .06, u)*dark*(erase > 0. ? 1. - smoothstep(0., .55, erase - start + .1) : 1.);
  s *= 1. - k; o = vec4(paint_color*(.95 + .07*n)*k, k + s*(1. - k)); }
