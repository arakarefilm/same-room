// Wax pencil: the grain of the paper leaves gaps in the stroke. When a line is let go, the air from the window
// turns it into dust from left to right (flecks.vert carries that dust away).
out vec4 color;
uniform sampler2D ink, shadow;                // ink: red coverage, green when the pen was there; shadow: the same, blurred
uniform vec4 box;
uniform vec3 tint;
uniform vec2 screen;
uniform float drawn, gone, dark, scale, grain, fade;
void main() {
  vec2 p = vec2(gl_FragCoord.x, screen.y - gl_FragCoord.y), q = (p - box.xy)/box.zw;
  if (any(lessThan(q, vec2(0.))) || any(greaterThan(q, vec2(1.)))) discard;
  vec2 a = texture(ink, q).rg, b = texture(shadow, q).rg, g = p/scale;
  if (a.r + b.r < .004) discard;
  float here = smoothstep(a.g - .012, a.g + .004, drawn), n = noise2(g*.55)*.55 + noise2(g*1.35 + 7.)*.45, paper = smoothstep(.16, .62, n + (a.r - .55)*.5);
  float when = .06 + .62*q.x + .30*noise2(g*.16 + 3.) + .12*n, left = gone > 0. ? 1. - smoothstep(0., .16, gone - when) : 1.;
  float k = a.r*here*mix(1., .50 + .50*paper, .62*grain/1.6 + .1)*left;
  float s = b.r*smoothstep(b.g - .06, b.g + .06, drawn)*dark*(gone > 0. ? 1. - smoothstep(0., .55, gone - when + .1) : 1.);
  s *= 1. - k;
  color = vec4(tint*(.95 + .07*n)*k, k + s*(1. - k))*fade;
}
