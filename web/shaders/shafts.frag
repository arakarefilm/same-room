// Sunlight made visible by fine dust: adds up the light along the line of sight.
in vec2 uv; out vec4 color;
uniform sampler2D near0;
uniform int steps;
void main() {
  vec2 p = vec2(uv.x, 1. - uv.y);
  float end = clamp(place(near0, p).y + 5.2, .5, 5.2), start = .9, dd = (end - start)/float(steps), shift = interleaved(gl_FragCoord.xy), sum = 0.;
  for (int i = 0; i < steps; i++) {
    float d = start + (float(i) + shift)*dd, s;
    vec3 W = along(p, d);
    vec2 q = toWindow(W, s);
    if (s < 0.) continue;
    float c = panes(q, s + 3.5);
    if (c < .01) continue;
    float air = .55 + .9*noise3(W*vec3(1.7, 1.7, 2.6) + vec3(t*.030, -t*.018, t*.022));
    sum += c*(1. - .9*leaves(q, s + 2.2, 2))*air*exp(-.10*s);
  }
  color = vec4(sum*dd*length(along(p, 1.) - vec3(0., -5.2, 1.5)));
}
