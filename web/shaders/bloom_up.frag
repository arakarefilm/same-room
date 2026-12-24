// Bloom, on the way up: a soft 3x3 blur of the smaller picture, mixed into the larger one.
in vec2 uv; out vec4 color;
uniform sampler2D map, below;
uniform float spread;
void main() {
  vec2 e = 1./vec2(textureSize(below, 0));
  vec3 s = vec3(0.);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) s += (x == 0 ? 2. : 1.)*(y == 0 ? 2. : 1.)/16.*textureLod(below, uv + vec2(x, y)*e, 0.).rgb;
  color = vec4(mix(textureLod(map, uv, 0.).rgb, s, spread), 1.);
}
