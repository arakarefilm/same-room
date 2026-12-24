// A disc blur, as wide as the lens blurs the far shore.
in vec2 uv; out vec4 color;
uniform sampler2D map;
uniform float radius;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(map, 0) - 1;
  vec4 s = vec4(0.);
  float sum = 0.;
  int n = int(ceil(radius));
  for (int y = -n; y <= n; y++) for (int x = -n; x <= n; x++) {
    float w = clamp(radius + .5 - length(vec2(x, y)), 0., 1.);
    if (w > 0.) { s += w*texelFetch(map, clamp(p + ivec2(x, y), ivec2(0), m), 0); sum += w; }
  }
  color = s/sum;
}
