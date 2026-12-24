// Bloom, on the way down: a wide 13-tap filter. The first step also tames single very bright pixels.
in vec2 uv; out vec4 color;
uniform sampler2D map;
uniform int first;
vec3 at(vec2 d) { return min(max(textureLod(map, uv + d/vec2(textureSize(map, 0)), 0.).rgb, 0.), vec3(4e3)); }
void main() {
  vec3 a = at(vec2(-2, 2)), b = at(vec2(0, 2)), c = at(vec2(2, 2)), d = at(vec2(-2, 0)), e = at(vec2(0)), f = at(vec2(2, 0)), g = at(vec2(-2, -2)), h = at(vec2(0, -2)), i = at(vec2(2, -2));
  vec3 j = at(vec2(-1, 1)), l = at(vec2(1, 1)), m = at(vec2(-1, -1)), n = at(vec2(1, -1));
  if (first == 1) {
    vec3 G[5] = vec3[5]((a + b + d + e)*.25, (b + c + e + f)*.25, (d + e + g + h)*.25, (e + f + h + i)*.25, (j + l + m + n)*.25);
    float w[5] = float[5](.125, .125, .125, .125, .5), t = 0.;
    vec3 s = vec3(0.);
    for (int q = 0; q < 5; q++) { float z = w[q]/(1. + luma(G[q])*.25); s += G[q]*z; t += z; }
    color = vec4(s/t, 1.);
    return;
  }
  color = vec4(e*.125 + (a + c + g + i)*.03125 + (b + d + f + h)*.0625 + (j + l + m + n)*.125, 1.);
}
