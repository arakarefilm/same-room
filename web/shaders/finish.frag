// From light to picture: bloom, vignette, the AgX curve (bright colors drift to white and do not clip), grain, dither.
in vec2 uv; out vec4 color;
uniform sampler2D hdr, bloom;
uniform float exposure, bloomMix, saturation, contrast, vignette, grain, t, dim;
uniform vec2 screen;

vec3 agx(vec3 v) {
  const mat3 g = mat3(.842479062253094, .0423282422610123, .0423756549057051, .0784335999999992, .878468636469772, .0784336, .0792237451477643, .0791661274605434, .879142973793104);
  const mat3 back = mat3(1.19687900512017, -.0528968517574562, -.0529716355144438, -.0980208811401368, 1.15190312990417, -.0980434501171241, -.0990297440797205, -.0989611768448433, 1.15107367264116);
  v = clamp(log2(max(g*max(v, 0.), 1e-10)), -12.47393, 4.026069);
  v = (v + 12.47393)/16.5;
  vec3 x2 = v*v, x4 = x2*x2;
  v = 15.5*x4*x2 - 40.14*x4*v + 31.96*x4 - 6.868*x2*v + .4298*x2 + .1191*v - .00232;
  v = pow(max(v, 0.), vec3(contrast));
  float l = luma(v);
  return pow(max(back*(l + saturation*(v - l)), 0.), vec3(2.2));
}
vec3 toScreen(vec3 c) { return mix(12.92*c, 1.055*pow(max(c, 0.), vec3(1./2.4)) - .055, step(.0031308, c)); }

void main() {
  vec3 c = mix(max(texture(hdr, uv).rgb, 0.), textureLod(bloom, uv, 0.).rgb, bloomMix)*exposure;
  vec2 d = (uv - .5)*vec2(screen.x/screen.y, 1.)*.9;
  c /= pow(1. + vignette*dot(d, d), 2.);
  c = toScreen(clamp(agx(c), 0., 1.))*dim;
  ivec3 s = ivec3(gl_FragCoord.xy, int(t*977.));
  vec3 r = hash3(s), r2 = hash3(s + 91);
  float L = luma(c);
  c += (r.x + r.y + r.z + r2.x - 2.)*.5*grain*(.35 + 1.1*sqrt(clamp(L, 0., 1.))*(1. - .55*L));
  c += (r2 + r - 1.)/255.;
  color = vec4(clamp(c, 0., 1.), 1.);
}
