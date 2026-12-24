#include "common.glsl"
#include "shadows.glsl"
// Sun shaft through the fine dust in the air: accumulated along the eye ray.
in vec2 uv; out vec4 o; uniform sampler2D near;
void main(){
  vec2 p = vec2(uv.x, 1. - uv.y); vec3 r = isin(p); float last = clamp(texture(near, p).y + 5.2, .5, 5.2); const int N = 56; float b = .9, dd = (last - b)/float(N), j = ign(gl_FragCoord.xy), top = 0.;
  for(int i = 0; i < N; i++){
    float d = b + (float(i) + j)*dd; vec3 W = vec3(0., -5.2, 1.5) + r*d; float s; vec2 q = to_window(W, s); if(s < 0.) continue; float c = glass(q, s + 3.5); if(c < .01) continue;
    float yo = .55 + .9*noise3(W*vec3(1.7, 1.7, 2.6) + vec3(t*.030, -t*.018, t*.022)); top += c*(1. - .9*leaves(q, s + 2.2, 2))*yo*exp(-.10*s); }
  o = vec4(top*dd*length(r)); }
