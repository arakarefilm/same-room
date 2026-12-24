#include "common.glsl"
#include "shadows.glsl"
// Dust floating in the shaft. Each mote circles in its own slow current and flashes for a moment when it turns to the light.
uniform sampler2D near; uniform vec2 extent; out float shine; out float sharpness;
void main(){
  vec3 h = h33(ivec3(gl_VertexID, 7, 3)), k = h33(ivec3(gl_VertexID, 19, 5)), f = h33(ivec3(gl_VertexID, 31, 9));
  vec3 W = vec3(mix(-2.7, 1.1, h.x), mix(-3.9, -.10, pow(h.y, .8)), .25 + mod(h.z*2.3 - t*.010*(.6 + k.y) + .05*sin(t*.10 + k.x*9.), 2.3));
  W.xy += vec2(.13*sin(t*.11*(1. + k.x) + k.y*6.) + .025*sin(t*.63 + k.z*9.), .10*sin(t*.09 + k.x*8.) + .02*sin(t*.71 + f.x*7.));
  float s, dz = W.y + 5.2; vec2 q = to_window(W, s), e = vec2(.5 + W.x/dz/1.285714, .5 - ((W.z - 1.5)/dz + .1685)/.7232143);
  float light_ = glass(q, s)*(1. - leaves(q, s, 2)); if(texture(near, e).y < W.y) light_ = 0.;
  float blur = abs(1./dz - 1./4.35)*16.5, cap = 1.05 + 1.5*f.y*f.y + blur; float turning = pow(.5 + .5*sin(t*(.35 + 1.1*k.x) + k.y*6.28), 5.);      // a mote moving away from focus grows and fades
  shine = light_*(.18 + 1.9*turning)*(.35 + .65*f.z)/(1. + cap*cap*.55); sharpness = clamp(blur/3., 0., 1.);
  gl_Position = shine < .002 ? vec4(9., 9., 9., 1.) : vec4(e.x*2. - 1., 1. - 2.*e.y, 0., 1.); gl_PointSize = max(2.*cap*extent.y/1080. + 1.5, 2.); shine *= mix(1., .55, sharpness); }
