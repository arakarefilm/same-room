#include "common.glsl"
// Dust of the erased writing: each mote breaks off the letter, drifts right and up on the air from the window, glints in the light and dies out.
uniform sampler2D nk; uniform vec2 extent; uniform float s, scale_factor, power; out float shine;
void main(){
  int W = textureSize(nk, 0).x; vec4 n = texelFetch(nk, ivec2(gl_VertexID % W, gl_VertexID/W), 0); vec3 h = h33(ivec3(gl_VertexID, 3, 11)), k = h33(ivec3(gl_VertexID, 8, 2));
  float a = s - (.06 + .62*n.z + .30*h.x), om = 1.1 + 1.7*h.z*h.z; float w = max(a, 0.);
  vec2 p = n.xy/scale_factor; p += vec2(30. + 74.*h.y, -20. - 58.*k.x)*(w + .35*w*w*k.y); p += 17.*min(w, 1.)*vec2(sin(w*(1.6 + k.z) + h.x*19. + n.y*.013), cos(w*(1.3 + h.y) + h.z*17. + n.x*.011));
  shine = a < 0. ? 0. : smoothstep(0., .07, a)*(1. - smoothstep(om*.35, om, a))*(.35 + .65*pow(.5 + .5*sin(w*(5. + 7.*k.y) + k.z*6.3), 2.))*(.35 + .65*power);
  gl_Position = shine < .003 ? vec4(9., 9., 9., 1.) : vec4(p.x*scale_factor/extent.x*2. - 1., p.y*scale_factor/extent.y*2. - 1., 0., 1.); gl_PointSize = max((1.7 + 2.5*k.x*k.x)*scale_factor, 1.); }
