// What a line of handwriting leaves behind: each fleck breaks off a stroke, drifts right and up, glints and is gone.
in vec3 origin;                               // x, y on a 1920x1080 screen; how far along the line, 0..1
uniform float since, gain, scale;
uniform vec2 screen;
out float glow;
void main() {
  vec3 h = hash3(ivec3(gl_VertexID, 3, 11)), k = hash3(ivec3(gl_VertexID, 8, 2));
  float a = since - (.06 + .62*origin.z + .30*h.x), life = 1.1 + 1.7*h.z*h.z, w = max(a, 0.);
  vec2 p = origin.xy + vec2(30. + 74.*h.y, -20. - 58.*k.x)*(w + .35*w*w*k.y);
  p += 17.*min(w, 1.)*vec2(sin(w*(1.6 + k.z) + h.x*19. + origin.y*scale*.013), cos(w*(1.3 + h.y) + h.z*17. + origin.x*scale*.011));
  glow = a < 0. ? 0. : smoothstep(0., .07, a)*(1. - smoothstep(life*.35, life, a))*(.35 + .65*pow(.5 + .5*sin(w*(5. + 7.*k.y) + k.z*6.3), 2.))*(.35 + .65*gain);
  gl_Position = glow < .003 ? vec4(9., 9., 9., 1.) : vec4(p.x*scale/screen.x*2. - 1., 1. - p.y*scale/screen.y*2., 0., 1.);
  gl_PointSize = max((1.7 + 2.5*k.x*k.x)*scale, 1.);
}
