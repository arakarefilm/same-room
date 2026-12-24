// Dust adrift in the shafts. Every speck turns in its own slow current and flashes when it faces the light.
uniform sampler2D near0;
uniform float height;
out float glow, crisp;
void main() {
  vec3 h = hash3(ivec3(gl_VertexID, 7, 3)), k = hash3(ivec3(gl_VertexID, 19, 5)), f = hash3(ivec3(gl_VertexID, 31, 9));
  vec3 W = vec3(mix(-2.7, 1.1, h.x), mix(-3.9, -.10, pow(h.y, .8)), .25 + mod(h.z*2.3 - t*.010*(.6 + k.y) + .05*sin(t*.10 + k.x*9.), 2.3));
  W.xy += vec2(.13*sin(t*.11*(1. + k.x) + k.y*6.) + .025*sin(t*.63 + k.z*9.), .10*sin(t*.09 + k.x*8.) + .02*sin(t*.71 + f.x*7.));
  float s, d = W.y + 5.2;
  vec2 q = toWindow(W, s), e = vec2((W.x/d - rays.x)/(rays.y - rays.x), ((W.z - 1.5)/d - rays.z)/(rays.w - rays.z));
  float lit = panes(q, s)*(1. - leaves(q, s, 2));
  if (place(near0, e).y < W.y) lit = 0.;
  float blur = abs(1./d - 1./4.35)*16.5, size = 1.05 + 1.5*f.y*f.y + blur;      // specks out of focus grow and fade
  float turn = pow(.5 + .5*sin(t*(.35 + 1.1*k.x) + k.y*6.28), 5.);
  glow = lit*(.18 + 1.9*turn)*(.35 + .65*f.z)/(1. + size*size*.55);
  crisp = clamp(blur/3., 0., 1.);
  gl_Position = glow < .002 ? vec4(9., 9., 9., 1.) : vec4(e.x*2. - 1., 1. - 2.*e.y, 0., 1.);
  gl_PointSize = max(2.*size*height/1080. + 1.5, 2.);
  glow *= mix(1., .55, crisp);
}
