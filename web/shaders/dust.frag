in float glow, crisp; out vec4 color;
uniform vec3 tint;
void main() {
  float r = length(gl_PointCoord - .5)*2.;
  color = vec4(tint*glow*mix(exp(-r*r*3.2)*step(r, 1.), smoothstep(1., .72, r), crisp), 1.);
}
