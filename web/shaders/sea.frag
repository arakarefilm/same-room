// The sea in the window. Every point adds up the slopes of 44 wind waves and shines when the total slope
// happens to mirror the sun into the lens (Cox and Munk, 1954). Waves too small to see only widen the glitter.
in vec2 uv; out vec4 color;
uniform float t, gain, haze;
uniform vec4 sea;
uniform vec2 size;
const vec4 WAVE[44] = vec4[44](/*WAVES*/);
const float PHASE[44] = float[44](/*PHASES*/);

void main() {
  float glint = 0., ripple = 0.;
  float da = (sea.y - sea.x)/size.x, db = (sea.z - sea.w)/size.y;
  vec3 sun = normalize(vec3(.172, 1., .42));
  for (int q = 0; q < 4; q++) {
    vec2 u = uv + (vec2(q & 1, q >> 1) - .5)*.5/size;
    float a = mix(sea.x, sea.y, u.x), b = max(-mix(sea.z, sea.w, u.y), .0010), R = 14./b;   // the eye is 14 m above the water
    vec2 p = vec2(a*R, R), cell = vec2(R*da, R*R/14.*db)*.42, e = vec2(0.);
    float v = .0045;
    for (int i = 0; i < 44; i++) {
      vec4 d = WAVE[i];
      vec2 z = d.xy*cell;
      float g = exp(-.5*dot(z, z));
      e += normalize(d.xy)*d.w*g*cos(dot(d.xy, p) - d.z*t + PHASE[i]);
      v += .25*d.w*d.w*(1. - g*g);
    }
    vec3 h = normalize(vec3(-a, -1., b)) + sun;
    vec2 f = -h.xy/h.z - e;
    float air = exp(-haze*R);
    glint += exp(-.5*dot(f, f)/v)/(6.2832*v)/(b + .012)*air;
    ripple -= e.y*air;
  }
  color = vec4(vec3(1., .87, .64)*glint*.25*gain, clamp(ripple*.6, -.5, .7));
}
