// Shared pieces: hashing, noise, rotation, the log curve the baked light is stored in.

// Integer hashing, so every graphics card gets the same numbers.
uint pcg(uint v) {
  uint s = v*747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u;
  return (w >> 22u) ^ w;
}
uvec3 pcg3(uvec3 v) {
  v = v*1664525u + 1013904223u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  v ^= v >> 16u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  return v;
}
float hash2(ivec2 p) { return float(pcg(uint(p.x) + pcg(uint(p.y))))*(1./4294967296.); }
vec3 hash3(ivec3 p) { return vec3(pcg3(uvec3(p)))*(1./4294967296.); }

float interleaved(vec2 p) { return fract(52.9829189*fract(dot(p, vec2(.06711056, .00583715)))); }

float noise2(vec2 x) {
  ivec2 i = ivec2(floor(x));
  vec2 f = fract(x), u = f*f*f*(f*(f*6. - 15.) + 10.);
  return mix(mix(hash2(i), hash2(i + ivec2(1, 0)), u.x), mix(hash2(i + ivec2(0, 1)), hash2(i + ivec2(1, 1)), u.x), u.y);
}
float noise3(vec3 x) {
  ivec3 i = ivec3(floor(x));
  vec3 f = fract(x), u = f*f*f*(f*(f*6. - 15.) + 10.);
  return mix(
    mix(mix(hash3(i).x, hash3(i + ivec3(1, 0, 0)).x, u.x), mix(hash3(i + ivec3(0, 1, 0)).x, hash3(i + ivec3(1, 1, 0)).x, u.x), u.y),
    mix(mix(hash3(i + ivec3(0, 0, 1)).x, hash3(i + ivec3(1, 0, 1)).x, u.x), mix(hash3(i + ivec3(0, 1, 1)).x, hash3(i + ivec3(1, 1, 1)).x, u.x), u.y),
    u.z);
}
float layered2(vec2 p, int n) {
  float a = .5, s = 0.;
  mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
  for (int i = 0; i < n; i++) { s += a*noise2(p); p = m*p + 7.3; a *= .5; }
  return s;
}

mat2 spin(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float luma(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }

// Baked light is stored as 8-bit images on a log curve (see build.py). This undoes it.
vec3 unpack(vec3 e) { return (exp(e*LOG_RANGE) - 1.)/LOG_GAIN; }
