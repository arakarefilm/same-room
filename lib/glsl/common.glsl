// Common shader pieces: randomness, noise, color, shape.
#define PI 3.14159265358979
#define TAU 6.28318530717959
#define sat(x) clamp(x, 0., 1.)

// --- integer-based random: gives the same result on every GPU
uint pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u; return (w >> 22u) ^ w; }
uvec3 pcg3(uvec3 v){ v = v*1664525u + 1013904223u; v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; v ^= v >> 16u; v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; return v; }
float h11(uint n){ return float(pcg(n))*(1./4294967296.); }
float h12(ivec2 p){ return float(pcg(uint(p.x) + pcg(uint(p.y))))*(1./4294967296.); }
vec3 h33(ivec3 p){ return vec3(pcg3(uvec3(p)))*(1./4294967296.); }
vec3 h32(ivec2 p){ return h33(ivec3(p, 17)); }
float h13(ivec3 p){ return h33(p).x; }

// --- flowing random (path tracing, dither)
uint _seed_state;
void seed_rng(ivec2 p, int k){ _seed_state = pcg(uint(p.x) + pcg(uint(p.y) + pcg(uint(k)))); }
float rnd(){ _seed_state = _seed_state*747796405u + 2891336453u; uint w = ((_seed_state >> ((_seed_state >> 28u) + 4u)) ^ _seed_state)*277803737u; return float((w >> 22u) ^ w)*(1./4294967296.); }
vec2 rnd2(){ return vec2(rnd(), rnd()); }

float ign(vec2 p){ return fract(52.9829189*fract(dot(p, vec2(.06711056, .00583715)))); }

// --- noise
float noise2(vec2 x){ ivec2 i = ivec2(floor(x)); vec2 f = fract(x); vec2 u = f*f*f*(f*(f*6. - 15.) + 10.);
  return mix(mix(h12(i), h12(i + ivec2(1,0)), u.x), mix(h12(i + ivec2(0,1)), h12(i + ivec2(1,1)), u.x), u.y); }
float noise3(vec3 x){ ivec3 i = ivec3(floor(x)); vec3 f = fract(x); vec3 u = f*f*f*(f*(f*6. - 15.) + 10.);
  return mix(mix(mix(h13(i), h13(i + ivec3(1,0,0)), u.x), mix(h13(i + ivec3(0,1,0)), h13(i + ivec3(1,1,0)), u.x), u.y),
             mix(mix(h13(i + ivec3(0,0,1)), h13(i + ivec3(1,0,1)), u.x), mix(h13(i + ivec3(0,1,1)), h13(i + ivec3(1,1,1)), u.x), u.y), u.z); }
float fbm2(vec2 p, int n){ float a = .5, s = 0.; mat2 m = mat2(1.6, 1.2, -1.2, 1.6); for(int i = 0; i < n; i++){ s += a*noise2(p); p = m*p + 7.3; a *= .5; } return s; }
float fbm3(vec3 p, int n){ float a = .5, s = 0.; for(int i = 0; i < n; i++){ s += a*noise3(p); p = p.yzx*2.03 + 5.7; a *= .5; } return s; }

// --- transforms, shape helpers
mat2 turn(float a){ float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float smin(float a, float b, float k){ float h = max(k - abs(a - b), 0.)/k; return min(a, b) - h*h*k*.25; }
float smax(float a, float b, float k){ return -smin(-a, -b, k); }
float soft_step(float a, float b, float x){ return smoothstep(a, b, x); }

// --- color
float light_up(vec3 c){ return dot(c, vec3(.2126, .7152, .0722)); }
vec3 srgb(vec3 c){ return mix(12.92*c, 1.055*pow(max(c, 0.), vec3(1./2.4)) - .055, step(.0031308, c)); }
vec3 linear(vec3 c){ return mix(c/12.92, pow((c + .055)/1.055, vec3(2.4)), step(.04045, c)); }
vec3 blackbody(float K){ // approximate color, 1000-40000 K
  float t = K/100.; vec3 c;
  c.r = t <= 66. ? 1. : sat(1.292936*pow(t - 60., -.1332047));
  c.g = t <= 66. ? sat(.3900816*log(t) - .6318414) : sat(1.1298909*pow(t - 60., -.0755148));
  c.b = t >= 66. ? 1. : (t <= 19. ? 0. : sat(.5432068*log(t - 10.) - 1.1962541));
  return linear(c); }

// AgX (Troy Sobotka) approximate curve: bright colors go to white without clipping
vec3 agx(vec3 v, float saturated, float power){
  const mat3 g = mat3(.842479062253094, .0423282422610123, .0423756549057051, .0784335999999992, .878468636469772, .0784336, .0792237451477643, .0791661274605434, .879142973793104);
  const mat3 gi = mat3(1.19687900512017, -.0528968517574562, -.0529716355144438, -.0980208811401368, 1.15190312990417, -.0980434501171241, -.0990297440797205, -.0989611768448433, 1.15107367264116);
  v = g*max(v, 0.); v = clamp(log2(max(v, 1e-10)), -12.47393, 4.026069); v = (v + 12.47393)/(16.5);
  vec3 x2 = v*v, x4 = x2*x2;
  v = 15.5*x4*x2 - 40.14*x4*v + 31.96*x4 - 6.868*x2*v + .4298*x2 + .1191*v - .00232;
  v = pow(max(v, 0.), vec3(power)); float l = light_up(v); v = l + saturated*(v - l);
  v = gi*v; return pow(max(v, 0.), vec3(2.2)); }
vec3 aces(vec3 c){ // Hill fit
  const mat3 a = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777);
  const mat3 b = mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602);
  c = a*c; c = (c*(c + .0245786) - .000090537)/(c*(.983729*c + .432951) + .238081); return sat(b*c); }
