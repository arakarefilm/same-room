// Sun entering through the left window: joinery, leaves and the flying bird. Scene, shaft and dust read the same light from here.
uniform float t, bird; uniform vec3 to_sun;

// side silhouette of the flying bird: body, head, tail and two flapping wings (flight direction -x, wingspan ~1)
float bird_dist(vec2 e, float f){
  float d = length((e - vec2(0., .02*e.x))*vec2(1., 3.4)) - .5;
  d = min(d, length(e - vec2(-.47, .05)) - .125);
  d = min(d, max(abs(e.y) - .05 - .1*(e.x - .4), max(.3 - e.x, e.x - .82)));
  for(int i = 0; i < 2; i++){
    float a = f*(i == 0 ? 1. : .8) + (i == 0 ? .18 : -.05); vec2 w = e - vec2(-.08 + .1*float(i), .04), ax = normalize(vec2(.42, a));
    float u = dot(w, ax), v = dot(w, vec2(-ax.y, ax.x)), L = .3 + abs(a)*1.05; d = min(d, max(abs(v) - .40*(1. - .85*u/L), max(-u, u - L))); }
  return d; }

// projects a point along the sun direction onto the window plane (y, z); s: distance to the window
vec2 to_window(vec3 P, out float s){ s = (P.x + 2.8)/to_sun.x; return P.yz - to_sun.yz*s; }

// 0: light passes, 1: a leaf blocks it. n: number of layers
float leaves(vec2 q, float s, int n){
  float yu = .030 + .021*s, k = 0.; vec2 wind = vec2(sin(t*.52) + .5*sin(t*1.13 + 1.), .4*sin(t*.71 + 2.) + .3*sin(t*1.47));
  for(int i = 0; i < n; i++){
    float ol = .19 + .07*float(i); vec2 g = turn(.5 + float(i)*.9)*(q + wind*(.012 + .01*float(i)) + float(i)*3.7); ivec2 h = ivec2(floor(g/ol));
    for(int y = -1; y <= 1; y++) for(int x = -1; x <= 1; x++){
      ivec2 c = h + ivec2(x, y); vec3 r = h33(ivec3(c, i)); if(r.z < .42) continue;
      vec2 m = (vec2(c) + .2 + .6*r.xy)*ol; float a = r.x*6.28 + .22*sin(t*(.8 + r.y) + r.z*20.); vec2 e = turn(a)*(g - m); float L = ol*(.42 + .2*r.y);
      k = max(k, smoothstep(yu, -yu, length(e*vec2(1., 2.3 + 1.2*abs(e.x)/L)) - L*.52)); } }
  float branch = smoothstep(yu*1.2, 0., abs(q.y - 1.95 - .16*sin(q.x*1.7 + 1.) - .02*wind.x) - .012), ku = 0.;
  if(bird > -.5 && bird < 1.5){ vec2 m = vec2(mix(-1.1, -4.8, bird), 1.70 + .22*bird + .07*sin(bird*7.)); float yk = .03 + .006*s; ku = smoothstep(yk, -yk, bird_dist((q - m)*vec2(1., 1.1)/.40, sin(t*30.))*.40); }
  float field = smoothstep(-.35, .35, noise2(q*1.15 + vec2(4., 1.) + wind*.02) - .36 + .25*smoothstep(1.2, 2.2, q.y));
  return max(max(k*field, branch*.7), ku); }

// window opening and joinery: 1 is light passing through the glass
float glass(vec2 q, float s){
  float yu = .012 + .010*s, a = smoothstep(-yu, yu, min(q.x + 4.25, -1.65 - q.x))*smoothstep(-yu, yu, min(q.y - .95, 2.4 - q.y));
  for(int i = 1; i < 4; i++) a *= 1. - smoothstep(yu, -yu, abs(q.x - mix(-4.25, -1.65, float(i)/4.)) - .020);
  return a*(1. - smoothstep(yu, -yu, abs(q.y - 1.72) - .020)); }

// screen (0..1, top to bottom) -> ray: (x, 1, z) per unit of forward travel
vec3 isin(vec2 p){ return vec3((p.x - .5)*1.285714, 1., (.5 - p.y)*.7232143 - .1685); }
