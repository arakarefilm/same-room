// The camera never moves, so where a pixel sits in the room is its ray times its distance.
// Only the inverse distance is stored: 12 bits, split over red and green.
uniform vec4 rays;   // left, right, top, bottom slope of the view

vec3 along(vec2 p, float d) { return vec3(mix(rays.x, rays.y, p.x)*d, d - 5.2, 1.5 + mix(rays.z, rays.w, p.y)*d); }

vec3 place(sampler2D map, vec2 p) {
  vec2 e = floor(texture(map, p).rg*255. + .5);
  float inverse = (e.r*16. + floor(e.g/16.))/4095.*NEAR_RANGE;
  return along(p, 1./max(inverse, .05));
}
