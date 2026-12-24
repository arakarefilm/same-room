in float shine; in float sharpness; out vec4 o; uniform vec3 paint_color;
void main(){ float r = length(gl_PointCoord - .5)*2.; o = vec4(paint_color*shine*mix(exp(-r*r*3.2)*step(r, 1.), smoothstep(1., .72, r), sharpness), 1.); }
