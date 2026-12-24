in float shine; out vec4 o;
void main(){ float r = length(gl_PointCoord - .5)*2.; o = vec4(vec3(1., .93, .78)*shine*.46*exp(-r*r*2.2), 0.); }
