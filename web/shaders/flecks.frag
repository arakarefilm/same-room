in float glow; out vec4 color;
void main() { float r = length(gl_PointCoord - .5)*2.; color = vec4(vec3(1., .93, .78)*glow*.46*exp(-r*r*2.2), 0.); }
