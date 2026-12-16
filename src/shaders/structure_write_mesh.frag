
#version 450
#extension GL_ARB_separate_shader_objects : enable


layout(location = 0) in  vec4 fragColor;
layout(location = 1) flat in int prim_id ;

layout (binding = 1) buffer storageBbuffer
{
  float val[]; 
} ;

layout(location = 0)  out vec4 outColor;

void main() {
   
        outColor = fragColor;

}