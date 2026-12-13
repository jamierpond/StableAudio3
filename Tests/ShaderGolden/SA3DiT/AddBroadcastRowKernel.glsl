#version 450

layout(std140, set = 0, binding = 16) uniform Uniforms
{
    uint u0;
    uint u1;
    uint u2;
    uint u3;
    uint width;
    uint height;
} uniforms;

layout(std430, set = 0, binding = 0) buffer Buffer0
{
    float buffer0[];
};
layout(std430, set = 0, binding = 1) readonly buffer Buffer1
{
    float buffer1[];
};

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

void main()
{
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= uniforms.width || gid.y >= uniforms.height)
        return;
    uint t0 = (uniforms.u2 - uniforms.u1);
    uint t1 = (gid.y / t0);
    uint t2 = ((((t1 * uniforms.u2) + (uniforms.u1 + (gid.y % t0))) * uniforms.u0) + gid.x);
    buffer0[t2] = (buffer0[t2] + buffer1[((t1 * uniforms.u3) + gid.x)]);
}
