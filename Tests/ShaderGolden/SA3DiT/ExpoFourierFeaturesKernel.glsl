#version 450

layout(std140, set = 0, binding = 16) uniform Uniforms
{
    float u0;
    float u1;
    float u2;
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
    uint t0 = (gid.y * (uniforms.u3 * 2u));
    float t1 = ((buffer1[gid.y] * exp((((float(gid.x) / uniforms.u2) * (uniforms.u1 - uniforms.u0)) + uniforms.u0))) * 6.2831855);
    buffer0[(t0 + gid.x)] = cos(t1);
    buffer0[((t0 + uniforms.u3) + gid.x)] = sin(t1);
}
