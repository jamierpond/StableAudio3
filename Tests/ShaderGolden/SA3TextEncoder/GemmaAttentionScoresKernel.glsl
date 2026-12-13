#version 450

layout(std140, set = 0, binding = 16) uniform Uniforms
{
    uint u0;
    uint u1;
    uint u2;
    uint u3;
    float u4;
    float u5;
    uint width;
    uint height;
    uint depth;
} uniforms;

layout(std430, set = 0, binding = 0) readonly buffer Buffer0
{
    float buffer0[];
};
layout(std430, set = 0, binding = 1) readonly buffer Buffer1
{
    float buffer1[];
};
layout(std430, set = 0, binding = 2) readonly buffer Buffer2
{
    uint buffer2[];
};
layout(std430, set = 0, binding = 3) buffer Buffer3
{
    float buffer3[];
};

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

void main()
{
    uvec3 gid = gl_GlobalInvocationID.xyz;
    if (gid.x >= uniforms.width || gid.y >= uniforms.height || gid.z >= uniforms.depth)
        return;
    float v0 = 0.0;
    uint v1 = 0u;
    while (v1 < uniforms.u1)
    {
        v0 = (v0 + (buffer0[((((gid.y * uniforms.u0) + gid.z) * uniforms.u1) + v1)] * buffer1[(((((((gid.y / uniforms.u3) * uniforms.u3) + gid.x) * uniforms.u0) + gid.z) * uniforms.u1) + v1)]));
        v1 = (v1 + 1u);
    }
    uint t0 = ((gid.y * uniforms.u0) + gid.z);
    uint t1 = (gid.y / uniforms.u3);
    buffer3[((t0 * uniforms.u2) + gid.x)] = ((uniforms.u5 * tanh(((v0 * uniforms.u4) / uniforms.u5))) + ((gid.x < buffer2[t1]) ? 0.0 : -1e+09));
}
