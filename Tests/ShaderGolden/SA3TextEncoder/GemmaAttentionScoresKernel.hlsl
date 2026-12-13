struct Uniforms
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
};

cbuffer UniformsCB : register(b0)
{
    Uniforms uniforms;
};

StructuredBuffer<float> buffer0 : register(t0);
StructuredBuffer<float> buffer1 : register(t1);
StructuredBuffer<uint> buffer2 : register(t2);
RWStructuredBuffer<float> buffer3 : register(u3);

[numthreads(4, 4, 4)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    uint3 gid = threadId.xyz;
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
