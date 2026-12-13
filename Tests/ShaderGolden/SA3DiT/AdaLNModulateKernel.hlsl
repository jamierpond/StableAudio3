struct Uniforms
{
    uint u0;
    uint u1;
    uint u2;
    uint u3;
    uint u4;
    uint u5;
    uint width;
    uint height;
};

cbuffer UniformsCB : register(b0)
{
    Uniforms uniforms;
};

StructuredBuffer<float> buffer0 : register(t0);
StructuredBuffer<float> buffer1 : register(t1);
StructuredBuffer<float> buffer2 : register(t2);
RWStructuredBuffer<float> buffer3 : register(u3);

[numthreads(8, 8, 1)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    uint2 gid = threadId.xy;
    if (gid.x >= uniforms.width || gid.y >= uniforms.height)
        return;
    uint t0 = ((gid.y * uniforms.u0) + gid.x);
    uint t1 = (gid.y / uniforms.u1);
    buffer3[t0] = ((buffer0[t0] * (1.0 + buffer1[(((t1 * uniforms.u2) + uniforms.u4) + gid.x)])) + buffer2[(((t1 * uniforms.u3) + uniforms.u5) + gid.x)]);
}
