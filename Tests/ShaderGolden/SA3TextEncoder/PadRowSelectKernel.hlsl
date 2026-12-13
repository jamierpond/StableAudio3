struct Uniforms
{
    uint u0;
    uint u1;
    uint count;
};

cbuffer UniformsCB : register(b0)
{
    Uniforms uniforms;
};

StructuredBuffer<float> buffer0 : register(t0);
StructuredBuffer<float> buffer1 : register(t1);
StructuredBuffer<uint> buffer2 : register(t2);
RWStructuredBuffer<float> buffer3 : register(u3);

[numthreads(64, 1, 1)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    uint gid = threadId.x;
    if (gid >= uniforms.count)
        return;
    uint t0 = (gid / uniforms.u0);
    buffer3[gid] = (((t0 % uniforms.u1) < buffer2[(t0 / uniforms.u1)]) ? buffer0[gid] : buffer1[(gid % uniforms.u0)]);
}
