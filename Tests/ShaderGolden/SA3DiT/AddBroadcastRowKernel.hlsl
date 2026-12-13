struct Uniforms
{
    uint u0;
    uint u1;
    uint u2;
    uint u3;
    uint width;
    uint height;
};

cbuffer UniformsCB : register(b0)
{
    Uniforms uniforms;
};

RWStructuredBuffer<float> buffer0 : register(u0);
StructuredBuffer<float> buffer1 : register(t1);

[numthreads(8, 8, 1)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    uint2 gid = threadId.xy;
    if (gid.x >= uniforms.width || gid.y >= uniforms.height)
        return;
    uint t0 = (uniforms.u2 - uniforms.u1);
    uint t1 = (gid.y / t0);
    uint t2 = ((((t1 * uniforms.u2) + (uniforms.u1 + (gid.y % t0))) * uniforms.u0) + gid.x);
    buffer0[t2] = (buffer0[t2] + buffer1[((t1 * uniforms.u3) + gid.x)]);
}
