struct Uniforms
{
    float u0;
    float u1;
    float u2;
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
    uint t0 = (gid.y * (uniforms.u3 * 2u));
    float t1 = ((buffer1[gid.y] * exp((((float(gid.x) / uniforms.u2) * (uniforms.u1 - uniforms.u0)) + uniforms.u0))) * 6.2831855);
    buffer0[(t0 + gid.x)] = cos(t1);
    buffer0[((t0 + uniforms.u3) + gid.x)] = sin(t1);
}
