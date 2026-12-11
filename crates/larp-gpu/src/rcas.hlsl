// RCAS filter adapted from AMD FidelityFX FSR 1 (ffx_fsr1.h).
// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
// https://github.com/GPUOpen-Effects/FidelityFX-FSR/blob/master/ffx-fsr/ffx_fsr1.h

Texture2D<float4> RcasInput : register(t0);
RWTexture2D<float4> RcasOutput : register(u0);

cbuffer RcasConstants : register(b0)
{
    float amount;
    uint width;
    uint height;
    uint padding;
};

float max3(float3 x) { return max(x.r, max(x.g, x.b)); }
float min3(float3 x) { return min(x.r, min(x.g, x.b)); }
float lum(float3 x) { return dot(x, float3(0.5, 1.0, 0.5)); }

float3 encodeColor(float3 x)
{
#if RCAS_INPUT_HDR
    return x / (1.0 + max3(x));
#else
    return saturate(x);
#endif
}

float3 decodeColor(float3 x)
{
    x = saturate(x);
#if RCAS_INPUT_HDR
    return x / max(1.0 / 32768.0, 1.0 - max3(x));
#else
    return x;
#endif
}

float3 sampleColor(int2 p)
{
    p = clamp(p, int2(0, 0), int2(width, height) - 1);
    return RcasInput.Load(int3(p, 0)).rgb;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;

    int2 p = int2(id.xy);
    float4 center = RcasInput.Load(int3(p, 0));
    float3 n = sampleColor(p + int2(0, -1));
    float3 w = sampleColor(p + int2(-1, 0));
    float3 e = sampleColor(p + int2(1, 0));
    float3 s = sampleColor(p + int2(0, 1));
    float3 c = center.rgb;
#if RCAS_INPUT_HDR
    // Preserve signed, nonfinite and extreme HDR samples instead of clipping.
    if (!all(isfinite(n)) || !all(isfinite(w)) || !all(isfinite(e)) ||
        !all(isfinite(s)) || !all(isfinite(c)) ||
        min3(min(min(n, w), min(min(e, s), c))) < 0.0 ||
        max3(max(max(n, w), max(max(e, s), c))) > 32767.0)
    {
        RcasOutput[id.xy] = center;
        return;
    }
#endif
    n = encodeColor(n); w = encodeColor(w); e = encodeColor(e);
    s = encodeColor(s); c = encodeColor(c);

    float3 low = min(min(n, w), min(e, s));
    float3 high = max(max(n, w), max(e, s));
    float3 darkLimit = -min(low, c) / max(4.0 * high, 1e-6);
    float3 lightLimit = (max(high, c) - 1.0) / max(4.0 * (1.0 - low), 1e-6);
    float weight = clamp(max3(max(darkLimit, lightLimit)), -0.1875, 0.0) * saturate(amount);

    // Optional RCAS denoise weighting.
    float ln = lum(n), lw = lum(w), le = lum(e), ls = lum(s), lc = lum(c);
    float lo = min(min(ln, lw), min(min(le, ls), lc));
    float hi = max(max(ln, lw), max(max(le, ls), lc));
    float noise = saturate(abs(0.25 * (ln + lw + le + ls) - lc) / max(hi - lo, 1e-6));
    weight *= 1.0 - 0.5 * noise;
    if (weight == 0.0)
    {
        RcasOutput[id.xy] = center;
        return;
    }

    float3 sharpened = (c + weight * (n + w + e + s)) / (1.0 + 4.0 * weight);
    RcasOutput[id.xy] = float4(decodeColor(sharpened), center.a);
}
