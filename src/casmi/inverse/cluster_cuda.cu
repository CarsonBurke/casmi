// One warp evaluates an instruction stream on 32 independent frequencies.
// A register index is private to a lane. Tangents use the same slot layout
// backwards, with first-write flags emitted at the two forward last uses.
using Word = unsigned long long;

__device__ inline Pair plus(Pair x, Pair y) { return {add(x.a, y.a), add(x.b, y.b)}; }
__device__ inline Pair adjoint(Pair d, Pair v) {
    return {add(pull(d.a, v.a), pull(d.b, v.b)), pull(d.b, v.a)};
}
__device__ inline Pair times(Pair x, Pair y) {
    return {mul(x.a, y.a), add(mul(x.b, y.a), mul(x.a, y.b))};
}

extern "C" __global__ void cluster_forward(const C* phase, const int* mass, const float* charge,
                                           const float* keep, const float2* rates, const C* hydrogen,
                                           const Word* code, const int2* ranges, C* output, Pair* tape,
                                           int length, int nf, int saved) {
    extern __shared__ Pair workspace[];
    const int row = blockIdx.y, lane = threadIdx.x, f = blockIdx.x * 32 + lane;
    if (f >= nf) return;
    Pair* r = workspace + lane;
    const int2 range = ranges[row];
    const C h = hydrogen[f];
    C total = {0, 0};
    int write = row * saved;
    for (int j = range.x; j < range.y; ++j) {
        const Word ins = code[j];
        const int op = ins & 15, a = (ins >> 16) & 255, b = (ins >> 24) & 255;
        Pair z{};
        if (op >= 6) {
            Pair x = r[32 * a], y = r[32 * b];
            z = op == 6 ? times(x, y) : plus(x, y);
        } else if (op == 1) {
            int i = row * length + a;
            C atom = phase[mass[i] * nf + f];
            z = {atom, scale(atom, charge[i])};
        } else {
            int edge = row * 2 * length + a;
            float p = keep[edge];
            if (op <= 3) {
                float2 ab = rates[edge];
                float sign = op == 2 ? -1.f : 1.f;
                z.a = scale({1 + (h.x - 1) * (ab.x + ab.y), sign * h.y * (ab.x - ab.y)}, 1 - p);
            } else
                z.a.x = op == 4 ? p : 1 - p;
        }
        if (ins & 16)
            total = add(total, z.b);
        else
            r[32 * ((ins >> 8) & 255)] = z;
        if (tape && (ins & 32)) tape[(write++) * nf + f] = z;
    }
    output[row * nf + f] = total;
}

__device__ inline float reduce32(float value) {
#pragma unroll
    for (int step = 16; step; step /= 2) value += __shfl_down_sync(0xffffffffu, value, step);
    return value;
}

extern "C" __global__ void cluster_backward(const C* phase, const int* mass, const float* charge,
                                            const float* keep, const float2* rates, const C* hydrogen,
                                            const Word* code, const int2* ranges, const C* grad,
                                            const Pair* tape, float4* partial, int length, int nf,
                                            int saved) {
    extern __shared__ Pair workspace[];
    int row = blockIdx.y, lane = threadIdx.x, offset = blockIdx.x * 32 + lane;
    int f = min(offset, nf - 1);
    const C h = hydrogen[f];
    const int2 range = ranges[row];
    const Pair start = {C{0, 0}, offset < nf ? grad[row * nf + f] : C{0, 0}};
    Pair* r = workspace + lane;
    const Pair* values = tape + row * saved * nf + f;
    const int stride = gridDim.x;
    float4* p = partial + (row * 2 * length) * stride + blockIdx.x;
    for (int j = range.y - 1; j >= range.x; --j) {
        const Word ins = code[j];
        const int op = ins & 15, a = (ins >> 16) & 255, b = (ins >> 24) & 255;
        Pair d = (ins & 16) ? start : r[32 * ((ins >> 8) & 255)];
        if (op >= 6) {
            Pair da = d, db = d;
            if (op == 6) {
                da = adjoint(d, values[(ins >> 48) * nf]);
                db = adjoint(d, values[((ins >> 32) & 65535) * nf]);
            }
            // Reverse the forward use order, including a possible square.
            r[32 * b] = (ins & 128) ? db : plus(r[32 * b], db);
            r[32 * a] = (ins & 64) ? da : plus(r[32 * a], da);
        } else if (op == 1) {
            float dq = reduce32(dot(d.b, phase[mass[row * length + a] * nf + f]));
            if (!lane) p[a * stride].x = dq;
        } else {
            int edge = row * 2 * length + a;
            float dp, da = 0, db = 0;
            if (op <= 3) {
                const float sign = op == 2 ? -1.f : 1.f;
                float2 ab = rates[edge];
                C m = {1 + (h.x - 1) * (ab.x + ab.y), sign * h.y * (ab.x - ab.y)};
                dp = -dot(d.a, m);
                C t = scale(d.a, 1 - keep[edge]);
                da = reduce32(t.x * (h.x - 1) + sign * t.y * h.y);
                db = reduce32(t.x * (h.x - 1) - sign * t.y * h.y);
            } else
                dp = op == 4 ? d.a.x : -d.a.x;
            dp = reduce32(dp);
            if (!lane) {
                float4& z = p[a * stride];
                z.y += dp;
                z.z += da;
                z.w += db;
            }
        }
    }
}
