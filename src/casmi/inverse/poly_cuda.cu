// Each lane owns a frequency. Vertices are scheduled in child-before-parent order.
// No frequency interacts with another until the reductions for the parameter VJPs.
using C = float2;
struct Pair { C a, b; };

__device__ inline C add(C a, C b) { return {a.x+b.x, a.y+b.y}; }
__device__ inline C sub(C a, C b) { return {a.x-b.x, a.y-b.y}; }
__device__ inline C scale(C a, float k) { return {a.x*k, a.y*k}; }
__device__ inline C mul(C a, C b) {
    return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x};
}
__device__ inline C pull(C a, C b) {
    // VJP for the first argument of complex multiplication.
    return {a.x*b.x+a.y*b.y, a.y*b.x-a.x*b.y};
}
__device__ inline float dot(C a, C b) { return a.x*b.x+a.y*b.y; }

extern "C" __global__ void forward(
    const C *phase, const float *charge, const float *keep, const int *parent,
    C *out, Pair *store, int length, int nf) {
    extern __shared__ Pair scratch[];
    int lane = threadIdx.x, stride = blockDim.x, r = blockIdx.y;
    int f = blockIdx.x*stride+lane;
    if (f >= nf) return;
    Pair *v = scratch+lane;
    int base = r*length;
    for (int i=0; i<length; ++i) {
        C z = phase[(base+i)*nf+f];
        v[i*stride] = {z, scale(z, charge[base+i])};
    }
    C total = {0.f,0.f};
    for (int i=0; i<length; ++i) {
        const Pair child = v[i*stride];
        int j = parent[base+i];
        if (j <= i || j >= length) {
            total = add(total, child.b);
            continue;
        }
        const Pair up = v[j*stride];
        if (store) {
            store[2*(base+i)*nf+f] = up;
            store[(2*(base+i)+1)*nf+f] = child;
        }
        float k = keep[base+i];
        C branch = add({1.f-k,0},scale(child.a,k));
        v[j*stride] = {mul(up.a,branch),add(mul(up.b,branch),scale(mul(up.a,child.b),k))};
        total = add(total,scale(child.b,1.f-k));
    }
    out[r*nf+f] = total;
}

__device__ inline float sum_lanes(float x) {
    unsigned mask = blockDim.x==32 ? 0xffffffffu : 0xffffu;
    for (int offset=blockDim.x/2; offset>0; offset/=2)
        x += __shfl_down_sync(mask,x,offset);
    return x;
}

extern "C" __global__ void backward(
    const C *phase, const float *charge, const float *keep, const int *parent,
    const C *grad, const Pair *store, float2 *partial, C *dz, int length, int nf) {
    extern __shared__ Pair scratch[];
    int lane = threadIdx.x, stride = blockDim.x, r = blockIdx.y;
    int f = blockIdx.x*stride+lane;
    Pair *v = scratch+lane;
    int base = r*length;
    C dy = f<nf ? grad[r*nf+f] : C{0,0};
    for (int i=length-1; i>=0; --i) {
        int j = parent[base+i];
        float dk = 0;
        if (j <= i || j >= length) {
            v[i*stride] = {C{0,0}, dy};
        } else if (f<nf) {
            const Pair up = store[2*(base+i)*nf+f];
            const Pair child = store[(2*(base+i)+1)*nf+f];
            const Pair dv = v[j*stride];
            float k = keep[base+i];
            C branch = add({1.f-k,0},scale(child.a,k));
            C dr = add(pull(dv.a,up.a),pull(dv.b,up.b));
            C ds = pull(dv.b,up.a);
            v[j*stride] = {add(pull(dv.a,branch),scale(pull(dv.b,child.b),k)),pull(dv.b,branch)};
            v[i*stride] = {scale(dr,k),add(scale(ds,k),scale(dy,1.f-k))};
            dk = dot(dr,sub(child.a,{1.f,0})) + dot(sub(ds,dy),child.b);
        }
        float edge = sum_lanes(dk);
        if (lane==0) partial[(base+i)*gridDim.x+blockIdx.x].y = edge;
    }
    for (int i=0; i<length; ++i) {
        float dq = 0;
        if (f<nf) {
            const Pair d = v[i*stride];
            dq = dot(d.b,phase[(base+i)*nf+f]);
            if (dz) dz[(base+i)*nf+f] = add(d.a,scale(d.b,charge[base+i]));
        }
        float site = sum_lanes(dq);
        if (lane==0) partial[(base+i)*gridDim.x+blockIdx.x].x = site;
    }
}
