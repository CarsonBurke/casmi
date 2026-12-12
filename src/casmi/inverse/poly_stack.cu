// Bounded postorder stack, with five live dual numbers for the signed tree library.
// Program order is the only address needed to replay the multiplication tape.
struct Stack {
    Pair a,b,c,d,e;
    __device__ inline void push(Pair p) {
        e=d; d=c; c=b; b=a; a=p;
    }
    __device__ inline Pair pop() {
        Pair head=a;
        a=b; b=c; c=d; d=e;
        return head;
    }
};

__device__ inline Pair combine(Pair u, Pair v) {
    return {mul(u.a,v.a),add(mul(u.b,v.a),mul(u.a,v.b))};
}

extern "C" __global__ void stack_forward(
    const C *phase, const float *charge, const float *keep, const int *parent,
    const int *children, const int *size, C *out, Pair *tape, int length, int nf) {
    const int r=blockIdx.y, f=blockIdx.x*blockDim.x+threadIdx.x;
    if (f>=nf) return;
    Stack stack{};
    const int base=r*length;
    C sum={0,0};
    int step=base;
    for (int i=0; i<size[r]; ++i) {
        C z=phase[(base+i)*nf+f];
        Pair v={z,scale(z,charge[base+i])};
        for (int n=children[base+i]; n>0; --n) {
            Pair child=stack.pop();
            if (tape) {
                tape[2*step*nf+f]=v;
                tape[(2*step+1)*nf+f]=child;
                ++step;
            }
            v=combine(v,child);
        }
        bool active=parent[base+i]>=0;
        float k=active?keep[base+i]:0;
        sum=add(sum,scale(v.b,1.f-k));
        if (active) stack.push({add({1.f-k,0},scale(v.a,k)),scale(v.b,k)});
    }
    out[r*nf+f]=sum;
}

// Reductions are in warps even when the last frequency tile has unused lanes.
__device__ inline float warp_reduce(float x) {
    for (int j=16; j; j/=2) x+=__shfl_down_sync(0xffffffffu,x,j);
    return x;
}

extern "C" __global__ void stack_backward(
    const C *phase, const float *charge, const float *keep, const int *parent,
    const int *children, const int *size, const C *grad, const Pair *tape, float2 *partial, C *dz,
    int length, int nf) {
    int r=blockIdx.y, lane=threadIdx.x, offset=blockIdx.x*blockDim.x+lane;
    if ((offset & ~31)>=nf) return;
    int f=min(offset,nf-1);
    C dy=offset<nf?grad[r*nf+f]:C{0,0};
    int base=r*length, tiles=(nf+31)/32;
    // Exactly one root in a nonempty molecular schedule.
    int step=base+size[r]-1;
    Stack stack{};
    for (int i=length-1; i>=0; --i) {
        int row=base+i;
        if (i>=size[r]) {
            if (dz && offset<nf) dz[row*nf+f]={0,0};
            if ((lane&31)==0) partial[row*tiles+offset/32]={0,0};
            continue;
        }
        C z=phase[row*nf+f];
        float q=charge[row], k=keep[row];
        Pair primal={z,scale(z,q)};
        bool active=parent[row]>=0;
        Pair ds=active?stack.pop():Pair{};
        Pair dv=active?Pair{scale(ds.a,k),add(scale(ds.b,k),scale(dy,1.f-k))}:Pair{C{0,0},dy};
        int count=children[row];
        for (int n=0; n<count; ++n) {
            --step;
            Pair up=tape[2*step*nf+f];
            Pair child=tape[(2*step+1)*nf+f];
            if (n==0) primal=combine(up,child);
            stack.push({add(pull(dv.a,up.a),pull(dv.b,up.b)),pull(dv.b,up.a)});
            dv={add(pull(dv.a,child.a),pull(dv.b,child.b)),pull(dv.b,child.a)};
        }
        float dk=active ? dot(ds.a,sub(primal.a,{1.f,0}))+dot(sub(ds.b,dy),primal.b) : 0;
        float dcharge=warp_reduce(dot(dv.b,z));
        float dedge=warp_reduce(dk);
        if ((lane&31)==0) partial[row*tiles+offset/32]={dcharge,dedge};
        if (dz && offset<nf) dz[row*nf+f]=add(dv.a,scale(dv.b,q));
    }
}
