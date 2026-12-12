// The phase table indexes the immutable atom vocabulary. A cut adds one signed
// hydrogen transfer to the parent side and the opposite shift to the child.
__device__ inline C transfer(C h, float2 ab) {
    return {1.f+(h.x-1.f)*(ab.x+ab.y),h.y*(ab.x-ab.y)};
}

extern "C" __global__ void move_forward(
    const C *phase, const int *mass, const float *charge, const float *keep,
    const int *children, const int *size, const float2 *exchange, const C *hydrogen,
    C *out, Pair *tape, int length, int nf) {
    const int r=blockIdx.y, f=blockIdx.x*blockDim.x+threadIdx.x;
    if (f>=nf) return;
    const C h=hydrogen[f];
    const int start=r*length, root=start+size[r]-1;
    Stack stack{};
    C sum={0,0};
    int step=start;
    for (int row=start; row<=root; ++row) {
        C z=phase[mass[row]*nf+f];
        Pair v={z,scale(z,charge[row])};
        for (int n=children[row]; n>0; --n) {
            Pair child=stack.pop();
            if (tape) {
                tape[2*step*nf+f]=v;
                tape[(2*step+1)*nf+f]=child;
                ++step;
            }
            v=combine(v,child);
        }
        if (row==root) {
            sum=add(sum,v.b);
        } else {
            float k=keep[row];
            C m=transfer(h,exchange[row]);
            sum=add(sum,scale(pull(v.b,m),1.f-k));
            stack.push({add(scale(m,1.f-k),scale(v.a,k)),scale(v.b,k)});
        }
    }
    out[r*nf+f]=sum;
}

extern "C" __global__ void move_backward(
    const C *phase, const int *mass, const float *charge, const float *keep,
    const int *children, const int *size, const float2 *exchange, const C *hydrogen,
    const C *grad, const Pair *tape, float4 *partial, int length, int nf) {
    int r=blockIdx.y, lane=threadIdx.x, offset=blockIdx.x*blockDim.x+lane;
    if ((offset & ~31)>=nf) return;
    int f=min(offset,nf-1);
    const C h=hydrogen[f];
    C dy=offset<nf?grad[r*nf+f]:C{0,0};
    int start=r*length, tiles=(nf+31)/32;
    int root=start+size[r]-1, step=root;
    Stack stack{};
    for (int row=start+length-1; row>=start; --row) {
        if (row>root) {
            if ((lane&31)==0) partial[row*tiles+offset/32]={0,0,0,0};
            continue;
        }
        C z=phase[mass[row]*nf+f];
        float k=keep[row];
        C m=transfer(h,exchange[row]);
        Pair primal={z,scale(z,charge[row])};
        bool active=row<root;
        Pair ds=active?stack.pop():Pair{};
        C cut=mul(dy,m);
        Pair dv=active?Pair{scale(ds.a,k),add(scale(ds.b,k),scale(cut,1.f-k))}:Pair{C{0,0},dy};
        int count=children[row];
        for (int n=0; n<count; ++n) {
            --step;
            Pair up=tape[2*step*nf+f];
            Pair child=tape[(2*step+1)*nf+f];
            if (n==0) primal=combine(up,child);
            stack.push({add(pull(dv.a,up.a),pull(dv.b,up.b)),pull(dv.b,up.a)});
            dv={add(pull(dv.a,child.a),pull(dv.b,child.b)),pull(dv.b,child.a)};
        }
        float dk=active ? dot(ds.a,sub(primal.a,m))+dot(sub(ds.b,cut),primal.b) : 0;
        C dm=active ? scale(add(ds.a,pull(primal.b,dy)),1.f-k) : C{0,0};
        float4 d={warp_reduce(dot(dv.b,z)),warp_reduce(dk),
            warp_reduce(dm.x*(h.x-1.f)+dm.y*h.y),warp_reduce(dm.x*(h.x-1.f)-dm.y*h.y)};
        if ((lane&31)==0) partial[row*tiles+offset/32]=d;
    }
}
