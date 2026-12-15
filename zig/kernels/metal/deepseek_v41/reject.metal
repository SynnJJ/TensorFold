// One full-vocabulary row per group. p and q are scaled logits, never probabilities.
// Same output buffer feeds the queued next pass and the host commit.
struct TfRejectArgs {
    ulong seed, pos;
    uint vocab, n;
    float t, qt;
    uint ids[16];
};
[[max_total_threads_per_threadgroup(1024)]] kernel void tf_dsv41_reject(
    constant TfRejectArgs& a [[buffer(0)]], device const float* p [[buffer(1)]],
    device const float* q [[buffer(2)]], device uint* out [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ps[32], qs[32];
    threadgroup uint ids[32];
    threadgroup float pm,qm,pt,qt;
    threadgroup uint keep;
    const bool bonus = r>=a.n;
    const uint v=a.vocab;
    p+=r*v;
    if(!bonus) q+=r*v;
    const ulong key=tf_key_base(a.seed,a.pos+r);
    if(!bonus){
        float mp=-INFINITY,mq=-INFINITY;
        for(uint i=tid;i<v;i+=1024) {
            mp=max(mp,p[i]);mq=max(mq,q[i]);
        }
        mp=simd_max(mp);mq=simd_max(mq);
        if(!lane){ps[sg]=mp;qs[sg]=mq;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            mp=simd_max(ps[lane]);mq=simd_max(qs[lane]);
            if(!lane){pm=mp;qm=mq;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sp=0,sq=0;
        for(uint i=tid;i<v;i+=1024){
            sp+=precise::exp((p[i]-pm)/a.t);
            sq+=precise::exp((q[i]-qm)/a.qt);
        }
        sp=simd_sum(sp);sq=simd_sum(sq);
        if(!lane){ps[sg]=sp;qs[sg]=sq;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            sp=simd_sum(ps[lane]);sq=simd_sum(qs[lane]);
            if(!lane){
                pt=sp;qt=sq;
                const uint id=a.ids[r];
                const float u=(float(tf_key_mix(key^0xdee13c3a5bba1021ul)>>40)+0.5f)*0x1p-24f;
                keep=precise::exp((p[id]-pm)/a.t)*sq >= u*precise::exp((q[id]-qm)/a.qt)*sp;
                if(keep) out[r]=id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(keep)return;
    }
    const ulong base=bonus?key:tf_key_mix(key^0x89969f883607318ful);
    float best=-INFINITY;
    uint bi=0xffffffffu;
    for(uint i=tid;i<v;i+=1024){
        float z;
        if(bonus) z=p[i]/a.t;
        else {
            const float m=precise::exp((p[i]-pm)/a.t)*qt-precise::exp((q[i]-qm)/a.qt)*pt;
            if(!(m>0.0f)||i==a.ids[r])continue;
            z=precise::log(m);
        }
        const float score=z+tf_key_gumbel(tf_key_mix(base^ulong(i)));
        if(score>best){best=score;bi=i;}
    }
    float mx=simd_max(best);
    bi=simd_min(best==mx?bi:0xffffffffu);
    if(!lane){ps[sg]=mx;ids[sg]=bi;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        const float score=ps[lane];
        mx=simd_max(score);
        const uint pick=simd_min(score==mx?ids[lane]:0xffffffffu);
        if(!lane)out[r]=pick;
    }
}
