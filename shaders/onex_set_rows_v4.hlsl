// Two consecutive ggml Q4_0 blocks per lane. A shared dword spans the blocks.
cbuffer Params : register(b0) { uint width; uint xs; uint ys; uint zs; };
RWByteAddressBuffer Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Z : register(u2);
[numthreads(8,1,1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x * 64 >= width) return;
    uint dst = Z.Load(id.y * zs) * ys + id.x * 36;
    uint carry = 0;
    [unroll] for (uint k=0;k<2;k++) {
        float4 x[8], peak=0;
        [unroll] for(uint i=0;i<8;i++) {
            x[i]=asfloat(X.Load4(id.y*xs+id.x*256+k*128+i*16));
            peak=max(peak,abs(x[i]));
        }
        float m=max(max(peak.x,peak.y),max(peak.z,peak.w));
        float inv=m>0 ? 7.0/m : 0;
        uint scale=f32tof16(m/7.0)&65535u;
        if(k==0) carry=scale;
        else Y.Store(dst+16,carry|(scale<<16));
        [unroll] for(uint j=0;j<4;j++) {
            uint4 lo=(uint4)clamp(round(x[j]*inv)+8,0,15);
            uint4 hi=(uint4)clamp(round(x[j+4]*inv)+8,0,15);
            uint4 q=lo|(hi<<4);
            uint b=q.x|(q.y<<8)|(q.z<<16)|(q.w<<24);
            if(k==0){Y.Store(dst+j*4,carry|(b<<16));carry=b>>16;}
            else Y.Store(dst+20+j*4,b);
        }
    }
}
