#include <cstdint>
#include <cstddef>
#include <vector>
#include <algorithm>
template<class V,class C> inline void step(V& x,V& y,V& z,const C* m){
 V a=((x*V(m[0])+y*V(m[1]))+z*V(m[2]))+V(m[3]);
 V b=((x*V(m[4])+y*V(m[5]))+z*V(m[6]))+V(m[7]);
 V c=((x*V(m[8])+y*V(m[9]))+z*V(m[10]))+V(m[11]);x=a;y=b;z=c;
}
template<class F> void floating(const F* in,F* out,F* scratch,size_t n,const F* m,size_t stages,bool fused){
 if(fused){for(size_t i=0;i<n;i++){F x=in[3*i],y=in[3*i+1],z=in[3*i+2];for(size_t s=0;s<stages;s++)step(x,y,z,m+12*s);out[3*i]=x;out[3*i+1]=y;out[3*i+2]=z;}}
 else {const F* src=in;for(size_t s=0;s<stages;s++){F* dst=(s==stages-1)?out:((stages-s)%2?out:scratch);for(size_t i=0;i<n;i++){F x=src[3*i],y=src[3*i+1],z=src[3*i+2];step(x,y,z,m+12*s);dst[3*i]=x;dst[3*i+1]=y;dst[3*i+2]=z;}src=dst;}}
}
// Aliasing is safe for staged output because each vertex reads all its own inputs before writes.
extern "C" void geom_float(const void* in,void* out,void* scratch,size_t n,const void* m,size_t stages,int fp,int fused){if(fp==32)floating((const float*)in,(float*)out,(float*)scratch,n,(const float*)m,stages,fused);else floating((const double*)in,(double*)out,(double*)scratch,n,(const double*)m,stages,fused);}
template<class A,class I,class F> void grid(const I* in,F* out,size_t n,const int64_t* m,size_t stages,F scale,bool soa){
 if(stages==1){for(size_t i=0;i<n;i++){A x=in[soa?i:3*i],y=in[soa?n+i:3*i+1],z=in[soa?2*n+i:3*i+2];step(x,y,z,m);out[3*i]=F(x)*scale;out[3*i+1]=F(y)*scale;out[3*i+2]=F(z)*scale;}}
 else {for(size_t i=0;i<n;i++){A x=in[soa?i:3*i],y=in[soa?n+i:3*i+1],z=in[soa?2*n+i:3*i+2];for(size_t s=0;s<stages;s++)step(x,y,z,m+12*s);out[3*i]=F(x)*scale;out[3*i+1]=F(y)*scale;out[3*i+2]=F(z)*scale;}}
}
template<class A,class F> void dispatch(const void* in,void* out,size_t n,const int64_t* m,size_t s,double scale,int bits,bool soa){
 if(bits==8)grid<A>((const int8_t*)in,(F*)out,n,m,s,F(scale),soa);else if(bits==16)grid<A>((const int16_t*)in,(F*)out,n,m,s,F(scale),soa);else if(bits==32)grid<A>((const int32_t*)in,(F*)out,n,m,s,F(scale),soa);else grid<A>((const int64_t*)in,(F*)out,n,m,s,F(scale),soa);
}
extern "C" void geom_grid(const void* in,void* out,size_t n,const int64_t* m,size_t s,double scale,int bits,int fp,int acc,int soa){
 if(fp==32){if(acc==32)dispatch<int32_t,float>(in,out,n,m,s,scale,bits,soa);else dispatch<int64_t,float>(in,out,n,m,s,scale,bits,soa);}else {if(acc==32)dispatch<int32_t,double>(in,out,n,m,s,scale,bits,soa);else dispatch<int64_t,double>(in,out,n,m,s,scale,bits,soa);}}
