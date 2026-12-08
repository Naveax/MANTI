#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>
// Exact unsigned dot products, caller checks the global accumulator bound.
template<class Acc, bool Sparse> void mat(const uint32_t* a,const uint32_t* b,const uint32_t* ix,const uint64_t* rp,uint64_t* out,size_t m,size_t k,size_t n,size_t tile){
 std::vector<Acc> tmp(tile);
 for(size_t i=0;i<m;i++) for(size_t j=0;j<n;j+=tile){
  size_t w=std::min(tile,n-j);std::fill_n(tmp.data(),w,Acc(0));
  size_t begin=Sparse?rp[i]:0,end=Sparse?rp[i+1]:k;
  for(size_t p=begin;p<end;p++){
   size_t z=Sparse?ix[p]:p;Acc x=Sparse?a[p]:a[i*k+p];const uint32_t* row=b+z*n+j;
   for(size_t t=0;t<w;t++)tmp[t]+=x*Acc(row[t]);
  }
  for(size_t t=0;t<w;t++)out[i*n+j+t]=tmp[t];
 }
}
extern "C" void uacg_mat(const uint32_t* a,const uint32_t* b,const uint32_t* ix,const uint64_t* rp,uint64_t* out,size_t m,size_t k,size_t n,size_t tile,int sparse,int narrow){
 if(sparse){if(narrow)mat<uint32_t,true>(a,b,ix,rp,out,m,k,n,tile);else mat<uint64_t,true>(a,b,ix,rp,out,m,k,n,tile);}
 else {if(narrow)mat<uint32_t,false>(a,b,ix,rp,out,m,k,n,tile);else mat<uint64_t,false>(a,b,ix,rp,out,m,k,n,tile);}
}
// Exact affine operation on previously validated dyadic integer inputs.
template<class I,class F,class Acc> void grid(const void* aa,const void* bb,void* oo,size_t n,int64_t a,int64_t c,double scale){
 const I* x=static_cast<const I*>(aa);const I* y=static_cast<const I*>(bb);F* out=static_cast<F*>(oo);
 for(size_t i=0;i<n;i++)out[i]=F((Acc(x[i])*Acc(a)+Acc(y[i]))*Acc(c))*F(scale);
}
template<class F,class Acc> void grid_dispatch(const void* x,const void* y,void* out,size_t n,int64_t a,int64_t c,double scale,int bits){
 if(bits==8)grid<int8_t,F,Acc>(x,y,out,n,a,c,scale);else if(bits==16)grid<int16_t,F,Acc>(x,y,out,n,a,c,scale);else if(bits==32)grid<int32_t,F,Acc>(x,y,out,n,a,c,scale);else grid<int64_t,F,Acc>(x,y,out,n,a,c,scale);
}
extern "C" void grid_affine(const void* x,const void* y,void* out,size_t n,int64_t a,int64_t c,double scale,int bits,int fp,int narrow){
 if(fp==32)grid_dispatch<float,int32_t>(x,y,out,n,a,c,scale,bits);else if(narrow)grid_dispatch<double,int32_t>(x,y,out,n,a,c,scale,bits);else grid_dispatch<double,int64_t>(x,y,out,n,a,c,scale,bits);
}
template<class F> void native_aff(const void* xx,const void* yy,void* oo,size_t n,int64_t a,int64_t c){
 const F* x=static_cast<const F*>(xx);const F* y=static_cast<const F*>(yy);F* out=static_cast<F*>(oo);
 for(size_t i=0;i<n;i++)out[i]=(x[i]*F(a)+y[i])*F(c);
}
extern "C" void native_affine(const void* x,const void* y,void* out,size_t n,int64_t a,int64_t c,int fp){
 if(fp==32)native_aff<float>(x,y,out,n,a,c);else native_aff<double>(x,y,out,n,a,c);
}
