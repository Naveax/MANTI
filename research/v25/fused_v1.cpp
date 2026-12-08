#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <type_traits>
struct Block {size_t start,n,p; unsigned b,s; uint64_t base; bool raw;};
static uint64_t readle(const uint8_t* p,unsigned n){uint64_t x=0;std::memcpy(&x,p,n);return x;}
struct Stream {
 std::vector<uint8_t> buf;std::vector<Block> blocks;size_t n;unsigned d;
 Stream(const uint8_t*p,size_t len,size_t limit){
  if(len<17||memcmp(p,"UC24",4))throw std::runtime_error("header");d=p[4];auto nn=readle(p+5,8);auto step=readle(p+13,4);if((d!=4&&d!=8)||nn>limit||step>65535||len>SIZE_MAX-16)throw std::runtime_error("range");n=nn;size_t pos=17;
  if(!step){if(n>(len-pos)/d||n*d!=len-pos)throw std::runtime_error("raw");if(n)blocks.push_back({0,n,pos,0,0,0,true});pos=len;}
  else for(size_t i=0;i<n;){size_t k=std::min<size_t>(step,n-i);if(pos>=len)throw std::runtime_error("short");unsigned b=p[pos++];if(b==255){if(k>(len-pos)/d)throw std::runtime_error("raw block");blocks.push_back({i,k,pos,0,0,0,true});pos+=k*d;}else{if(len-pos<9)throw std::runtime_error("block");unsigned s=p[pos++];uint64_t base=readle(p+pos,8);pos+=8;if(b>d*8||s>d*8-b||(!b&&s)||(d==4&&base>UINT32_MAX))throw std::runtime_error("width");size_t bits=k*b,bytes=(bits+7)/8;if(bytes>len-pos)throw std::runtime_error("payload");if(bits%8&&p[pos+bytes-1]>>(bits%8))throw std::runtime_error("padding");blocks.push_back({i,k,pos,b,s,base,false});pos+=bytes;}i+=k;}
  if(pos!=len)throw std::runtime_error("trailing");buf.assign(p,p+len);buf.resize(len+16,0);
 }
 template<class U> void decode(const Block& q,size_t i,size_t k,U*out)const {
  auto p=buf.data()+q.p;size_t j=i-q.start;
  if(q.raw){memcpy(out,p+j*d,k*d);return;}if(!q.b){std::fill_n(out,k,U(q.base));return;}
  unsigned b=q.b,s=q.s;uint64_t mask=b==64?UINT64_MAX:((uint64_t(1)<<b)-1);
  size_t h=0;
  if constexpr(sizeof(U)==4){if(b<=25){auto lane=_mm256_setr_epi32(0,1,2,3,4,5,6,7);auto B=_mm256_set1_epi32(b),S=_mm256_set1_epi32(s),M=_mm256_set1_epi32(uint32_t(mask)),Base=_mm256_set1_epi32(uint32_t(q.base));
   for(;h+8<=k;h+=8){auto bit=_mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(int(j+h)),lane),B);auto ix=_mm256_srli_epi32(bit,3);auto sh=_mm256_and_si256(bit,_mm256_set1_epi32(7));auto v=_mm256_i32gather_epi32(reinterpret_cast<const int*>(p),ix,1);v=_mm256_and_si256(_mm256_srlv_epi32(v,sh),M);v=_mm256_xor_si256(_mm256_sllv_epi32(v,S),Base);_mm256_storeu_si256(reinterpret_cast<__m256i*>(out+h),v);}
  }}
  for(;h<k;++h){size_t bit=(j+h)*b,by=bit/8;unsigned sh=bit%8;uint64_t v=readle(p+by,8)>>sh;if(sh+b>64)v|=uint64_t(p[by+8])<<(64-sh);out[h]=U(((v&mask)<<s)^q.base);}
 }
 template<class U> void all(U*out)const{for(auto&q:blocks)decode(q,q.start,q.n,out+q.start);}
};
struct Model{Stream x,y,z;Model(const uint8_t*a,size_t al,const uint8_t*b,size_t bl,const uint8_t*c,size_t cl,size_t lim):x(a,al,lim),y(b,bl,lim),z(c,cl,lim){if(x.n!=y.n||x.n!=z.n||x.d!=y.d||x.d!=z.d)throw std::runtime_error("shape");}};
template<class F> static void transform(const F*a,const F*b,const F*c,F*o,size_t stride,size_t n,const F*m){
 for(int r=0;r<3;++r){size_t i=0;const F*t=m+4*r;F*y=o+r*stride;
 if constexpr(sizeof(F)==4){for(;i+8<=n;i+=8){auto A=_mm256_loadu_ps(a+i),B=_mm256_loadu_ps(b+i),C=_mm256_loadu_ps(c+i);auto v=_mm256_add_ps(_mm256_mul_ps(A,_mm256_set1_ps(t[0])),_mm256_mul_ps(B,_mm256_set1_ps(t[1])));v=_mm256_add_ps(v,_mm256_mul_ps(C,_mm256_set1_ps(t[2])));_mm256_storeu_ps(y+i,_mm256_add_ps(v,_mm256_set1_ps(t[3])));}}
 else {for(;i+4<=n;i+=4){auto A=_mm256_loadu_pd(a+i),B=_mm256_loadu_pd(b+i),C=_mm256_loadu_pd(c+i);auto v=_mm256_add_pd(_mm256_mul_pd(A,_mm256_set1_pd(t[0])),_mm256_mul_pd(B,_mm256_set1_pd(t[1])));v=_mm256_add_pd(v,_mm256_mul_pd(C,_mm256_set1_pd(t[2])));_mm256_storeu_pd(y+i,_mm256_add_pd(v,_mm256_set1_pd(t[3])));}}
 for(;i<n;++i)y[i]=((a[i]*t[0]+b[i]*t[1])+c[i]*t[2])+t[3];
 }}
template<class F,class U> static void fused(const Model&m,F*out,const F*mat){constexpr size_t T=256;alignas(32) U ux[T],uy[T],uz[T];alignas(32) F x[T],y[T],z[T];size_t i=0,a=0,b=0,c=0,n=m.x.n;while(i<n){auto&X=m.x.blocks[a];auto&Y=m.y.blocks[b];auto&Z=m.z.blocks[c];size_t k=std::min({T,X.start+X.n-i,Y.start+Y.n-i,Z.start+Z.n-i});m.x.decode(X,i,k,ux);m.y.decode(Y,i,k,uy);m.z.decode(Z,i,k,uz);memcpy(x,ux,k*sizeof(F));memcpy(y,uy,k*sizeof(F));memcpy(z,uz,k*sizeof(F));transform(x,y,z,out+i,n,k,mat);i+=k;if(i==X.start+X.n)++a;if(i==Y.start+Y.n)++b;if(i==Z.start+Z.n)++c;}}
extern "C" {
void* open_model(const uint8_t*a,size_t al,const uint8_t*b,size_t bl,const uint8_t*c,size_t cl,size_t lim){try{return new Model(a,al,b,bl,c,cl,lim);}catch(...){return nullptr;}}
void close_model(void*p){delete static_cast<Model*>(p);}
void decode_model(void*p,void*out){auto&m=*static_cast<Model*>(p);size_t n=m.x.n;if(m.x.d==4){auto*q=(uint32_t*)out;m.x.all(q);m.y.all(q+n);m.z.all(q+2*n);}else{auto*q=(uint64_t*)out;m.x.all(q);m.y.all(q+n);m.z.all(q+2*n);}}
void run_fused(void*p,void*out,const void*mat){auto&m=*static_cast<Model*>(p);if(m.x.d==4)fused<float,uint32_t>(m,(float*)out,(const float*)mat);else fused<double,uint64_t>(m,(double*)out,(const double*)mat);}
void run_plain(int d,size_t n,const void*in,void*out,const void*mat){if(d==4){auto*q=(const float*)in;transform(q,q+n,q+2*n,(float*)out,n,n,(const float*)mat);}else{auto*q=(const double*)in;transform(q,q+n,q+2*n,(double*)out,n,n,(const double*)mat);}}
}
