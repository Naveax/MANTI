#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <immintrin.h>
// Four ordered affine contributions. No FMA/reassociation. Zero weights are NOT skipped.
template<class F> inline void point(const F* p,F* out,const F* m,const F* w,const uint32_t* j){
 F r[3];
 for(int k=0;k<4;++k){const F* a=m+12*size_t(j[k]);for(int d=0;d<3;++d){const F* b=a+4*d;F t=(((p[0]*b[0]+p[1]*b[1])+p[2]*b[2])+b[3])*w[k];if(k==0)r[d]=t;else r[d]=r[d]+t;}}
 for(int d=0;d<3;++d)out[d]=r[d];
}
// AVX2 direct contiguous-group kernel, preserving each lane's operation order.
template<class F> size_t group_vector(const F* x,F* y,size_t n,const F* m,const F* w,const uint32_t* j);
template<> size_t group_vector<float>(const float* x,float* y,size_t n,const float* m,const float* w,const uint32_t* j){
 const __m256i offsets=_mm256_setr_epi32(0,3,6,9,12,15,18,21);size_t i=0;
 for(;i+8<=n;i+=8){const float* p=x+3*i;__m256 a=_mm256_i32gather_ps(p,offsets,4),b=_mm256_i32gather_ps(p+1,offsets,4),c=_mm256_i32gather_ps(p+2,offsets,4);__m256 out[3];
  for(int k=0;k<4;++k){const float* v=m+12*size_t(j[k]);__m256 wt=_mm256_set1_ps(w[k]);for(int d=0;d<3;++d){const float* r=v+4*d;__m256 t=_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a,_mm256_set1_ps(r[0])),_mm256_mul_ps(b,_mm256_set1_ps(r[1]))),_mm256_mul_ps(c,_mm256_set1_ps(r[2]))),_mm256_set1_ps(r[3]));t=_mm256_mul_ps(t,wt);out[d]=k?_mm256_add_ps(out[d],t):t;}}
  alignas(32) float buf[3][8];for(int d=0;d<3;++d)_mm256_store_ps(buf[d],out[d]);for(int t=0;t<8;++t)for(int d=0;d<3;++d)y[3*(i+t)+d]=buf[d][t];
 }return i;
}
template<> size_t group_vector<double>(const double* x,double* y,size_t n,const double* m,const double* w,const uint32_t* j){
 const __m128i offsets=_mm_setr_epi32(0,3,6,9);size_t i=0;
 for(;i+4<=n;i+=4){const double* p=x+3*i;__m256d a=_mm256_i32gather_pd(p,offsets,8),b=_mm256_i32gather_pd(p+1,offsets,8),c=_mm256_i32gather_pd(p+2,offsets,8);__m256d out[3];
  for(int k=0;k<4;++k){const double* v=m+12*size_t(j[k]);__m256d wt=_mm256_set1_pd(w[k]);for(int d=0;d<3;++d){const double* r=v+4*d;__m256d t=_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a,_mm256_set1_pd(r[0])),_mm256_mul_pd(b,_mm256_set1_pd(r[1]))),_mm256_mul_pd(c,_mm256_set1_pd(r[2]))),_mm256_set1_pd(r[3]));t=_mm256_mul_pd(t,wt);out[d]=k?_mm256_add_pd(out[d],t):t;}}
  alignas(32) double buf[3][4];for(int d=0;d<3;++d)_mm256_store_pd(buf[d],out[d]);for(int t=0;t<4;++t)for(int d=0;d<3;++d)y[3*(i+t)+d]=buf[d][t];
 }return i;
}
struct Base{virtual ~Base()=default;virtual void update(const void*,int,double,size_t*,size_t*,int*)=0;};
template<class F> struct State:Base{
 size_t n,G,J; const F* x; F* y; const F* w; const uint32_t* j;const uint32_t* g;
 std::vector<F> old; std::vector<size_t> off,rev_off;std::vector<uint32_t> ids,rev,dirty; std::vector<uint8_t> marks,changed;
 bool ready=false, static_finite=true, previous_safe=false; long double xmax=0,wmax=0;
 State(size_t N,size_t NG,size_t NJ,const void* X,void* Y,const void* W,const uint32_t* JJ,const uint32_t* GG):n(N),G(NG),J(NJ),x((const F*)X),y((F*)Y),w((const F*)W),j(JJ),g(GG),old(12*J),off(G+1),rev_off(J+1),ids(n),marks(G),changed(J){
  for(size_t i=0;i<3*n;++i){static_finite &= std::isfinite(x[i]);xmax=std::max(xmax,std::abs((long double)x[i]));}
  for(size_t i=0;i<4*G;++i){static_finite &= std::isfinite(w[i]);wmax=std::max(wmax,std::abs((long double)w[i]));}
  for(size_t i=0;i<n;++i)++off[g[i]+1];for(size_t i=1;i<=G;++i)off[i]+=off[i-1];auto pos=off;for(size_t i=0;i<n;++i)ids[pos[g[i]]++]=uint32_t(i);
  for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)++rev_off[j[4*q+k]+1];for(size_t i=1;i<=J;++i)rev_off[i]+=rev_off[i-1];rev.resize(rev_off.back());pos=rev_off;
  for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)rev[pos[j[4*q+k]]++]=uint32_t(q);dirty.reserve(G);
 }
 void group(size_t q,const F* m){for(size_t p=off[q];p<off[q+1];++p){size_t i=ids[p];point(x+3*i,y+3*i,m,w+4*q,j+4*q);}}
 void group_fast(size_t q,const F* m){size_t p=off[q],end=off[q+1],count=end-p;if(count&&size_t(ids[end-1])-ids[p]+1==count){size_t base=ids[p];size_t k=group_vector(x+3*base,y+3*base,count,m,w+4*q,j+4*q);for(;k<count;++k)point(x+3*(base+k),y+3*(base+k),m,w+4*q,j+4*q);}else group(q,m);}
 void dense(const F* m,int mode){if(mode==1||mode==9){for(size_t q=0;q<G;++q){if(mode==9)group_fast(q,m);else group(q,m);}}else{for(size_t i=0;i<n;++i){size_t q=g[i];point(x+3*i,y+3*i,m,w+4*q,j+4*q);}}}
 // mode 0 dense original order, 1 dense group order, 2 sparse, 3 adapt, 4 scan groups.
 void update(const void* M,int mode,double threshold,size_t* affected,size_t* groups,int* used)override{
  const F* m=(const F*)M;*affected=n;*groups=G;*used=mode;
  if(mode>=2&&mode!=9&&ready&&previous_safe&&std::memcmp(m,old.data(),12*J*sizeof(F))==0){*affected=0;*groups=0;*used=5;return;}
  bool safe=static_finite; long double mm=0;
  if(mode>=1){for(size_t i=0;i<12*J;++i){safe &= std::isfinite(m[i]);mm=std::max(mm,std::abs((long double)m[i]));}long double b=(3*xmax+1)*mm;safe &= b*std::max((long double)1,4*wmax)<=std::numeric_limits<F>::max()/2;}
  if(mode<2||mode==9||!ready||!safe){*used=!safe?0:(mode==9||mode==12||mode==14?9:(mode==1||mode==6||mode==8?1:0));dense(m,*used);}
  else{
   dirty.clear();size_t k=0;std::fill(marks.begin(),marks.end(),0);
   for(size_t b=0;b<J;++b){changed[b]=std::memcmp(m+12*b,old.data()+12*b,12*sizeof(F))!=0;if(changed[b])for(size_t p=rev_off[b];p<rev_off[b+1];++p){size_t q=rev[p];if(!marks[q]){marks[q]=1;dirty.push_back(uint32_t(q));k+=off[q+1]-off[q];}}}
   *affected=k;*groups=dirty.size();
   if(!k){*used=5;}else if((mode==3||mode==6||mode==7||mode==8||mode>=12)&&double(k)>=threshold*double(n)){*used=(mode==12||mode==14?9:(mode==6||mode==8?1:0));dense(m,*used);}else if(mode==4||mode==7||mode==8||mode==11||mode==14||mode==15){bool fast=mode>=11;*used=fast?11:4;for(size_t q=0;q<G;++q)if(marks[q]){if(fast)group_fast(q,m);else group(q,m);}}else{bool fast=mode>=10;*used=fast?10:2;for(auto q:dirty){if(fast)group_fast(q,m);else group(q,m);}}
  }
  std::memcpy(old.data(),m,12*J*sizeof(F));ready=true;previous_safe=mode>=1&&safe;
 }
};
extern "C" void* create_state(int fp,size_t n,size_t G,size_t J,const void*x,void*y,const void*w,const uint32_t*j,const uint32_t*g){try{if(fp==32)return new State<float>(n,G,J,x,y,w,j,g);return new State<double>(n,G,J,x,y,w,j,g);}catch(...){return nullptr;}}
extern "C" void destroy_state(void*p){delete static_cast<Base*>(p);}
extern "C" void update_state(void*p,const void*m,int mode,double threshold,size_t*a,size_t*g,int*u){static_cast<Base*>(p)->update(m,mode,threshold,a,g,u);}
