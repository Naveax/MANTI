#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <limits>
// Four ordered affine contributions. No FMA/reassociation. Zero weights are NOT skipped.
template<class F> inline void point(const F* p,F* out,const F* m,const F* w,const uint32_t* j){
 F r[3];
 for(int k=0;k<4;++k){const F* a=m+12*size_t(j[k]);for(int d=0;d<3;++d){const F* b=a+4*d;F t=(((p[0]*b[0]+p[1]*b[1])+p[2]*b[2])+b[3])*w[k];if(k==0)r[d]=t;else r[d]=r[d]+t;}}
 for(int d=0;d<3;++d)out[d]=r[d];
}
struct Base{virtual ~Base()=default;virtual void update(const void*,int,double,size_t*,size_t*,int*)=0;};
template<class F> struct State:Base{
 size_t n,G,J; const F* x; F* y; const F* w; const uint32_t* j;const uint32_t* g;
 std::vector<F> old; std::vector<size_t> off,rev_off;std::vector<uint32_t> ids,rev,dirty; std::vector<uint8_t> marks,changed;
 bool ready=false, static_finite=true; long double xmax=0,wmax=0;
 State(size_t N,size_t NG,size_t NJ,const void* X,void* Y,const void* W,const uint32_t* JJ,const uint32_t* GG):n(N),G(NG),J(NJ),x((const F*)X),y((F*)Y),w((const F*)W),j(JJ),g(GG),old(12*J),off(G+1),rev_off(J+1),ids(n),marks(G),changed(J){
  for(size_t i=0;i<3*n;++i){static_finite &= std::isfinite(x[i]);xmax=std::max(xmax,std::abs((long double)x[i]));}
  for(size_t i=0;i<4*G;++i){static_finite &= std::isfinite(w[i]);wmax=std::max(wmax,std::abs((long double)w[i]));}
  for(size_t i=0;i<n;++i)++off[g[i]+1];for(size_t i=1;i<=G;++i)off[i]+=off[i-1];auto pos=off;for(size_t i=0;i<n;++i)ids[pos[g[i]]++]=uint32_t(i);
  for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)++rev_off[j[4*q+k]+1];for(size_t i=1;i<=J;++i)rev_off[i]+=rev_off[i-1];rev.resize(rev_off.back());pos=rev_off;
  for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)rev[pos[j[4*q+k]]++]=uint32_t(q);dirty.reserve(G);
 }
 void group(size_t q,const F* m){for(size_t p=off[q];p<off[q+1];++p){size_t i=ids[p];point(x+3*i,y+3*i,m,w+4*q,j+4*q);}}
 void dense(const F* m,int mode){if(mode==1){for(size_t q=0;q<G;++q)group(q,m);}else{for(size_t i=0;i<n;++i){size_t q=g[i];point(x+3*i,y+3*i,m,w+4*q,j+4*q);}}}
 // mode 0 dense original order, 1 dense group order, 2 sparse, 3 adapt, 4 scan groups.
 void update(const void* M,int mode,double threshold,size_t* affected,size_t* groups,int* used)override{
  const F* m=(const F*)M;*affected=n;*groups=G;*used=mode;
  bool safe=static_finite; long double mm=0;
  if(mode>=2){for(size_t i=0;i<12*J;++i){safe &= std::isfinite(m[i]);mm=std::max(mm,std::abs((long double)m[i]));}long double b=(3*xmax+1)*mm;safe &= b*std::max((long double)1,4*wmax)<=std::numeric_limits<F>::max()/2;}
  if(mode<2||!ready||!safe){*used=(mode==1||mode==6||mode==8?1:0);dense(m,*used);}
  else{
   dirty.clear();size_t k=0;std::fill(marks.begin(),marks.end(),0);
   for(size_t b=0;b<J;++b){changed[b]=std::memcmp(m+12*b,old.data()+12*b,12*sizeof(F))!=0;if(changed[b])for(size_t p=rev_off[b];p<rev_off[b+1];++p){size_t q=rev[p];if(!marks[q]){marks[q]=1;dirty.push_back(uint32_t(q));k+=off[q+1]-off[q];}}}
   *affected=k;*groups=dirty.size();
   if(!k){*used=5;}else if((mode==3||mode==6||mode==7||mode==8)&&double(k)>=threshold*double(n)){*used=(mode==6||mode==8?1:0);dense(m,*used);}else if(mode==4||mode==7||mode==8){*used=4;for(size_t q=0;q<G;++q)if(marks[q])group(q,m);}else{*used=2;for(auto q:dirty)group(q,m);}
  }
  std::memcpy(old.data(),m,12*J*sizeof(F));ready=true;
 }
};
extern "C" void* create_state(int fp,size_t n,size_t G,size_t J,const void*x,void*y,const void*w,const uint32_t*j,const uint32_t*g){try{if(fp==32)return new State<float>(n,G,J,x,y,w,j,g);return new State<double>(n,G,J,x,y,w,j,g);}catch(...){return nullptr;}}
extern "C" void destroy_state(void*p){delete static_cast<Base*>(p);}
extern "C" void update_state(void*p,const void*m,int mode,double threshold,size_t*a,size_t*g,int*u){static_cast<Base*>(p)->update(m,mode,threshold,a,g,u);}
