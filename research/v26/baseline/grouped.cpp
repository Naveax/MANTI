// V24 grouped SoA, exact ordered four-weight affine evaluation.
#include "v23_kernels.cpp"
#include <type_traits>
template<class F> struct Grouped:Base {
 size_t N,G,J; const F *x,*w; F*y; const uint32_t*j,*g;
 std::vector<F> a,b,c,u,v,z,old; std::vector<size_t> off,ro; std::vector<uint32_t> ids,inv,rev,dirty; std::vector<unsigned char> mark; bool ready=false,prevsafe=false,finite=true; long double xmax=0,wmax=0;
 Grouped(size_t n,size_t ng,size_t nj,const void* X,void*Y,const void* W,const uint32_t* JJ,const uint32_t* GG):N(n),G(ng),J(nj),x((const F*)X),w((const F*)W),y((F*)Y),j(JJ),g(GG),a(n),b(n),c(n),u(n),v(n),z(n),old(12*J),off(G+1),ro(J+1),ids(n),inv(n),mark(G){
  for(size_t i=0;i<N;++i)++off[g[i]+1];for(size_t q=1;q<=G;++q)off[q]+=off[q-1];auto p=off;
  for(size_t i=0;i<N;++i){size_t k=p[g[i]]++;ids[k]=i;inv[i]=k;a[k]=x[3*i];b[k]=x[3*i+1];c[k]=x[3*i+2];for(int d=0;d<3;++d){finite &= std::isfinite(x[3*i+d]);xmax=std::max(xmax,std::abs((long double)x[3*i+d]));}}
  for(size_t q=0;q<G;++q)for(int k=0;k<4;++k){finite &= std::isfinite(w[4*q+k]);wmax=std::max(wmax,std::abs((long double)w[4*q+k]));if(off[q]!=off[q+1])++ro[j[4*q+k]+1];}
  for(size_t i=1;i<=J;++i)ro[i]+=ro[i-1];rev.resize(ro.back());p=ro;for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)rev[p[j[4*q+k]]++]=q;dirty.reserve(G);
 }
 void calc(size_t q,const F*m,bool simd){size_t i=off[q],e=off[q+1];const F* W=w+4*q;const uint32_t* K=j+4*q;
 if(simd){if constexpr(std::is_same_v<F,float>){for(;i+8<=e;i+=8){auto A=_mm256_loadu_ps(a.data()+i),B=_mm256_loadu_ps(b.data()+i),C=_mm256_loadu_ps(c.data()+i);__m256 r[3];for(int k=0;k<4;++k){const F* M=m+12*size_t(K[k]);auto Wk=_mm256_set1_ps(W[k]);for(int d=0;d<3;++d){const F*t=M+4*d;auto h=_mm256_add_ps(_mm256_mul_ps(A,_mm256_set1_ps(t[0])),_mm256_mul_ps(B,_mm256_set1_ps(t[1])));h=_mm256_add_ps(h,_mm256_mul_ps(C,_mm256_set1_ps(t[2])));h=_mm256_mul_ps(_mm256_add_ps(h,_mm256_set1_ps(t[3])),Wk);r[d]=k?_mm256_add_ps(r[d],h):h;}}_mm256_storeu_ps(u.data()+i,r[0]);_mm256_storeu_ps(v.data()+i,r[1]);_mm256_storeu_ps(z.data()+i,r[2]);}}
 else {for(;i+4<=e;i+=4){auto A=_mm256_loadu_pd(a.data()+i),B=_mm256_loadu_pd(b.data()+i),C=_mm256_loadu_pd(c.data()+i);__m256d r[3];for(int k=0;k<4;++k){const F* M=m+12*size_t(K[k]);auto Wk=_mm256_set1_pd(W[k]);for(int d=0;d<3;++d){const F*t=M+4*d;auto h=_mm256_add_pd(_mm256_mul_pd(A,_mm256_set1_pd(t[0])),_mm256_mul_pd(B,_mm256_set1_pd(t[1])));h=_mm256_add_pd(h,_mm256_mul_pd(C,_mm256_set1_pd(t[2])));h=_mm256_mul_pd(_mm256_add_pd(h,_mm256_set1_pd(t[3])),Wk);r[d]=k?_mm256_add_pd(r[d],h):h;}}_mm256_storeu_pd(u.data()+i,r[0]);_mm256_storeu_pd(v.data()+i,r[1]);_mm256_storeu_pd(z.data()+i,r[2]);}}}
 for(;i<e;++i){F p[3]={a[i],b[i],c[i]},r[3];point(p,r,m,W,K);u[i]=r[0];v[i]=r[1];z[i]=r[2];}}
 void scatter(size_t q){for(size_t i=off[q];i<off[q+1];++i){size_t k=ids[i];y[3*k]=u[i];y[3*k+1]=v[i];y[3*k+2]=z[i];}}
 void update(const void*M,int mode,double threshold,size_t*affected,size_t*groups,int*used) override {const F*m=(const F*)M;*affected=N;*groups=G;*used=0;
 // mode 0 full; 1 adaptive. Keep original output order updated.
 if((mode&1)&&ready&&prevsafe&&!memcmp(old.data(),m,12*J*sizeof(F))){*affected=*groups=0;*used=5;return;}
 bool safe=finite;long double mm=0;for(size_t i=0;i<12*J;++i){safe &= std::isfinite(m[i]);mm=std::max(mm,std::abs((long double)m[i]));}safe &= (3*xmax+1)*mm*std::max((long double)1,4*wmax)<=std::numeric_limits<F>::max()/2;
 bool full=!(mode&1)||!ready||!safe||!prevsafe; dirty.clear();size_t count=0;
 if(!full){std::fill(mark.begin(),mark.end(),0);for(size_t k=0;k<J;++k)if(memcmp(m+12*k,old.data()+12*k,12*sizeof(F)))for(size_t t=ro[k];t<ro[k+1];++t){size_t q=rev[t];if(!mark[q]){mark[q]=1;dirty.push_back(q);count+=off[q+1]-off[q];}}*affected=count;*groups=dirty.size();full=count>=threshold*N && count;}
 if(full){for(size_t q=0;q<G;++q){calc(q,m,safe);if(!(mode&2))scatter(q);}if(mode&2)for(size_t k=0;k<N;++k){size_t i=inv[k];y[3*k]=u[i];y[3*k+1]=v[i];y[3*k+2]=z[i];}*used=0;}else{*used=count?2:5;for(auto q:dirty){calc(q,m,true);scatter(q);}}
 memcpy(old.data(),m,12*J*sizeof(F));ready=true;prevsafe=safe; }
};
extern "C" void* create_grouped(int fp,size_t n,size_t G,size_t J,const void*x,void*y,const void*w,const uint32_t*j,const uint32_t*g){try{if(fp==32)return new Grouped<float>(n,G,J,x,y,w,j,g);return new Grouped<double>(n,G,J,x,y,w,j,g);}catch(...){return nullptr;}}
