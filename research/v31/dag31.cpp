#include <array>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <omp.h>
using U=uint32_t;using S=size_t;using W=uint64_t;
template<class F>using M=std::array<F,12>;
template<class F>bool valid(const M<F>&a){for(F x:a)if(!std::isfinite(x)||std::abs(x)>F(1e10))return false;return true;}
template<class F>M<F> mul(const M<F>&a,const M<F>&b){M<F>o;for(int r=0;r<3;r++)for(int c=0;c<4;c++){F v=(a[4*r]*b[c]+a[4*r+1]*b[4+c])+a[4*r+2]*b[8+c];o[4*r+c]=c==3?v+a[4*r+3]:v;}return o;}
struct Packed {
 unsigned b; W mask;std::vector<W>w;S count;
 Packed(const U*p,S n,unsigned bits):b(bits),mask(bits?((W(1)<<bits)-1):0),w((n*bits+63)/64+1),count(n){for(S i=0;i<n;i++){if(W(p[i])>mask)throw std::runtime_error("width");if(!b)continue;S k=i*b;w[k/64]|=W(p[i])<<(k%64);if(k%64+b>64)w[k/64+1]|=W(p[i])>>(64-k%64);}}
 U get(S i)const{if(!b)return 0;S k=i*b;unsigned s=k%64;W v=w[k/64]>>s;if(s+b>64)v|=w[k/64+1]<<(64-s);return U(v&mask);}
};
template<class F>struct DAG {
 S n,maxwidth=0;std::vector<U>off,order,lev;Packed par;std::vector<M<F>>local,world,next;std::vector<uint8_t>patch,changed;std::vector<M<F>>undo;
 DAG(S n_,const U*o,const U*p,const U*r,const F*l,unsigned b):n(n_),off(o,o+n+1),par(p,o[n],b),local(n),world(n),next(n),patch(n),changed(n){std::vector<U>depth(n),cnt(n+1);U maxd=0;for(S j=0;j<n;j++){U i=r[j];for(U k=off[i];k<off[i+1];k++)depth[i]=std::max(depth[i],depth[par.get(k)]+1);maxd=std::max(maxd,depth[i]);++cnt[depth[i]+1];}lev.resize(maxd+2);for(S i=1;i<lev.size();i++)lev[i]=lev[i-1]+cnt[i];order.resize(n);auto pos=lev;for(S i=0;i<n;i++)order[pos[depth[i]]++]=i;for(S j=1;j<lev.size();j++)maxwidth=std::max(maxwidth,S(lev[j]-lev[j-1]));std::memcpy(local.data(),l,n*sizeof(M<F>));for(U i:order){if(!valid(local[i]))throw std::runtime_error("local");world[i]=calc(i,world);if(!valid(world[i]))throw std::runtime_error("world");}}
 M<F> calc(U i,const std::vector<M<F>>&v)const{U a=off[i],z=off[i+1];if(a==z)return local[i];M<F>m=v[par.get(a++)];for(;a<z;a++)m=mul(m,v[par.get(a)]);return mul(m,local[i]);}
 bool eval(U i,bool dirty){bool needed=!dirty||patch[i];if(!needed)for(U k=off[i];k<off[i+1];k++)if(changed[par.get(k)]){needed=true;break;}if(!needed){next[i]=world[i];changed[i]=0;return true;}next[i]=calc(i,next);changed[i]=std::memcmp(next[i].data(),world[i].data(),sizeof(M<F>))!=0;return valid(next[i]);}
 bool update(S count,const U*ids,const F*v,int threads,bool dirty,S cutoff){std::fill(patch.begin(),patch.end(),0);undo.resize(count);for(S j=0;j<count;j++){M<F>m;std::memcpy(m.data(),v+12*j,sizeof(m));if(ids[j]>=n||patch[ids[j]]||!valid(m))return false;patch[ids[j]]=1;undo[j]=local[ids[j]];}for(S j=0;j<count;j++){U i=ids[j];std::memcpy(local[i].data(),v+12*j,sizeof(M<F>));patch[i]=std::memcmp(local[i].data(),undo[j].data(),sizeof(M<F>))!=0;}
 int bad=0;
 if(threads<=1||maxwidth<cutoff){for(U i:order)bad|=!eval(i,dirty);}else{
 #pragma omp parallel num_threads(threads) reduction(|:bad)
 {for(S l=0;l+1<lev.size();l++){
 #pragma omp for schedule(static)
 for(S j=lev[l];j<lev[l+1];j++)bad|=!eval(order[j],dirty);
 }} }
 if(bad){for(S j=0;j<count;j++)local[ids[j]]=undo[j];return false;}world.swap(next);return true;}
};
extern "C" void* create31(int d,S n,const U*o,const U*p,const U*r,const void*l,unsigned b){try{if(b>32)return nullptr;if(d==4)return new DAG<float>(n,o,p,r,(const float*)l,b);if(d==8)return new DAG<double>(n,o,p,r,(const double*)l,b);}catch(...){}return nullptr;}
extern "C" void close31(int d,void*p){if(d==4)delete (DAG<float>*)p;else delete (DAG<double>*)p;}
extern "C" int update31(int d,void*p,S n,const U*i,const void*v,int t,int dirty,S cutoff){try{if(d==4)return ((DAG<float>*)p)->update(n,i,(const float*)v,t,dirty,cutoff);if(d==8)return ((DAG<double>*)p)->update(n,i,(const double*)v,t,dirty,cutoff);}catch(...){}return 0;}
extern "C" void snapshot31(int d,void*p,void*out,int l){if(d==4){auto*q=(DAG<float>*)p;std::memcpy(out,(l?q->local:q->world).data(),q->n*sizeof(M<float>));}else{auto*q=(DAG<double>*)p;std::memcpy(out,(l?q->local:q->world).data(),q->n*sizeof(M<double>));}}
extern "C" S bytes31(int d,void*p){return d==4?((DAG<float>*)p)->par.w.size()*8:((DAG<double>*)p)->par.w.size()*8;}
extern "C" int codec31(const U*p,S n,unsigned b,U*out){try{if(b>32)return 0;Packed q(p,n,b);for(S i=0;i<n;i++)out[i]=q.get(i);return 1;}catch(...){return 0;}}
