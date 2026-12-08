#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <memory>
#include <stdexcept>
using U=uint32_t; using S=size_t;
template<class F> using M=std::array<F,12>;
template<class F> bool valid(const M<F>& a){for(F v:a)if(!std::isfinite(v)||std::abs(v)>F(1e10))return false;return true;}
template<class F> M<F> mul(const M<F>&a,const M<F>&b){M<F>o;for(int r=0;r<3;r++)for(int c=0;c<4;c++){F v=(a[4*r]*b[c]+a[4*r+1]*b[4+c])+a[4*r+2]*b[8+c];o[4*r+c]=c==3?v+a[4*r+3]:v;}return o;}
template<class F> bool same(const M<F>&a,const M<F>&b){return !std::memcmp(a.data(),b.data(),12*sizeof(F));}
template<class F> struct Dag {
 S n; std::vector<U> off,par,co,ch,order,rank,heap,touched; std::vector<uint8_t> queued;
 std::vector<M<F>> local,world; std::vector<std::pair<U,M<F>>> lu,wu;
 Dag(S n_,const U*o,const U*p,const U*ord,const F*l):n(n_),off(o,o+n+1),order(ord,ord+n),rank(n),queued(n),local(n),world(n){if(off[n])par.assign(p,p+off[n]);co.resize(n+1);for(U a:par)++co[a+1];for(S i=0;i<n;i++)co[i+1]+=co[i];ch.resize(par.size());auto pos=co;for(U i=0;i<n;i++)for(U k=off[i];k<off[i+1];k++)ch[pos[par[k]]++]=i;for(U i=0;i<n;i++)rank[order[i]]=i;std::memcpy(local.data(),l,n*sizeof(M<F>));for(U i:order){if(!valid(local[i]))throw std::runtime_error("local");world[i]=calc(i);if(!valid(world[i]))throw std::runtime_error("world");}heap.reserve(n);touched.reserve(n);lu.reserve(n);wu.reserve(n);}
 M<F> calc(U i){if(off[i]==off[i+1])return local[i];M<F> a=world[par[off[i]]];for(U k=off[i]+1;k<off[i+1];k++)a=mul(a,world[par[k]]);return mul(a,local[i]);}
 void clear(){for(U i:touched)queued[i]=0;heap.clear();touched.clear();lu.clear();wu.clear();}
 void rollback(){for(auto &p:lu)local[p.first]=p.second;for(auto &p:wu)world[p.first]=p.second;clear();}
 void mark(U i,bool sparse){if(queued[i])return;queued[i]=1;touched.push_back(i);if(sparse){heap.push_back(rank[i]);std::push_heap(heap.begin(),heap.end(),std::greater<U>());}}
 bool update(S count,const U*ids,const F*data,int mode,S*stats){stats[0]=stats[1]=stats[2]=0;bool sparse=mode==0; // mode 1: topological scan, mode 2: full recompute
 try{for(S k=0;k<count;k++){U i=ids[k];M<F> v;std::memcpy(v.data(),data+12*k,12*sizeof(F));if(i>=n||!valid(v)){rollback();return false;}if(!same(local[i],v)){lu.emplace_back(i,local[i]);local[i]=v;mark(i,sparse);}}
 auto eval=[&](U i){++stats[0];M<F> v=calc(i);if(!valid(v))return false;if(!same(world[i],v)){wu.emplace_back(i,world[i]);world[i]=v;++stats[1];if(mode!=2)for(U k=co[i];k<co[i+1];k++)mark(ch[k],sparse);}return true;};
 if(sparse){while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<U>());U i=order[heap.back()];heap.pop_back();++stats[2];if(!eval(i)){rollback();return false;}}}else{for(U i:order){++stats[2];if((mode==2||queued[i])&&!eval(i)){rollback();return false;}}}clear();return true;}catch(...){rollback();return false;}}
};
extern "C" void* dag_create(int d,S n,const U*o,const U*p,const U*ord,const void*l){try{if(d==4)return new Dag<float>(n,o,p,ord,(const float*)l);if(d==8)return new Dag<double>(n,o,p,ord,(const double*)l);}catch(...){}return nullptr;}
extern "C" void dag_close(int d,void*p){if(d==4)delete (Dag<float>*)p;else if(d==8)delete (Dag<double>*)p;}
extern "C" int dag_update(int d,void*p,S n,const U*i,const void*v,int mode,S*s){if(d==4)return ((Dag<float>*)p)->update(n,i,(const float*)v,mode,s);if(d==8)return ((Dag<double>*)p)->update(n,i,(const double*)v,mode,s);return 0;}
extern "C" void dag_snapshot(int d,void*p,void*out,int local){if(d==4){auto*q=(Dag<float>*)p;std::memcpy(out,(local?q->local:q->world).data(),q->n*sizeof(M<float>));}else{auto*q=(Dag<double>*)p;std::memcpy(out,(local?q->local:q->world).data(),q->n*sizeof(M<double>));}}
