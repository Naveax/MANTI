#pragma once
#include "batch48.hpp"
#include <omp.h>
#include <memory>
#include <climits>
namespace u49 {
using namespace contact46; using u47::Edit; using u47::Point; using I=int64_t; using W=__int128_t; using P=std::array<I,3>; using IV=std::vector<I>;
struct Config {unsigned threads=1,factor=1; size_t rebuild_at=SIZE_MAX;};
struct Stats {uint64_t candidates=0,contacts=0,moved=0;bool rebuilt=false,fallback=false;};
// LP64 native path; exact rational output = integer force * stiffness / scale^3.
class Contact {
 Q r,k,unit; Config cfg; V p; IV f; std::vector<P> a; std::vector<Key> keys;std::vector<S> slots;
 std::unordered_map<Key,std::vector<S>,Hash> cells; std::unique_ptr<u48::Contact> slow;
 I scale=1,R=0,C=0;bool valid=false;
 static bool extend(const Q& q,I& s){Z d=q.get_den();if(d>1048576)return false;I v=d.get_si();if(v<=0)return false;I t=s/std::gcd(s,v)*v;if(t>1048576)return false;s=t;return true;}
 static bool encode(const Q& q,I s,I& v){Z d=q.get_den();if(d>1048576||s%d.get_si())return false;Z z=q.get_num()*(long)(s/d.get_si());if(z<-(Z(1)<<40)||z>(Z(1)<<40))return false;v=z.get_si();return true;}
 static I floor_div(I x,I d){I q=x/d;return q-(x%d<0);}
 Key key(const P& x)const{return {long(floor_div(x[0],C)),long(floor_div(x[1],C)),long(floor_div(x[2],C))};}
 void insert(S i,Key h){auto&v=cells[h];slots[i]=v.size();v.push_back(i);keys[i]=h;}
 void remove(S i){auto it=cells.find(keys[i]);auto&v=it->second;S s=slots[i];v[s]=v.back();slots[v[s]]=s;v.pop_back();if(v.empty())cells.erase(it);}
 void grid(){cells.clear();cells.reserve(a.size());keys.resize(a.size());slots.resize(a.size());for(S i=0;i<a.size();++i)insert(i,key(a[i]));}
 // R<=2^20, so d^2 and (R^2-d^2)*d fit int64; global bound checked in reset.
 void accumulate(S i,S j,IV& out,int sign,Stats& st)const{++st.candidates;P d;I d2=0;for(S t=0;t<3;++t){d[t]=a[i][t]-a[j][t];if(d[t]>=R||d[t]<=-R)return;d2+=d[t]*d[t];if(d2>=R*R)return;}++st.contacts;I m=(R*R-d2)*sign;for(S t=0;t<3;++t){I v=m*d[t];out[3*i+t]+=v;out[3*j+t]-=v;}}
 // Each worker writes its own force buffer. Read-only grid and positions within phase.
 void phase(const std::vector<S>& ids,const std::vector<unsigned char>& active,int sign,Stats& st){
  unsigned nt=std::min<S>(cfg.threads,std::max<S>(1,ids.size()));
  std::vector<IV> buffers(nt>1?nt:0,IV(nt>1?f.size():0));std::vector<Stats> counters(nt);
  const auto& map=cells;
  #pragma omp parallel for num_threads(nt) schedule(static) if(nt>1)
  for(S z=0;z<ids.size();++z){unsigned t=omp_get_thread_num();if(nt==1)t=0;auto& out=nt==1?f:buffers[t];S i=ids[z];auto h=keys[i];for(long x=-1;x<=1;++x)for(long y=-1;y<=1;++y)for(long w=-1;w<=1;++w){auto it=map.find({h[0]+x,h[1]+y,h[2]+w});if(it!=map.end())for(S j:it->second)if(j!=i&&(!active[j]||j>i))accumulate(i,j,out,sign,counters[t]);}}
  if(nt>1){
   #pragma omp parallel for num_threads(nt) schedule(static)
   for(S i=0;i<f.size();++i)for(unsigned t=0;t<nt;++t)f[i]+=buffers[t][i];
  }
  for(auto&c:counters){st.candidates+=c.candidates;st.contacts+=c.contacts;}
 }
 void full(Stats& st){grid();f.assign(3*a.size(),0);std::vector<S> ids(a.size());std::iota(ids.begin(),ids.end(),0);std::vector<unsigned char> active(a.size(),1);phase(ids,active,1,st);st.rebuilt=true;}
 void fallback(V q){auto next=std::make_unique<u48::Contact>(r,k,cfg.factor);next->reset(q);slow=std::move(next);p=std::move(q);IV{}.swap(f);std::vector<P>{}.swap(a);std::vector<Key>{}.swap(keys);std::vector<S>{}.swap(slots);decltype(cells){}.swap(cells);valid=true;}
 public:
 Contact(Q radius,Q stiffness,Config c={}):r(canonical(radius)),k(canonical(stiffness)),cfg(c){if(r<=0||k<0||!cfg.factor||cfg.factor>1024||!cfg.threads||cfg.threads>64)throw std::invalid_argument("configuration");}
 void reset(V q){if(q.size()%3)throw std::invalid_argument("shape");for(auto&x:q)x=canonical(x);Contact next(r,k,cfg);I s=1;bool ok=sizeof(long)>=8&&extend(r,s);for(auto&x:q)if(ok)ok=extend(x,s);I rr=0;if(ok)ok=encode(r,s,rr)&&rr>0&&rr<=1048576&&W(q.size()/3)*rr*rr*rr*4<=INT64_MAX;
 if(ok){next.a.resize(q.size()/3);for(S i=0;i<q.size()&&ok;++i)ok=encode(q[i],s,next.a[i/3][i%3]);}
 if(!ok)next.fallback(std::move(q));else{next.scale=s;next.R=rr;next.C=rr*cfg.factor;next.unit=k/Q(Z(s)*s*s);next.p=std::move(q);Stats st;next.full(st);next.valid=true;}*this=std::move(next);}
 Stats update(std::vector<Edit> edits){if(!valid)throw std::logic_error("reset required");std::vector<unsigned char> seen(p.size()/3),active(p.size()/3);std::vector<S> ids,indices;std::vector<P> dest(edits.size());bool ok=!slow;for(S j=0;j<edits.size();++j){auto&e=edits[j];if(e.id>=seen.size()||seen[e.id]++)throw std::invalid_argument("edit");bool changed=false;for(S t=0;t<3;++t){e.p[t]=canonical(e.p[t]);changed|=e.p[t]!=p[3*e.id+t];if(ok&&!encode(e.p[t],scale,dest[j][t]))ok=false;}if(changed){active[e.id]=1;ids.push_back(e.id);indices.push_back(j);}}
 Stats st;st.moved=ids.size();st.fallback=!ok;if(ids.empty())return st;
 if(!ok){V q=p;for(auto j:indices)for(S t=0;t<3;++t)q[3*edits[j].id+t]=edits[j].p[t];if(slow){try{auto ss=slow->update(edits);p=std::move(q);st.candidates=ss.candidates;st.contacts=ss.old_contacts+ss.new_contacts;st.rebuilt=ss.rebuilt;}catch(...){valid=false;throw;}}else{fallback(std::move(q));st.rebuilt=true;}return st;}
 try{bool rebuild=ids.size()>=cfg.rebuild_at;if(!rebuild)phase(ids,active,-1,st);for(auto j:indices){S i=edits[j].id;if(!rebuild){Key h=key(dest[j]);if(h!=keys[i]){remove(i);insert(i,h);}}a[i]=dest[j];for(S t=0;t<3;++t)p[3*i+t]=std::move(edits[j].p[t]);}if(rebuild)full(st);else phase(ids,active,1,st);}catch(...){valid=false;throw;}return st;}
 V force()const{if(!valid)throw std::logic_error("reset required");if(slow)return slow->force();V out(f.size());for(S i=0;i<f.size();++i)out[i]=unit*long(f[i]);return out;}
 const V& positions()const{if(!valid)throw std::logic_error("reset required");return p;}
 bool native()const{return valid&&!slow;}
 S inline_bytes()const{if(slow)return slow->inline_bytes()+p.capacity()*sizeof(Q);S n=p.capacity()*sizeof(Q)+f.capacity()*sizeof(I)+a.capacity()*sizeof(P)+keys.capacity()*sizeof(Key)+slots.capacity()*sizeof(S)+cells.bucket_count()*sizeof(void*);for(auto& c:cells)n+=sizeof(c)+c.second.capacity()*sizeof(S);return n;}
};
}
