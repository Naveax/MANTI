#pragma once
#include "lattice49.hpp"
#include "../contact_soa.hpp"
#include "../compact_coordinates.hpp"
#include "../sparse_force.hpp"
#include <exception>
namespace u50 {
using u49::I;using u49::W;using u49::P;using u49::IV;using u49::Stats;using u49::Edit;using namespace contact46;
struct NativeEdit {S id;P p;};
struct Config {unsigned threads=1,factor=1; unsigned rebuild_percent=50; S parallel_min=64; bool use_avx2=false; bool use_avx512=false; bool use_soa=false; bool use_compact=false; bool use_sparse_force=false;};
// Fixed exact lattice API. Caller chooses scale; never rounds. Single caller.
class Contact {
 I scale,R,C;Q r,k,unit;Config cfg;std::vector<P> a; manti::detail::ContactSoA soa; manti::detail::CompactCoordinates compact; IV f;std::vector<Key> keys;std::vector<S> slots;std::unordered_map<Key,std::vector<S>,Hash> cells;
 std::vector<IV> buffers;std::vector<manti::detail::SparseForce> sparse_buffers;S worker_peak_payload=0,worker_peak_touched=0;std::vector<unsigned char> active;std::vector<S> ids,all;bool valid=false;
 static I fd(I x,I d){return x/d-(x%d<0);}
 Key key(const P& x)const{return {long(fd(x[0],C)),long(fd(x[1],C)),long(fd(x[2],C))};}
 static void check_point(const P& x){for(I v:x)if(v<-(I(1)<<40)||v>(I(1)<<40))throw std::range_error("coordinate");}
 void insert(S i,Key h){auto& v=cells[h];slots[i]=v.size();v.push_back(i);keys[i]=h;}
 void remove(S i){auto it=cells.find(keys[i]);auto& v=it->second;S s=slots[i];v[s]=v.back();slots[v[s]]=s;v.pop_back();if(v.empty())cells.erase(it);}
 void grid(){cells.clear();cells.reserve(a.size());for(S i=0;i<a.size();++i)insert(i,key(a[i]));}
 template<class Out> void accumulate(S i,S j,Out& out,int sign,Stats& st)const{++st.candidates;P d;I d2=0;for(S t=0;t<3;++t){d[t]=a[i][t]-a[j][t];if(d[t]>=R||d[t]<=-R)return;d2+=d[t]*d[t];if(d2>=R*R)return;}++st.contacts;I m=(R*R-d2)*sign;for(S t=0;t<3;++t){I v=m*d[t];manti::detail::force_pair(out,i,j,t,v);}}
 template<class Out> void batch(S i,const std::array<S,4>& js,Out& out,int sign,Stats& st,manti::detail::ContactFilter filter,manti::detail::SoAFilter4 sf)const{
  auto b=cfg.use_compact?filter(a[i],compact.load(js),R):cfg.use_soa?sf(a[i],soa,js,R):filter(a[i],std::array<P,4>{a[js[0]],a[js[1]],a[js[2]],a[js[3]]},R);st.candidates+=4;
  for(unsigned lane=0;lane<4;++lane)if(b.mask&(1u<<lane)){++st.contacts;S j=js[lane];I m=(R*R-b.distance2[lane])*sign;for(S t=0;t<3;++t){I v=m*(a[i][t]-a[j][t]);manti::detail::force_pair(out,i,j,t,v);}}
 }
 template<class Out> void batch8(S i,const std::array<S,8>& js,Out& out,int sign,Stats& st,manti::detail::ContactFilter8 filter,manti::detail::SoAFilter8 sf)const{
  manti::detail::ContactBatch8 b;if(cfg.use_compact)b=filter(a[i],compact.load(js),R);else if(cfg.use_soa)b=sf(a[i],soa,js,R);else{manti::detail::ContactPoints8 q{};for(unsigned lane=0;lane<8;++lane)q[lane]=a[js[lane]];b=filter(a[i],q,R);}st.candidates+=8;
  for(unsigned lane=0;lane<8;++lane)if(b.mask&(1u<<lane)){++st.contacts;S j=js[lane];I m=(R*R-b.distance2[lane])*sign;for(S t=0;t<3;++t){I v=m*(a[i][t]-a[j][t]);manti::detail::force_pair(out,i,j,t,v);}}
 }
 void phase(const std::vector<S>& list,bool full,int sign,Stats& st){unsigned nt=list.size()<cfg.parallel_min?1:std::min<S>(cfg.threads,std::max<S>(1,list.size()));std::array<Stats,64> cnt{};const auto& map=cells;auto filter=manti::detail::select_contact_filter(cfg.use_avx2);const bool vectorized=filter!=manti::detail::scalar_contacts4;auto filter8=manti::detail::select_contact_filter8(cfg.use_avx512);const bool wide=filter8!=manti::detail::scalar_contacts8;auto sf=manti::detail::select_soa4(cfg.use_avx2);auto sf8=manti::detail::select_soa8(cfg.use_avx512);
 const bool sparse=nt>1&&cfg.use_sparse_force;std::array<std::exception_ptr,64> errors{};
 if(nt>1){for(unsigned t=0;t<nt;++t){if(sparse)sparse_buffers[t].clear();else std::fill(buffers[t].begin(),buffers[t].end(),0);}}
 auto work=[&](S z,unsigned t,auto& out){S i=list[z];auto h=keys[i];for(long x=-1;x<=1;++x)for(long y=-1;y<=1;++y)for(long w=-1;w<=1;++w){auto it=map.find({h[0]+x,h[1]+y,h[2]+w});if(it!=map.end()&&wide){std::array<S,8> js{};unsigned used=0;for(S j:it->second)if(j!=i&&((!full&&!active[j])||j>i)){js[used++]=j;if(used==8){batch8(i,js,out,sign,cnt[t],filter8,sf8);used=0;}}unsigned lane=0;if(vectorized&&used>=4){std::array<S,4> tail{js[0],js[1],js[2],js[3]};batch(i,tail,out,sign,cnt[t],filter,sf);lane=4;}for(;lane<used;++lane)accumulate(i,js[lane],out,sign,cnt[t]);}else if(it!=map.end()){std::array<S,4> js{};unsigned used=0;for(S j:it->second)if(j!=i&&((!full&&!active[j])||j>i)){if(!vectorized)accumulate(i,j,out,sign,cnt[t]);else{js[used++]=j;if(used==4){batch(i,js,out,sign,cnt[t],filter,sf);used=0;}}}for(unsigned lane=0;lane<used;++lane)accumulate(i,js[lane],out,sign,cnt[t]);}}};
 #pragma omp parallel for num_threads(nt) schedule(static) if(nt>1)
 for(S z=0;z<list.size();++z){unsigned t=nt==1?0:omp_get_thread_num();if(sparse){if(!errors[t])try{work(z,t,sparse_buffers[t]);}catch(...){errors[t]=std::current_exception();}}else work(z,t,nt==1?f:buffers[t]);}
 if(sparse){for(unsigned t=0;t<nt;++t)if(errors[t])std::rethrow_exception(errors[t]);S bytes=0,touched=0;for(unsigned t=0;t<nt;++t){bytes+=sparse_buffers[t].payload_bytes();touched+=sparse_buffers[t].touched();sparse_buffers[t].reduce(f);sparse_buffers[t].clear();}worker_peak_payload=std::max(worker_peak_payload,bytes);worker_peak_touched=std::max(worker_peak_touched,touched);}
 else if(nt>1){
 #pragma omp parallel for num_threads(nt) schedule(static)
 for(S i=0;i<f.size();++i)for(unsigned t=0;t<nt;++t)f[i]+=buffers[t][i];}
 for(unsigned t=0;t<nt;++t){st.candidates+=cnt[t].candidates;st.contacts+=cnt[t].contacts;}}
 void full(Stats& st){grid();std::fill(f.begin(),f.end(),0);phase(all,true,1,st);st.rebuilt=true;}
 void ready()const{if(!valid)throw std::logic_error("reset required");}
 public:
 Contact(I s,I radius,Q stiffness,Config c={}):scale(s),R(radius),C(0),k(canonical(stiffness)),cfg(c){if(sizeof(long)<8||s<=0||s>1048576||R<=0||R>1048576||k<0||!c.factor||c.factor>1024||!c.threads||c.threads>64||c.rebuild_percent>101)throw std::invalid_argument("configuration");C=R*c.factor;r=canonical(Q(long(R),long(scale)));unit=k/Q(Z(long(s))*long(s)*long(s));}
 void reset(std::vector<P> p){for(auto& x:p)check_point(x);if(W(p.size())*R*R*R*4>INT64_MAX)throw std::range_error("force bound");Contact next(scale,R,k,cfg);next.a=std::move(p);if(cfg.use_compact)next.compact.reset(next.a);else if(cfg.use_soa)next.soa.reset(next.a);S n=next.a.size();next.f.resize(3*n);next.keys.resize(n);next.slots.resize(n);next.active.resize(n);next.ids.reserve(n);next.all.resize(n);std::iota(next.all.begin(),next.all.end(),0);if(cfg.threads>1){if(cfg.use_sparse_force)next.sparse_buffers.resize(cfg.threads);else next.buffers.assign(cfg.threads,IV(3*n));}Stats st;next.full(st);next.valid=true;*this=std::move(next);}
 Stats update(const std::vector<NativeEdit>& e){ready();ids.clear(); // active flags are always cleared before returning or throwing.
 for(auto& v:e){if(v.id>=a.size())throw std::invalid_argument("id");check_point(v.p);}
 try{for(auto& v:e){if(active[v.id])throw std::invalid_argument("duplicate");active[v.id]=1;}}catch(...){for(auto& v:e)active[v.id]=0;throw;}
 for(auto& v:e){if(a[v.id]!=v.p)ids.push_back(v.id);else active[v.id]=0;}
 Stats st;st.moved=ids.size();if(ids.empty())return st;
 bool rebuild=W(ids.size())*100>=W(a.size())*cfg.rebuild_percent;
 try{if(!rebuild)phase(ids,false,-1,st);for(auto& v:e)if(active[v.id]){if(!rebuild){Key h=key(v.p);if(h!=keys[v.id]){remove(v.id);insert(v.id,h);}}a[v.id]=v.p;if(cfg.use_compact)compact.set(v.id,v.p);else if(cfg.use_soa)soa.set(v.id,v.p);active[v.id]=0;}if(rebuild)full(st);else{for(S i:ids)active[i]=1;phase(ids,false,1,st);for(S i:ids)active[i]=0;}}catch(...){valid=false;throw;}return st;}
 const IV& native_force()const{ready();return f;}
 const std::vector<P>& native_positions()const{ready();return a;}
 Q force_unit()const{return unit;}
 V force()const{ready();V out(f.size());for(S i=0;i<f.size();++i)out[i]=unit*long(f[i]);return out;}
 V positions()const{ready();V out(3*a.size());for(S i=0;i<a.size();++i)for(S j=0;j<3;++j)out[3*i+j]=canonical(Q(long(a[i][j]),long(scale)));return out;}
 P encode(const u49::Point& p)const{P out;for(S t=0;t<3;++t){Q q=canonical(p[t]);Z z=q.get_num()*long(scale),d=q.get_den();if(!mpz_divisible_p(z.get_mpz_t(),d.get_mpz_t()))throw std::range_error("not on lattice");z/=d;if(!z.fits_slong_p())throw std::range_error("coordinate");out[t]=z.get_si();}check_point(out);return out;}
 Stats update_rational(const std::vector<Edit>& e){std::vector<NativeEdit> v;v.reserve(e.size());for(auto& x:e)v.push_back({x.id,encode(x.p)});return update(v);}
 std::array<unsigned,3> coordinate_mirror_bits()const{ready();return cfg.use_compact?compact.bits():cfg.use_soa?std::array<unsigned,3>{64,64,64}:std::array<unsigned,3>{0,0,0};}
 S coordinate_mirror_bytes()const{ready();return soa.inline_bytes()+compact.inline_bytes();}
 S worker_payload_bytes()const{ready();S bytes=0;for(const auto& b:buffers)bytes+=b.capacity()*sizeof(I);for(const auto& b:sparse_buffers)bytes+=b.payload_bytes();return bytes;}
 S worker_peak_sparse_payload_bytes()const{ready();return worker_peak_payload;}
 S worker_peak_sparse_touched()const{ready();return worker_peak_touched;}
 S inline_bytes()const{S n=soa.inline_bytes()+compact.inline_bytes()+a.capacity()*sizeof(P)+f.capacity()*sizeof(I)+keys.capacity()*sizeof(Key)+(slots.capacity()+ids.capacity()+all.capacity())*sizeof(S)+active.capacity()+cells.bucket_count()*sizeof(void*);for(auto& x:cells)n+=sizeof(x)+x.second.capacity()*sizeof(S);for(auto& b:buffers)n+=sizeof(b)+b.capacity()*sizeof(I);for(auto& b:sparse_buffers)n+=sizeof(b)+b.payload_bytes();return n;}
};
}
