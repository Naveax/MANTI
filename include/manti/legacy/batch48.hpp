#pragma once
#include "incremental47.hpp"
#include <set>
namespace u48 {
using namespace contact46;
using Point=std::array<Q,3>;
using Edit=u47::Edit;
struct UpdateStats{uint64_t candidates=0,old_contacts=0,new_contacts=0,moved=0;bool rebuilt=false,wide=false;};
class Contact {
 V p,f; Q radius,k,r2,cell; unsigned factor; bool valid=false,wide=false;
 std::vector<Key> keys; std::vector<S> slots;
 std::unordered_map<Key,std::vector<S>,Hash> cells;
 bool key(const Point& a,Key& out)const{for(S i=0;i<3;i++){Q q=a[i]/cell;Z z;mpz_fdiv_q(z.get_mpz_t(),mpq_numref(q.get_mpq_t()),mpq_denref(q.get_mpq_t()));if(!z.fits_slong_p()||z==std::numeric_limits<long>::min()||z==std::numeric_limits<long>::max())return false;out[i]=z.get_si();}return true;}
 Point point(S i)const{return {p[3*i],p[3*i+1],p[3*i+2]};}
 void insert(S i,Key a){auto& v=cells[a];slots[i]=v.size();v.push_back(i);keys[i]=a;}
 void remove(S i){auto it=cells.find(keys[i]);auto&v=it->second;S s=slots[i];v[s]=v.back();slots[v[s]]=s;v.pop_back();if(v.empty())cells.erase(it);}
 void apply(S i,const Point& a,const Key& key,bool add,UpdateStats& st,const std::vector<unsigned char>& active){for(long x=-1;x<=1;x++)for(long y=-1;y<=1;y++)for(long z=-1;z<=1;z++){
 auto it=cells.find({key[0]+x,key[1]+y,key[2]+z});if(it==cells.end())continue;for(S j:it->second){if(j==i||(active[j]&&j<i))continue;++st.candidates;Point d;Q s=0;bool ok=true;for(S t=0;t<3;t++){d[t]=a[t]-p[3*j+t];if(d[t]>=radius||d[t]<=-radius){ok=false;break;}s+=d[t]*d[t];if(s>=r2){ok=false;break;}}if(!ok)continue;if(add)++st.new_contacts;else ++st.old_contacts;Q m=k*(r2-s);if(!add)m=-m;for(S t=0;t<3;t++){Q v=m*d[t];f[3*i+t]+=v;f[3*j+t]-=v;}}}}
 public:
 Contact(Q r,Q stiffness,unsigned fac=1):radius(canonical(std::move(r))),k(canonical(std::move(stiffness))),factor(fac){if(radius<=0||k<0||!factor||factor>1024)throw std::invalid_argument("configuration");r2=radius*radius;cell=radius*factor;}
 void reset(V a){if(a.size()%3)throw std::invalid_argument("shape");for(auto&v:a)v=canonical(v);Contact next(radius,k,factor);next.p=std::move(a);S n=next.p.size()/3;next.keys.resize(n);next.slots.resize(n);next.cells.reserve(n);for(S i=0;i<n;i++){Key h;if(!next.key(next.point(i),h)){next.wide=true;next.cells.clear();break;}next.insert(i,h);}next.f=run(next.p,radius,k,Mode::Grid,factor).force;next.valid=true;*this=std::move(next);}
 UpdateStats update(std::vector<Edit> edits,bool rebuild=false){if(!valid)throw std::logic_error("reset required");std::set<S> seen;std::vector<Key> dest;dest.reserve(edits.size());bool fallback=wide||rebuild;for(auto& e:edits){if(e.id>=p.size()/3||!seen.insert(e.id).second)throw std::invalid_argument("invalid or duplicate edit");for(auto&v:e.p)v=canonical(v);Key h{};if(!key(e.p,h))fallback=true;dest.push_back(h);}UpdateStats st;if(fallback){V a=p;for(auto&e:edits){if(point(e.id)!=e.p){++st.moved;for(S t=0;t<3;t++)a[3*e.id+t]=e.p[t];}}if(st.moved){reset(std::move(a));st.rebuilt=true;}st.wide=wide;return st;}
 // Establish a snapshot of genuinely changed IDs before any mutation.
 std::vector<unsigned char> active(p.size()/3,0);std::vector<S> changed;changed.reserve(edits.size());
 for(S e=0;e<edits.size();e++){auto i=edits[e].id;if(point(i)!=edits[e].p){active[i]=1;changed.push_back(e);}}
 st.moved=changed.size();
 // Each unordered pair incident to a changed ID is removed once in the old
 // configuration and inserted once in the final configuration. No intermediate state.
 try{
 for(S e:changed){S i=edits[e].id;apply(i,point(i),keys[i],false,st,active);}
 for(S e:changed){S i=edits[e].id;if(keys[i]!=dest[e]){remove(i);insert(i,dest[e]);}for(S t=0;t<3;t++)p[3*i+t]=std::move(edits[e].p[t]);}
 for(S e:changed){S i=edits[e].id;apply(i,point(i),keys[i],true,st,active);}
 }catch(...){valid=false;throw;}return st;}
 const V& force()const{if(!valid)throw std::logic_error("reset required");return f;}
 const V& positions()const{if(!valid)throw std::logic_error("reset required");return p;}
 bool wide_mode()const{return wide;}
 S inline_bytes()const{S n=p.capacity()*sizeof(Q)+f.capacity()*sizeof(Q)+keys.capacity()*sizeof(Key)+slots.capacity()*sizeof(S)+cells.bucket_count()*sizeof(void*);for(auto& c:cells)n+=sizeof(c)+c.second.capacity()*sizeof(S);return n;}
};
}
