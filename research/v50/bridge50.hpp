#pragma once
#include "persistent50.hpp"
namespace u50 {
// Rational bridge: exact native lattice when representable, V49 general path otherwise.
// Once fallback occurs, an explicit reset is required to attempt native again.
class Bridge {
 I scale,R; Q k;Config cfg;std::unique_ptr<Contact> fast;std::unique_ptr<u49::Contact> slow;
 bool initialized()const{return bool(fast)||bool(slow);}
 u49::Config slow_config(S n)const{return {cfg.threads,cfg.factor,cfg.rebuild_percent==101?SIZE_MAX:std::max<S>(1,S((W(n)*cfg.rebuild_percent+99)/100))};}
 Q radius()const{return canonical(Q(long(R),long(scale)));}
 public:
 Bridge(I s,I r,Q stiffness,Config c={}):scale(s),R(r),k(canonical(stiffness)),cfg(c){Contact check(s,r,k,c);}
 bool native()const{return bool(fast);}
 void reset(V p){if(p.size()%3)throw std::invalid_argument("shape");for(auto& v:p)v=canonical(v);auto next=std::make_unique<Contact>(scale,R,k,cfg);try{std::vector<P> a(p.size()/3);for(S i=0;i<a.size();++i)a[i]=next->encode({p[3*i],p[3*i+1],p[3*i+2]});next->reset(std::move(a));}catch(const std::range_error&){auto other=std::make_unique<u49::Contact>(radius(),k,slow_config(p.size()/3));other->reset(std::move(p));slow=std::move(other);fast.reset();return;}fast=std::move(next);slow.reset();}
 Stats update(const std::vector<Edit>& e){if(!initialized())throw std::logic_error("reset required");if(slow)return slow->update(e);S n=fast->native_positions().size();std::vector<unsigned char> seen(n);std::vector<Edit> q=e;for(auto& x:q){if(x.id>=n||seen[x.id]++)throw std::invalid_argument("edit");for(auto& v:x.p)v=canonical(v);}std::vector<NativeEdit> ne;ne.reserve(q.size());try{for(auto& x:q)ne.push_back({x.id,fast->encode(x.p)});}catch(const std::range_error&){auto p=fast->positions();auto other=std::make_unique<u49::Contact>(radius(),k,slow_config(n));other->reset(std::move(p));auto st=other->update(q);st.fallback=true;slow=std::move(other);fast.reset();return st;}return fast->update(ne);}
 V force()const{if(!initialized())throw std::logic_error("reset required");return fast?fast->force():slow->force();}
 V positions()const{if(!initialized())throw std::logic_error("reset required");return fast?fast->positions():slow->positions();}
};
}
