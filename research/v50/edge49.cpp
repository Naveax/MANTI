#include "profiles49.hpp"
#include <iostream>
using namespace u49;
void check(bool v){if(!v)throw std::runtime_error("edge");}
Q q(long a,long b){return canonical(Q(a,b));}
int main(){size_t tests=0,checks=0;for(unsigned t=1;t<=4;t++)for(unsigned fac=1;fac<=8;fac++){
 V p={q(-1,3),0,0,q(1,5),0,0,q(2,3),0,0,1,0,0};Contact c(q(7,3),q(5,11),{t,fac,2});c.reset(p);check(c.native());
 for(std::vector<Edit> e: {std::vector<Edit>{{0,{q(2,3),0,0}}},std::vector<Edit>{{0,{q(-1,3),0,0}},{1,{q(4,5),0,0}}},std::vector<Edit>{{2,{q(1,17),0,0}}},std::vector<Edit>{{2,{q(2,3),0,0}}}}){auto st=c.update(e);for(auto&x:e)for(S j=0;j<3;j++)p[x.id*3+j]=x.p[j];check(c.force()==run(p,q(7,3),q(5,11),Mode::Brute).force);checks+=p.size();++tests; if(tests%4==1)check(!st.rebuilt&&!st.fallback);if(tests%4==2)check(st.rebuilt&&!st.fallback);if(tests%4==3)check(st.rebuilt&&st.fallback&&!c.native());}
 c.reset(p);check(c.native());auto before=c.force();Q bad;mpz_set_ui(mpq_denref(bad.get_mpq_t()),0);try{c.update({{0,{bad,0,0}}});throw std::runtime_error("accepted");}catch(const std::domain_error&){}check(c.force()==before);checks+=before.size();
 }
 for(S n:{S(1),S(4),S(16)}){V p(n*3);Contact c(Q(1048576),Q(1),{4,1,1});c.reset(p);check(c.native()==(n==1));check(c.force()==run(p,Q(1048576),Q(1),Mode::Brute).force);checks+=p.size();++tests;}
 size_t profiles=0;for(int s=0;s<4;s++)for(S n:{256,1024})for(S m:{S(1),S(8),n/4,n})if(measured_fixed(s,n,m))++profiles;check(profiles==23);std::cout<<"edge scenarios="<<tests<<" comparisons="<<checks<<" fixed profiles="<<profiles<<" denominator rejects=32\n";
}
