#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
#include <tuple>
using namespace manti::matrix226;
static void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
static Values oracle(Shape s,const Values& a,const Values& b){
 Values c(s.m*s.n);
 for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
    mpz_class x=0;for(std::size_t k=0;k<s.k;++k)x+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));c[i*s.n+j]=std::stoll(x.get_str());
 }return c;
}
int main(){
 unsigned cases=0,parity=0,rejects=0,fallback=0;
 for(Shape s:{Shape{1,1,1},Shape{1,9,1},Shape{7,9,5},Shape{16,16,16},Shape{17,19,24},Shape{32,32,32}})
 for(bool zero:{false,true})for(unsigned position:{0u,1u,2u})for(bool negative:{false,true}){
    Values a(s.m*s.k),b(s.k*s.n,0);auto index=position==0?0:position==1?b.size()/2:b.size()-1;
    b[index]=zero?0:negative?-1048576:1048576;
    for(std::size_t i=0;i<a.size();++i)a[i]=i%3==0?-1048576:i%3==1?1048576:0;
    auto expected=oracle(s,a,b);
    PreparedRight q(s,b);manti::matrix225::PreparedRight prev(s,b);Workspace w,old;Stats st,ps;
    require(q.engine_index()==6&&q.route()==(zero?Route::exact_zero:Route::exact_singleton),"V226 new route");
    require(q.right_payload_bytes()==(zero?0u:8u),"V226 payload");
    for(bool simd:{true,false,true}){
        q.multiply_into(a,w,st,simd);prev.multiply_into(a,old,ps,simd);
        require(q.output(w)==expected&&prev.output(old)==expected,"V226 GMP previous parity");
        require(st.products==(zero?0:s.m)&&st.original_a_reads==a.size()&&st.active_b_rows==(zero?0u:1u)&&st.single_entry==!zero,"V226 receipt");
        ++parity;
    }
    auto saved=q.output(w);auto ptr=q.output(w).data();auto rs=receipt(st);
    auto bad=a;bad.back()=std::numeric_limits<I>::min();bool denied=false;
    try{q.multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
    require(denied&&q.output(w)==saved&&q.output(w).data()==ptr&&receipt(st)==rs,"V226 invalid A atomic");++rejects;
    denied=false;try{q.multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}
    require(denied&&q.output(w)==saved&&q.output(w).data()==ptr&&receipt(st)==rs,"V226 alias atomic");++rejects;
    bad=b;bad.back()=std::numeric_limits<I>::max();denied=false;
    try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}require(denied,"V226 invalid B");++rejects;
    bad=b;bad.pop_back();denied=false;try{PreparedRight invalid(s,bad);}catch(const std::invalid_argument&){denied=true;}require(denied,"V226 invalid shape");++rejects;
    if(b.size()>1){
       Values two(b.size(),0);two.front()=1;two.back()=-2;
       PreparedRight other(s,two);require(other.engine_index()!=6&&other.multiply(a,st)==oracle(s,a,two),"V226 two-entry fallback");++fallback;
    }
    std::fill(b.begin(),b.end(),1);require(q.multiply(a,st)==expected,"V226 immutable B");
    ++cases;
 }
 require(cases==72&&parity==216&&rejects==288&&fallback==60,"V226 fixture domain");
 std::cout<<"V226 GMP cases="<<cases<<" previous parity="<<parity<<" rejects="<<rejects<<" fallbacks="<<fallback<<"\n";
}
