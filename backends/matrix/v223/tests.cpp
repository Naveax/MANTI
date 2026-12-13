#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
using namespace manti::matrix223;
static void require(bool x,const char* message){if(!x)throw std::runtime_error(message);}
int main(){
    unsigned cases=0,rejects=0,parity=0;
    for(Shape s:{Shape{64,64,64},Shape{65,67,71},Shape{128,128,128},Shape{256,256,256},Shape{512,512,512}})
    for(bool zero:{false,true})for(unsigned position:{0u,1u,2u})for(bool negative:{false,true}){
        Values b(s.k*s.n,0),a(s.m*s.k);
        const auto k=position==0?0:position==1?s.k/2:s.k-1;
        const auto j=position==0?0:position==1?s.n/2:s.n-1;
        const I value=zero?0:negative?-1048576:1048576;
        b[k*s.n+j]=value;
        for(std::size_t i=0;i<a.size();++i)a[i]=i%2?-1048576:1048576;
        Values expected(s.m*s.n,0);
        for(std::size_t i=0;i<s.m;++i){
            mpz_class z=mpz_class(long(a[i*s.k+k]))*mpz_class(long(value));
            expected[i*s.n+j]=std::stoll(z.get_str());
        }
        PreparedRight q(s,b);manti::matrix222::PreparedRight previous(s,b);
        Workspace w,old;Stats st,ps;
        require(q.route()==(zero?Route::exact_zero:Route::exact_singleton),"V223 special admission");
        require(q.right_payload_bytes()==(zero?0:8),"V223 payload");
        for(bool simd:{true,false,true}){
            q.multiply_into(a,w,st,simd);previous.multiply_into(a,old,ps,simd);
            require(q.output(w)==expected&&previous.output(old)==expected,"V223 GMP/previous parity");
            require(st.products==(zero?0:s.m)&&st.original_a_reads==a.size()&&st.route==ps.route&&st.retained_right_payload_bytes==ps.retained_right_payload_bytes,"V223 receipt");
            require(st.reused_output==ps.reused_output,"V223 reuse");
            ++parity;
        }
        auto before=q.output(w);auto ptr=q.output(w).data();auto receipt=st;
        auto bad=a;bad.back()=std::numeric_limits<I>::min();
        bool denied=false;try{q.multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
        require(denied&&q.output(w)==before&&q.output(w).data()==ptr&&st.products==receipt.products,"V223 invalid A atomic");++rejects;
        denied=false;try{q.multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}
        require(denied&&q.output(w)==before&&q.output(w).data()==ptr&&st.products==receipt.products,"V223 alias atomic");++rejects;
        bad=b;bad.back()=std::numeric_limits<I>::max();denied=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
        require(denied,"V223 invalid B");++rejects;
        std::fill(b.begin(),b.end(),1);
        require(q.multiply(a,st)==expected,"V223 immutable B");++cases;
    }
    require(cases==60&&parity==180&&rejects==180,"V223 fixture domain");
    std::cout<<"V223 GMP cases="<<cases<<" previous parity="<<parity<<" rejects="<<rejects<<"\n";
}
