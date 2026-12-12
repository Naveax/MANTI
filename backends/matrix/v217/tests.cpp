#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
using namespace manti::matrix217;
static void require(bool x,const char* s){if(!x)throw std::runtime_error(s);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class z=0;
        for(std::size_t k=0;k<s.k;++k)z+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(z.get_str());
    }
    return c;
}
int main(){
    std::size_t cases=0,vector_scans=0,scalar_scans=0,rejects=0,cold=0,warm=0;
    for(Shape s:{Shape{64,64,64},Shape{65,65,65},Shape{64,67,66}})
    for(std::size_t pos:{std::size_t(0),std::size_t(31),std::size_t(32),s.k*s.n-1,s.k*s.n}){
        Values a(s.m*s.k),b(s.k*s.n,0);
        for(std::size_t i=0;i<a.size();++i)a[i]=i%2?-(I(1)<<20):I(1)<<20;
        if(pos<b.size())b[pos]=-(I(1)<<20);
        auto expected=oracle(s,a,b);
        auto scalar=FlatEntry::admit(s,b,false);require(bool(scalar)&&!scalar->vector_scan(),"V217 scalar scan");++scalar_scans;
        auto direct=FlatEntry::admit(s,b,true);require(bool(direct)&&direct->vector_scan()==available(Isa::avx2),"V217 vector scan");
        if(direct->vector_scan())++vector_scans;
        Workspace w;Stats st;
        PreparedRight p(s,b);
        p.multiply_into(a,w,st);
        require(p.right_payload_bytes()==(pos<b.size()?8u:0u)&&st.retained_right_payload_bytes==p.right_payload_bytes(),"V217 exact payload bytes");
        require(p.output(w)==expected&&!st.reused_output&&st.products==(pos<b.size()?s.m:0),"V217 cold GMP");++cold;
        auto* ptr=w.panel_output.data();
        std::fill(w.panel_output.begin(),w.panel_output.end(),I(-77));
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.reused_output&&w.panel_output.data()==ptr,"V217 stale warm GMP");++warm;
        direct->multiply_into(a,w,st,false);require(w.panel_output==expected,"V217 scalar parity");
        require(p.multiply(a,st)==expected,"V217 owning GMP");
        auto saved=w.panel_output;auto old=st;
        auto bad=a;bad.back()=std::numeric_limits<I>::min();bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.products==old.products,"V217 invalid eliminated A");++rejects;
        bad=b;bad.back()=(I(1)<<20)+1;rejected=false;
        try{PreparedRight q(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V217 invalid B");++rejects;
        if(pos<b.size()){
            auto two=b;two[(pos+1)%b.size()]=1;
            require(!FlatEntry::admit(s,two),"V217 second entry fallback");
            PreparedRight q(s,two);q.multiply_into(a,w,st);
            require(q.output(w)==oracle(s,a,two),"V217 fallback GMP");
        }
        std::fill(b.begin(),b.end(),0);
        p.multiply_into(a,w,st);require(p.output(w)==expected,"V217 immutable B");
        ++cases;
    }
    // Explicit coordinate width and signed value edges. Independent GMP
    // product for the only nonzero output column, with full dense parity.
    std::size_t payload_cases=0,alias_rejects=0,wide_rejects=0;
    for(I v:{-(I(1)<<20),I(1)<<20})
    for(std::size_t row:{std::size_t(0),std::size_t(511)})
    for(std::size_t col:{std::size_t(0),std::size_t(511)}){
        Shape s{64,512,512};
        Values a(s.m*s.k),b(s.k*s.n,0),expected(s.m*s.n,0);
        b[row*s.n+col]=v;
        for(std::size_t i=0;i<a.size();++i)a[i]=i%3?-(I(1)<<20):I(1)<<20;
        for(std::size_t i=0;i<s.m;++i){
            mpz_class product=mpz_class(long(a[i*s.k+row]))*mpz_class(long(v));
            expected[i*s.n+col]=std::stoll(product.get_str());
        }
        PreparedRight p(s,b);Workspace w;Stats st;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&p.right_payload_bytes()==8&&st.retained_right_payload_bytes==8,"V217 compact coordinate/value GMP");
        const auto saved=w.panel_output;const auto* ptr=w.panel_output.data();const auto cap=w.panel_output.capacity();const auto receipt=st;
        bool rejected=false;
        try{p.multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&w.panel_output.capacity()==cap&&st.products==receipt.products&&st.retained_right_payload_bytes==receipt.retained_right_payload_bytes,"V217 same-size alias unchanged");
        ++alias_rejects;
        b[row*s.n+col]=(I(1)<<32)+v;
        rejected=false;
        try{PreparedRight bad(s,b);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V217 high-dword B rejected before narrowing");++wide_rejects;
        auto bad_a=a;bad_a.back()=(I(1)<<32)+1;
        rejected=false;try{p.multiply_into(bad_a,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.products==receipt.products,"V217 high-dword A unchanged");++wide_rejects;
        p.multiply_into(a,w,st,false);require(p.output(w)==expected,"V217 compact scalar parity");
        ++payload_cases;
    }
    require(payload_cases==8&&alias_rejects==8&&wide_rejects==16,"V217 compact payload coverage");
    std::cout<<"V217 payload_cases="<<payload_cases<<" alias_rejects="<<alias_rejects<<" high_dword_rejects="<<wide_rejects<<"\n";
    require(cases==15&&scalar_scans==15&&cold==15&&warm==15&&rejects==30,"V217 fixture domain");
    require(vector_scans==(available(Isa::avx2)?15u:0u),"V217 AVX2 scan coverage");
    std::cout<<"V217 GMP cases="<<cases<<" vector_scans="<<vector_scans<<" scalar_scans="<<scalar_scans<<" cold="<<cold<<" warm="<<warm<<" rejects="<<rejects<<"\n";
}
