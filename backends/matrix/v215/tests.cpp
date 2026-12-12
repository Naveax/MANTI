#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cfenv>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix215;
static void require(bool condition,const char* text){
    if(!condition)throw std::runtime_error(text);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class total=0;
            for(std::size_t k=0;k<s.k;++k)
                total+=mpz_class(long(a[i*s.k+k]))*
                       mpz_class(long(b[k*s.n+j]));
            c[i*s.n+j]=std::stoll(total.get_str());
        }
    return c;
}
int main(){
    std::mt19937_64 rng(203101);
    std::size_t cases=0,panel=0,fallback=0,zero=0,singleton=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        for(I& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const std::size_t active=
                std::min(k,std::max(std::size_t(2),k/4));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4||profile==5){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+j%unique];
        }
        if(profile==5)
            for(std::size_t t=k/2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==6)
            for(std::size_t t=7;t<k;t+=8)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==7){
            const auto unique=std::min(n,std::size_t(8));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+j%unique];
        }
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Workspace w;Stats st,own,scalar;
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==expected,"V215 exact workspace GMP");
        const auto first_workspace_capacity=PreparedRight::workspace_capacity_bytes(w);
        require(prepared.multiply(a,own,true)==expected,
                "V215 exact owning GMP");
        prepared.multiply_into(a,w,scalar,false);
        require(prepared.output(w)==expected,
                "V215 explicit scalar GMP");
        require(st.route==prepared.route()&&
                st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.retained_right_payload_bytes==
                    prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==first_workspace_capacity&&
                scalar.workspace_capacity_bytes==PreparedRight::workspace_capacity_bytes(w),
                "V215 statistics");
        if(prepared.route()==Route::integer_panel||prepared.route()==Route::fma_panel){
            ++panel;
            require(st.exact_panel&&st.products==
                        std::uint64_t(m)*st.active_b_rows*n,
                    "V215 selected panel work");
        }else if(prepared.route()==Route::previous202)++fallback;
        else if(prepared.route()==Route::tiny_exact||prepared.route()==Route::periodic_exact)require(st.unique_columns>0&&st.products==std::uint64_t(m)*st.active_b_rows*st.unique_columns,"V215 tiny products");
        else {
            const bool one=std::count_if(b.begin(),b.end(),[](I x){return x!=0;})==1;
            require(st.single_entry==one&&st.products==std::uint64_t(m)*st.active_b_rows*(one?1:n),"V215 degenerate products");
        }
        if(profile==1)++zero;
        if(profile==2)++singleton;
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto changed=oracle(s,a,b);
        prepared.multiply_into(a,w,st);
        require(prepared.output(w)==changed,
                "V215 fresh A original B immutability");
        ++cases;
    }
    require(cases==1536&&fallback>0&&
            zero==192&&singleton==192,
            "V215 GMP coverage");


    // Targeted direct execution, rectangular/odd support, multi-chunk,
    // positive and negative extrema, and the INT16_MIN pair hazard.
    std::array<std::size_t,4> executed{};
    std::size_t unsafe=0,wide=0;
    for(std::size_t m:{1u,5u,9u})
    for(std::size_t k:{2u,17u,65u,512u})
    for(I magnitude:{I(63),I(32767),I(32768),I(1)<<20}){
        Shape s{m,k,32};Values a(m*k),b(k*32);
        for(std::size_t j=0;j<a.size();++j)
            a[j]=magnitude==32768?-32768:(j%2?-magnitude:magnitude);
        for(std::size_t j=0;j<b.size();++j)
            b[j]=magnitude==32768?-32768:((j/32+j)%2?32767:-32767);
        if(magnitude==32768)std::fill(b.begin(),b.end(),I(-32768));
        if(k>2)std::fill_n(b.begin()+32,32,I{0});
        const auto expected=oracle(s,a,b);
        NarrowRight direct(s,b);
        for(auto isa:{Isa::scalar,Isa::avx2,Isa::avx512bw,Isa::avx512vnni}){
            if(!available(isa))continue;
            Workspace w;Stats st;
            direct.multiply_into(a,w,st,isa);
            require(w.panel_output==expected,"V215 forced exact ISA");
            if(magnitude==32768||magnitude==(I(1)<<20)){
                require(st.isa==0&&st.pair_budget_used==0,"V215 unsafe pair must not execute");
                if(magnitude==32768)++unsafe;else ++wide;
            }else{
                require(st.isa==unsigned(isa),"V215 requested ISA not executed");
                ++executed[isa==Isa::scalar?0:unsigned(isa)-45];
            }
            const auto saved=w.panel_output;
            const auto packed=w.packed_a;
            const auto saved_stats=st;
            Values invalid=a;invalid[k>2?1:0]=(I(1)<<20)+1;
            bool rejected=false;
            try{direct.multiply_into(invalid,w,st,isa);}catch(const std::range_error&){rejected=true;}
            require(rejected&&w.panel_output==saved&&w.packed_a==packed&&st.isa==saved_stats.isa&&st.products==saved_stats.products,"V215 invalid omitted A coordinate state");
            rejected=false;
            try{direct.multiply_into(w.panel_output,w,st,isa);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&w.panel_output==saved,"V215 alias state");
        }
    }
    require(pair_budget(32768,32768,256)==0&&pair_budget(32767,32767,256)==1&&pair_budget(63,63,256)==256,"V215 exact pair bound");
    for(unsigned i=0;i<4;++i){
        const auto isa=i==0?Isa::scalar:static_cast<Isa>(45+i);
        require(executed[i]==(available(isa)?24u:0u),"V215 target coverage");
        std::cout<<"V215 ISA "<<unsigned(isa)<<" executed="<<executed[i]<<" "<<(available(isa)?"PASS":"UNSUPPORTED")<<"\n";
    }
    // Exercise the real adaptive engine across changed A magnitudes,
    // odd support, retained B immutability and scratch reuse across owners.
    std::size_t mixed=0,fma_exec=0,hybrid_routes=0;
    const bool simd=preferred()!=Isa::scalar;
    const bool has_fma=manti::matrix202::fma512_available()||manti::matrix202::fma256_available();
    for(I bm:{I(63),I(4095),I(32767),I(32768)}){
        Shape s{64,65,64};
        Values b(s.k*s.n),a(s.m*s.k);
        for(auto& x:b)x=I(rng()%(2*bm+1))-bm;
        if(bm==32768)for(auto& x:b)if(x==32768)x=-32768;
        std::fill_n(b.begin()+7*s.n,s.n,I{0});
        std::fill_n(b.begin()+11*s.n,s.n,I{0});
        PreparedRight p(s,b);
        if(simd){
            require(p.route()==((has_fma&&bm>4095)?Route::fma_panel:Route::integer_panel),"V215 adaptive B route");
            ++hybrid_routes;
        }
        Workspace w;Stats st;
        for(I am:{I(63),I(32767),I(32768),I(1)<<20,I(63)}){
            for(auto& x:a)x=I(rng()%(2*am+1))-am;
            if(am==32768)for(auto& x:a)if(x==32768)x=-32768;
            if(am==(I(1)<<20))a[0]=am;
            const auto expected=oracle(s,a,b);
            p.multiply_into(a,w,st);
            require(p.output(w)==expected,"V215 adaptive mixed A GMP");
            if(simd&&has_fma&&(bm>4095||am==(I(1)<<20))){
                require(st.isa==44||st.isa==45,"V215 FMA receipt");
                ++fma_exec;
            }
            p.multiply_into(a,w,st,false);
            require(p.output(w)==expected,"V215 adaptive forced scalar GMP");
            const auto out=p.output(w);const auto packed=w.packed_a;
            const auto compact=w.compact_a;const auto scratch=w.fma_scratch;
            Values bad=a;bad[7]=(I(1)<<20)+1;
            bool rejected=false;
            try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
            require(rejected&&p.output(w)==out&&w.packed_a==packed&&w.compact_a==compact&&w.fma_scratch==scratch,"V215 omitted A range state");
            ++mixed;
        }
        Values b2=b;for(auto& x:b2)x=-x;
        if(bm==32768)for(auto& x:b2)if(x==32768)x=32767;
        PreparedRight p2(s,b2);
        a[0]=I(1)<<20;
        p.multiply_into(a,w,st); // populate scratch with the first owner
        require(p.output(w)==oracle(s,a,b),"V215 first owner wide A");
        p2.multiply_into(a,w,st);
        require(p2.output(w)==oracle(s,a,b2),"V215 cross-owner workspace");
    }
    // Deterministic actual-A boundary: maxB=4095 and maxA=32767
    // permits exactly eight pairs; maxA=32768 still permits eight.
    // Wide A must instead convert the original narrow packed B.
    if(simd&&has_fma){
        Shape sh{64,65,64};
        Values bb(sh.k*sh.n),aa(sh.m*sh.k);
        for(auto& x:bb)x=I(rng()%8191)-4095;
        bb[0]=4095;
        std::fill_n(bb.begin()+7*sh.n,sh.n,I{0});
        std::fill_n(bb.begin()+11*sh.n,sh.n,I{0});
        PreparedRight p(sh,bb);
        require(p.route()==Route::integer_panel,"V215 exact threshold B");
        Workspace w;Stats st;
        for(I edge:{I(32767),I(-32768),I(1)<<20,I(63)}){
            std::fill(aa.begin(),aa.end(),edge);
            p.multiply_into(aa,w,st);
            require(p.output(w)==oracle(sh,aa,bb),"V215 threshold parity");
            if(edge==(I(1)<<20)){
                require((st.isa==44||st.isa==45)&&st.pair_budget_used==0,"V215 wide A conversion receipt");
                require(w.fma_scratch.size()==63*sh.n,"V215 compact scratch size");
            }else{
                require(st.isa==unsigned(preferred()),"V215 integer boundary receipt");
                require(st.pair_budget_used==(edge==63?32u:8u),"V215 exact eight-pair receipt");
            }
            const auto saved=w.panel_output;
            const auto compact=w.compact_a;
            const auto scratch=w.fma_scratch;
            bool rejected=false;
            try{p.multiply_into(w.compact_a,w,st);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&w.panel_output==saved&&w.compact_a==compact&&w.fma_scratch==scratch,"V215 compact alias");
        }
        std::cout<<"V215 deterministic_threshold_cases=4 PASS\n";
    }else std::cout<<"V215 deterministic_threshold_cases=0 UNSUPPORTED\n";
    // Deterministic support admission, including formerly missed 25%.
    std::size_t support_cases=0,support_fma=0,support_fallback=0;
    for(std::size_t active:{16u,32u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(bool repeated:{false,true}){
        Shape s{64,64,64};Values a(s.m*s.k),b(s.k*s.n,I{0});
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(std::size_t k=0;k<active;++k)
            for(std::size_t j=0;j<s.n;++j)
                b[k*s.n+j]=I(repeated?j%4:j)*(k%2?-1:1);
        if(mag>63)b[3*s.n]=mag;
        PreparedRight p(s,b);Workspace w;Stats st;
        p.multiply_into(a,w,st);
        require(p.output(w)==oracle(s,a,b),"V215 support GMP");
        if(simd&&!repeated&&(mag<=32767||has_fma)){
            const bool expect_fma=has_fma&&mag>4095;
            require(p.route()==(expect_fma?Route::fma_panel:Route::integer_panel),"V215 support route");
            require(st.active_b_rows==active&&st.products==std::uint64_t(s.m)*active*s.n,"V215 exact eliminated products");
            if(expect_fma){require(st.isa==44||st.isa==45,"V215 support FMA receipt");++support_fma;}
        }
        if(repeated){
            if(mag==63&&available(Isa::avx2))
                require(p.route()==Route::periodic_exact&&st.unique_columns==4,"V215 proven repeat admission");
            else{
                require(p.route()==Route::previous202,"V215 broken repeat rejection");
                ++support_fallback;
            }
        }
        p.multiply_into(a,w,st,false);
        require(p.output(w)==oracle(s,a,b),"V215 support forced scalar");
        const auto saved=p.output(w);
        Values bad=a;bad[s.k-1]=(I(1)<<20)+1;
        bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved,"V215 invalid original A state");
        Values bad_b=b;bad_b.back()=(I(1)<<20)+1;
        rejected=false;
        try{PreparedRight invalid(s,bad_b);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V215 invalid original B range");
        ++support_cases;
    }
    require(support_cases==18&&support_fallback==(available(Isa::avx2)?6u:9u),"V215 support coverage");
    std::cout<<"V215 support_cases="<<support_cases<<" support_fma_receipts="<<support_fma<<" repeated_fallback="<<support_fallback<<"\n";
    // Explicit AVX2 path on any supporting host, even if a wider ISA
    // is preferred. Exercise both column halves, odd compact support,
    // 4/2/1 row tails, one-chunk and one-pair widening.
    std::size_t fused_cases=0;
    if(available(Isa::avx2)){
        for(std::size_t m:{1u,2u,7u})
        for(std::size_t n:{16u,48u})
        for(I mag:{I(63),I(32767)}){
            Shape s{m,35,n};Values a(s.m*s.k),b(s.k*s.n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
            a.front()=mag;b.front()=mag;
            std::fill_n(b.begin()+3*n,n,I{0});
            std::fill_n(b.begin()+12*n,n,I{0});
            NarrowRight p(s,b);Workspace w;Stats st;
            const auto expected=oracle(s,a,b);
            p.multiply_into(a,w,st,Isa::avx2);
            require(w.panel_output==expected&&st.isa==46&&st.active_b_rows==33,"V215 fused AVX2 parity/receipt");
            require(st.pair_budget_used==(mag==63?17u:1u),"V215 fused chunk budget");
            p.multiply_into(a,w,st,Isa::avx2);
            require(w.panel_output==expected&&st.reused_output,"V215 fused reusable output");
            ++fused_cases;
        }
        require(fused_cases==12,"V215 fused coverage");
    }
    std::cout<<"V215 fused_avx2_cases="<<fused_cases<<" "<<(fused_cases?"PASS":"UNSUPPORTED")<<"\n";
    // Dedicated zero/singleton path. Signed20 extremes, rectangular
    // tails, immutable B, full A validation and no output mutation.
    std::size_t special_cases=0,singleton_simd=0,validation_simd=0;
    for(std::size_t m:{1u,7u,64u})
    for(std::size_t k:{1u,17u,64u})
    for(std::size_t n:{3u,16u,65u})
    for(bool one:{false,true}){
        Shape s{m,k,n};Values a(m*k),b(k*n,I{0});
        for(std::size_t i=0;i<a.size();++i)a[i]=i%2?(I(1)<<20):-(I(1)<<20);
        if(one)for(std::size_t j=0;j<n;++j)b[(k/2)*n+j]=j%2?-(I(1)<<20):(I(1)<<20);
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        require(p.route()==(one?Route::exact_singleton:Route::exact_zero),"V215 special route");
        require(p.right_payload_bytes()==(one?n*sizeof(std::int32_t):0),"V215 special payload");
        std::fill(b.begin(),b.end(),I{123}); // caller mutation cannot affect prepared B
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.original_a_reads==a.size()&&st.active_b_rows==std::size_t(one)&&
            st.products==std::uint64_t(m)*n*std::size_t(one),"V215 special exact result");
        if(available(Isa::avx2)&&a.size()>=4){require(st.validation_avx2,"V215 validation receipt");++validation_simd;}
        if(one&&available(Isa::avx2)&&n>=4){require(st.isa==49,"V215 singleton SIMD receipt");++singleton_simd;}
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.isa==0&&!st.validation_avx2&&st.reused_output,"V215 scalar/reuse");
        const auto saved=p.output(w);const auto saved_stats=st;
        for(I v:{(I(1)<<20)+1,-(I(1)<<20)-1,std::numeric_limits<I>::min(),std::numeric_limits<I>::max()}){
            Values bad=a;bad.back()=v;bool rejected=false;
            try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
            require(rejected&&p.output(w)==saved&&st.products==saved_stats.products&&st.isa==saved_stats.isa,"V215 bad A unchanged");
            Values bad_b(k*n,I{0});bad_b.back()=v;rejected=false;
            try{PreparedRight invalid(s,bad_b);}catch(const std::range_error&){rejected=true;}
            require(rejected,"V215 bad B rejected");
        }
        bool rejected=false;
        try{p.multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected&&p.output(w)==saved,"V215 output alias unchanged");
        // Workspace reuse across distinct zero and singleton owners.
        Values other(k*n,I{0});if(!one)other[(k/2)*n]=I(123);
        PreparedRight q(s,other);q.multiply_into(a,w,st);
        require(q.output(w)==oracle(s,a,other),"V215 cross owner");
        ++special_cases;
    }
    require(special_cases==54,"V215 special coverage");
    std::cout<<"V215 special_cases="<<special_cases<<" singleton_simd="<<singleton_simd<<" validation_simd="<<validation_simd<<"\n";
    std::size_t tiny_cases=0,tiny4_cases=0;
    for(std::size_t m:{3u,16u,32u})
    for(std::size_t n:{16u,32u})
    for(std::size_t period:{4u,8u,16u})
    for(bool sparse:{false,true}){
        Shape s{m,17,n};
        const auto active=sparse?std::size_t(9):s.k;
        Values a(s.m*s.k),b(s.k*s.n,I{0});
        for(auto& x:a)x=I(rng()%((I(1)<<21)+1))-(I(1)<<20);
        for(std::size_t k=0;k<active;++k)
            for(std::size_t j=0;j<s.n;++j)
                b[k*s.n+j]=I((j%period)+1)*((k%2)?-1:1);
        for(std::size_t j=0;j<s.n;++j)if(j%period==0)b[j]=I(1)<<20;
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        require(p.route()==Route::tiny_exact,"V215 tiny route");
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.active_b_rows==active&&st.unique_columns==period&&
                st.products==std::uint64_t(m)*active*period,"V215 exact reduction");
        if(available(Isa::avx2)&&period==4&&st.products>=128){
            require(st.isa==51,"V215 tiny4 receipt");++tiny4_cases;
        }
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.isa==0,"V215 tiny scalar");
        const auto out=w.panel_output,compact=w.compact_a,reduced=w.tiny_output;
        Values bad=a;bad.back()=(I(1)<<20)+1;
        bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&w.panel_output==out&&w.compact_a==compact&&w.tiny_output==reduced,"V215 tiny invalid A state");
        rejected=false;
        try{p.multiply_into(w.tiny_output,w,st);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected&&w.panel_output==out,"V215 tiny alias");
        Values corrupt=b;corrupt.back()=-(I(1)<<20)-1;
        rejected=false;
        try{PreparedRight q(s,corrupt);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V215 tiny invalid B");
        // Same prepared object must ignore caller mutation.
        const auto original=b;b[0]=0;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V215 tiny immutable B");
        PreparedRight q(s,b);q.multiply_into(a,w,st);
        require(q.output(w)==oracle(s,a,b),"V215 tiny cross-owner");
        // A mismatch in the last original coordinate must break the
        // period instead of silently eliminating it.
        Values mismatch=original;
        if(period<n){
            mismatch[(active-1)*n+n-1]+=1;
            PreparedRight z(s,mismatch);z.multiply_into(a,w,st);
            require(z.output(w)==oracle(s,a,mismatch)&&st.unique_columns==n,"V215 last-coordinate period proof");
        }
        ++tiny_cases;
    }
    require(tiny_cases==36,"V215 tiny coverage");
    std::cout<<"V215 tiny_cases="<<tiny_cases<<" tiny4_receipts="<<tiny4_cases<<"\n";
    // Independent magnitude oracle on every vector lane and scalar tail.
    // In particular +/-32768 must produce the same magnitude but
    // different signed16 admissibility. INT64_MIN/MAX must be rejected.
    std::size_t magnitude_cases=0,magnitude_rejects=0,panel_validation_cases=0;
    for(std::size_t len:{1u,3u,4u,5u,7u,8u,9u,17u})
        for(std::size_t lane=0;lane<len;++lane){
            Values a(len,I{0});
            for(I x:{I(0),I(-1),I(1),I(-32768),I(32767),I(32768),-(I(1)<<20),I(1)<<20}){
                a[lane]=x;
                const I expected=x<0?-x:x;
                for(bool simd_requested:{false,true}){
                    if(simd_requested&&!available(Isa::avx2))continue;
                    const auto p=magnitude_values(a.data(),a.size(),simd_requested);
                    require(p.maximum==expected&&p.narrow==(x>=-32768&&x<=32767),"V215 exact magnitude lane");
                    ++magnitude_cases;
                }
            }
            for(I x:{std::numeric_limits<I>::min(),std::numeric_limits<I>::max(),-(I(1)<<20)-1,(I(1)<<20)+1}){
                a[lane]=x;
                for(bool simd_requested:{false,true}){
                    if(simd_requested&&!available(Isa::avx2))continue;
                    bool rejected=false;
                    try{(void)magnitude_values(a.data(),a.size(),simd_requested);}catch(const std::range_error&){rejected=true;}
                    require(rejected,"V215 invalid magnitude lane");
                    ++magnitude_rejects;
                }
            }
        }
    for(I bm:{I(63),I(32767),I(1)<<20}){
        Shape s{64,65,64};Values a(s.m*s.k),b(s.k*s.n);
        for(auto& x:b)x=I(rng()%(2*bm+1))-bm;
        b[0]=bm;
        std::fill_n(b.begin()+7*s.n,s.n,I{0});
        std::fill_n(b.begin()+11*s.n,s.n,I{0});
        PreparedRight p(s,b);Workspace w;Stats st;
        for(I edge:{I(0),I(-32768),I(32768),I(1)<<20}){
            std::fill(a.begin(),a.end(),edge);
            const auto expected=oracle(s,a,b);
            p.multiply_into(a,w,st);
            require(p.output(w)==expected,"V215 panel proof GMP");
            if(p.route()==Route::integer_panel||p.route()==Route::fma_panel){
                if(available(Isa::avx2))require(st.validation_avx2,"V215 vector proof receipt");
                if(p.route()==Route::fma_panel)require(st.pair_budget_used==0,"V215 no integer budget for prepared FMA");
            }
            const auto out=w.panel_output,compact=w.compact_a;
            const auto packed=w.packed_a;const auto scratch=w.fma_scratch;
            Values bad=a;bad[7]=std::numeric_limits<I>::min();
            bool rejected=false;
            try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
            require(rejected&&w.panel_output==out&&w.compact_a==compact&&w.packed_a==packed&&w.fma_scratch==scratch,"V215 invalid omitted A state");
            p.multiply_into(a,w,st,false);
            require(p.output(w)==expected&&!st.validation_avx2,"V215 forced scalar proof");
            ++panel_validation_cases;
        }
    }
    require(panel_validation_cases==12,"V215 panel proof coverage");
    const auto factor=available(Isa::avx2)?2u:1u;
    require(magnitude_cases==432*factor&&magnitude_rejects==216*factor,"V215 magnitude coverage");
    std::cout<<"V215 magnitude_cases="<<magnitude_cases<<" magnitude_rejects="<<magnitude_rejects<<" panel_validation_cases="<<panel_validation_cases<<"\n";
    // Noncontiguous odd support, full signed20 extremes, all row tails.
    // Direct periodic writes must not depend on either scratch buffer.
    std::size_t direct_cases=0,direct_receipts=0;
    for(std::size_t m:{3u,4u,7u,16u,32u})
    for(std::size_t n:{4u,16u,32u})
    for(I mag:{I(63),I(1)<<20}){
        Shape s{m,17,n};Values a(s.m*s.k),b(s.k*s.n,I{0});
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        std::size_t active=0;
        for(std::size_t k=0;k<s.k;++k){
            if(k%3==2||k==15)continue;
            ++active;
            for(std::size_t j=0;j<n;++j)
                b[k*n+j]=(j%4==0?mag:I(j%4))*((k%2)?-1:1);
        }
        require(active==11,"V215 test support");
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        require(p.route()==Route::tiny_exact,"V215 direct route");
        w.compact_a.assign(13,I(-777));w.tiny_output.assign(19,I(888));
        const auto compact=w.compact_a,scratch=w.tiny_output;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.active_b_rows==active&&st.unique_columns==4&&
                st.products==std::uint64_t(m)*active*4,"V215 direct exact result");
        if(available(Isa::avx2)){
            require(st.isa==51&&w.compact_a==compact&&w.tiny_output==scratch,"V215 no scratch receipt");
            ++direct_receipts;
        }
        const auto saved=w.panel_output,old_compact=w.compact_a,old_scratch=w.tiny_output;
        Values bad=a;bad[2]=(I(1)<<20)+1;
        bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&w.panel_output==saved&&w.compact_a==old_compact&&w.tiny_output==old_scratch,"V215 omitted A reject");
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.isa==0,"V215 direct scalar control");
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.reused_output,"V215 direct reuse");
        ++direct_cases;
    }
    require(direct_cases==30&&direct_receipts==(available(Isa::avx2)?30u:0u),"V215 direct coverage");
    std::cout<<"V215 direct_cases="<<direct_cases<<" direct_receipts="<<direct_receipts<<"\n";
    // Medium and large exact period cases. Check original invalid
    // coordinates, false-period rejection, no scratch copies, scalar
    // parity, immutable B and mixed-owner workspace.
    std::size_t periodic_cases=0,periodic4=0,periodic8=0;
    for(std::size_t m:{33u,64u})
    for(std::size_t n:{64u,128u})
    for(std::size_t period:{4u,8u})
    for(I mag:{I(63),I(1)<<20}){
        Shape s{m,33,n};Values a(s.m*s.k),b(s.k*s.n,I{0});
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        std::size_t active=0;
        for(std::size_t k=0;k<s.k;++k){
            if(k%3==1)continue;
            ++active;
            for(std::size_t j=0;j<s.n;++j)
                b[k*n+j]=(j%period==0?mag:I(j%period))*((k%2)?-1:1);
        }
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        w.compact_a.assign(7,I(-71));w.tiny_output.assign(11,I(81));
        const auto compact=w.compact_a,scratch=w.tiny_output;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V215 periodic GMP");
        if(available(Isa::avx2)){
            require(p.route()==Route::periodic_exact&&st.active_b_rows==active&&st.unique_columns==period&&
                    st.products==std::uint64_t(m)*active*period&&st.isa==(period==4?52u:53u)&&
                    w.compact_a==compact&&w.tiny_output==scratch,"V215 direct periodic receipt");
            if(period==4)++periodic4;else ++periodic8;
        }
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.isa==0,"V215 periodic scalar");
        const auto saved=p.output(w),old_compact=w.compact_a,old_scratch=w.tiny_output;
        Values bad=a;bad[1]=std::numeric_limits<I>::min();
        bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved&&w.compact_a==old_compact&&w.tiny_output==old_scratch,"V215 invalid omitted A");
        Values corrupt=b;corrupt[(s.k-1)*n+n-1]=(I(1)<<20)+1;
        rejected=false;
        try{PreparedRight q(s,corrupt);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V215 invalid B outside prefix");
        corrupt=b;corrupt[(s.k-1)*n+n-1]=I(19);
        PreparedRight q(s,corrupt);
        require(q.route()!=Route::periodic_exact,"V215 broken period must not admit");
        q.multiply_into(a,w,st);
        require(q.output(w)==oracle(s,a,corrupt),"V215 mismatch exact fallback");
        std::fill(b.begin(),b.end(),I{0});
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V215 prepared B ownership");
        ++periodic_cases;
    }
    require(periodic_cases==16,"V215 periodic coverage");
    require(periodic4==(available(Isa::avx2)?8u:0u)&&periodic8==(available(Isa::avx2)?8u:0u),"V215 periodic SIMD coverage");
    std::cout<<"V215 periodic_cases="<<periodic_cases<<" periodic4_receipts="<<periodic4<<" periodic8_receipts="<<periodic8<<"\n";
    // Exercise prepared B conversion across all four lanes, rectangular
    // tiny tails and odd support. An invalid high dword must never
    // pass because the low signed32 dword happens to be in range.
    std::size_t prep_cases=0,prep_rejects=0,prep_fma=0;
    for(std::size_t n:{8u,9u,15u,16u,17u,31u,32u,64u,80u}){
        const bool tiny=n<=32;
        Shape s{tiny?7u:64u,tiny?9u:33u,n};
        Values a(s.m*s.k),b(s.k*s.n,I{0});
        for(auto& x:a)x=I(rng()%((I(1)<<21)+1))-(I(1)<<20);
        for(std::size_t k=0;k<s.k;++k){
            if(k==2||k==5)continue;
            for(std::size_t j=0;j<n;++j)
                b[k*n+j]=I(rng()%((I(1)<<21)+1))-(I(1)<<20);
        }
        for(std::size_t lane=0;lane<4;++lane){
            b[0]=(I(1)<<20);b[lane]=-(I(1)<<20);
            b[3*n+lane]=I(32768);b[4*n+lane]=I(-32768);
            const auto expected=oracle(s,a,b);
            PreparedRight p(s,b);Workspace w;Stats st;
            p.multiply_into(a,w,st);
            require(p.output(w)==expected,"V215 prepared lane parity");
            if(tiny)require(p.route()==Route::tiny_exact,"V215 tiny prep route");
            else if(available(Isa::avx2)&&has_fma){
                require(p.route()==Route::fma_panel&&(st.isa==44||st.isa==45),"V215 wide packed FMA receipt");
                ++prep_fma;
            }
            p.multiply_into(a,w,st,false);
            require(p.output(w)==expected,"V215 prepared scalar parity");
            const auto saved=p.output(w);
            // Four lanes plus last coordinate in an eliminated B row.
            for(I bad:{(I(1)<<32)+1,-(I(1)<<32),std::numeric_limits<I>::min(),(I(1)<<20)+1}){
                Values corrupt=b;corrupt[2*n+lane]=bad;
                bool rejected=false;
                try{PreparedRight invalid(s,corrupt);}catch(const std::range_error&){rejected=true;}
                require(rejected&&p.output(w)==saved,"V215 invalid B packed lane");
                ++prep_rejects;
                corrupt=b;corrupt[5*n+n-1]=bad;rejected=false;
                try{PreparedRight invalid(s,corrupt);}catch(const std::range_error&){rejected=true;}
                require(rejected,"V215 invalid B packed tail");
                ++prep_rejects;
            }
            ++prep_cases;
        }
    }
    require(prep_cases==36&&prep_rejects==288,"V215 preparation coverage");
    require(prep_fma==((available(Isa::avx2)&&has_fma)?8u:0u),"V215 FMA preparation coverage");
    std::cout<<"V215 prep_cases="<<prep_cases<<" prep_rejects="<<prep_rejects<<" prep_fma_receipts="<<prep_fma<<"\n";
    // One entry at a proven original row/column, rectangular tails,
    // full signed20 extrema, stale output and cross-owner reuse.
    std::size_t entry_cases=0,entry_rejects=0;
    for(std::size_t m:{1u,7u,64u,256u})
    for(std::size_t n:{1u,3u,16u,65u,256u})
    for(I mag:{-(I(1)<<20),I(1)<<20}){
        Shape s{m,17,n};Values a(m*s.k),b(s.k*n,I{0});
        for(auto& x:a)x=I(rng()%((I(1)<<21)+1))-(I(1)<<20);
        const auto row=std::size_t(9),col=n/2;
        a[row]=-(I(1)<<20);b[row*n+col]=mag;
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        require(p.route()==Route::exact_singleton&&p.right_payload_bytes()==sizeof(std::int32_t)+sizeof(std::uint16_t),"V215 entry payload");
        w.panel_output.assign(m*n,I(-719));
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.single_entry&&st.products==m&&
                st.active_b_rows==1&&st.reused_output&&st.isa==0,"V215 exact entry receipt");
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.single_entry&&!st.validation_avx2,"V215 scalar entry receipt");
        const auto saved=p.output(w);const auto old=st;
        Values bad=a;bad.back()=std::numeric_limits<I>::min();
        bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved&&st.products==old.products&&st.single_entry,"V215 omitted A reject");
        ++entry_rejects;
        Values corrupt=b;corrupt.back()=(I(1)<<20)+1;
        rejected=false;
        try{PreparedRight q(s,corrupt);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V215 omitted B reject");
        ++entry_rejects;
        // Check both single and dense singleton owners sharing output.
        if(n>1){
            b[row*n+(col+1)%n]=I(91);
            PreparedRight q(s,b);q.multiply_into(a,w,st);
            require(q.output(w)==oracle(s,a,b)&&!st.single_entry&&st.products==m*n,"V215 second entry not eliminated");
        }
        Values zero(s.k*n,I{0});
        PreparedRight z(s,zero);z.multiply_into(a,w,st);
        require(z.output(w)==Values(m*n,I{0})&&!st.single_entry&&st.products==0,"V215 zero owner");
        p.multiply_into(a,w,st);
        require(p.output(w)==expected&&st.single_entry,"V215 immutable single entry");
        ++entry_cases;
    }
    require(entry_cases==40&&entry_rejects==80,"V215 single-entry coverage");
    std::cout<<"V215 entry_cases="<<entry_cases<<" entry_rejects="<<entry_rejects<<"\n";
    // Dense dot proof: vector boundaries and scalar tails, both periods,
    // signed20 extremes, invalid A/B and immutable prepared columns.
    std::size_t dense_cases=0,dense256=0,dense512=0,forced256=0,forced512=0,request_rejects=0,hardware_rejects=0;
    for(std::size_t k:{128u,129u,135u})
    for(std::size_t period:{4u,8u})
    for(bool tail_width:{false,true})
    for(I mag:{I(63),I(1)<<20}){
        Shape s{65,k,tail_width?64+period:64};Values a(s.m*k),b(k*s.n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(std::size_t q=0;q<k;++q)
            for(std::size_t j=0;j<s.n;++j)
                b[q*s.n+j]=(j%period==0?mag:I(j%period))*(q%2?-1:1);
        a.back()=-mag;
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V215 dense dot GMP");
        if(available(Isa::avx2)){
            require(p.route()==Route::periodic_exact&&st.unique_columns==period&&
                st.active_b_rows==k&&st.products==std::uint64_t(s.m)*k*period&&
                p.right_payload_bytes()==k*(sizeof(std::uint16_t)+period*sizeof(I))&&
                w.compact_a.empty()&&w.tiny_output.empty(),"V215 dense proof receipt");
            require(st.isa==(available(Isa::avx512bw)?55u:54u),"V215 dense ISA receipt");
            if(st.isa==55)++dense512;else ++dense256;
            auto direct=PeriodicRight::admit(s,b);
            require(bool(direct),"V215 explicit dense admission");
            Workspace forced;Stats actual;
            forced.panel_output.assign(s.m*s.n,I(-919));
            direct->multiply_into(a,forced,actual,true,Isa::avx2);
            require(actual.isa==54&&forced.panel_output==expected&&actual.validation_avx2,
                    "V215 explicit dense AVX2 GMP");
            ++forced256;
            if(available(Isa::avx512bw)){
                direct->multiply_into(a,forced,actual,true,Isa::avx512bw);
                require(actual.isa==55&&forced.panel_output==expected,
                        "V215 explicit dense AVX512 GMP");
                ++forced512;
            }
            // Seed non-output scratch as well: a rejected request cannot modify or reallocate it.
            forced.compact_a={I(11),I(-12)};forced.tiny_output={I(-13)};
            forced.fma_scratch={14.0,-15.0};forced.packed_a={16,-17};
            const auto kept=forced.panel_output;const auto receipt=actual;
            const auto* output_ptr=forced.panel_output.data();
            const auto* compact_ptr=forced.compact_a.data();
            const auto* tiny_ptr=forced.tiny_output.data();
            const auto* fma_ptr=forced.fma_scratch.data();
            const auto* packed_ptr=forced.packed_a.data();
            const auto output_cap=forced.panel_output.capacity();
            const auto compact_cap=forced.compact_a.capacity();
            const auto tiny_cap=forced.tiny_output.capacity();
            const auto fma_cap=forced.fma_scratch.capacity();
            const auto packed_cap=forced.packed_a.capacity();
            const auto unchanged=[&]{
                return forced.panel_output==kept&&forced.compact_a==Values{I(11),I(-12)}&&
                    forced.tiny_output==Values{I(-13)}&&forced.fma_scratch==std::vector<double>{14.0,-15.0}&&
                    forced.packed_a==std::vector<std::int32_t>{16,-17}&&
                    forced.panel_output.data()==output_ptr&&forced.compact_a.data()==compact_ptr&&
                    forced.tiny_output.data()==tiny_ptr&&forced.fma_scratch.data()==fma_ptr&&forced.packed_a.data()==packed_ptr&&
                    forced.panel_output.capacity()==output_cap&&forced.compact_a.capacity()==compact_cap&&
                    forced.tiny_output.capacity()==tiny_cap&&forced.fma_scratch.capacity()==fma_cap&&forced.packed_a.capacity()==packed_cap&&
                    actual.route==receipt.route&&actual.original_a_reads==receipt.original_a_reads&&
                    actual.active_b_rows==receipt.active_b_rows&&actual.pair_budget_used==receipt.pair_budget_used&&
                    actual.unique_columns==receipt.unique_columns&&actual.retained_right_payload_bytes==receipt.retained_right_payload_bytes&&
                    actual.workspace_capacity_bytes==receipt.workspace_capacity_bytes&&actual.products==receipt.products&&
                    actual.isa==receipt.isa&&actual.panel_avx2==receipt.panel_avx2&&actual.reused_output==receipt.reused_output&&
                    actual.exact_panel==receipt.exact_panel&&actual.validation_avx2==receipt.validation_avx2&&actual.single_entry==receipt.single_entry;
            };
            if(!available(Isa::avx512bw)){
                bool rejected=false;
                try{direct->multiply_into(a,forced,actual,true,Isa::avx512bw);}
                catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),"V215 hardware unavailable AVX512 unchanged");
                ++hardware_rejects;
            }
            for(auto req:{Isa::scalar,Isa::avx512vnni}){
                bool rejected=false;
                try{direct->multiply_into(a,forced,actual,true,req);}
                catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),
                        "V215 invalid dense request unchanged");
                ++request_rejects;
            }
            bool rejected=false;
            try{direct->multiply_into(a,forced,actual,false,Isa::avx2);}
            catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&unchanged(),
                    "V215 disabled dense request unchanged");
            ++request_rejects;
            Values invalid=a;invalid.back()=std::numeric_limits<I>::min();
            rejected=false;
            try{direct->multiply_into(invalid,forced,actual,true,Isa::avx2);}
            catch(const std::range_error&){rejected=true;}
            require(rejected&&unchanged(),
                    "V215 forced AVX2 invalid A unchanged");
        }
        p.multiply_into(a,w,st,false);
        require(p.output(w)==expected&&st.isa==0,"V215 dense scalar parity");
        const auto saved=p.output(w);
        Values invalid=a;invalid.back()=std::numeric_limits<I>::min();
        bool rejected=false;
        try{p.multiply_into(invalid,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved,"V215 dense invalid A");
        Values bad=b;bad.back()=(I(1)<<20)+1;rejected=false;
        try{PreparedRight q(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V215 dense invalid B");
        std::fill(b.begin(),b.end(),I{0});
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V215 dense immutable B");
        ++dense_cases;
    }
    require(dense_cases==24&&dense256+dense512==(available(Isa::avx2)?24u:0u),"V215 dense coverage");
    require(forced256==(available(Isa::avx2)?24u:0u)&&
            forced512==(available(Isa::avx2)&&available(Isa::avx512bw)?24u:0u)&&
            request_rejects==(available(Isa::avx2)?72u:0u),"V215 explicit dense coverage");
    require(hardware_rejects==(available(Isa::avx2)&&!available(Isa::avx512bw)?24u:0u),"V215 unavailable hardware coverage");
    std::cout<<"V215 hardware_dense512_rejects="<<hardware_rejects<<"\n";
    std::cout<<"V215 dense_cases="<<dense_cases<<" dense256_receipts="<<dense256<<" dense512_receipts="<<dense512<<"\n";
    std::cout<<"V215 forced_dense256="<<forced256<<" forced_dense512="<<forced512<<" dense_request_rejects="<<request_rejects<<"\n";
    require(mixed==20,"V215 mixed coverage");
    std::cout<<"V215 mixed_cases="<<mixed<<" hybrid_routes="<<hybrid_routes<<" fma_execution_receipts="<<fma_exec<<"\n";
    std::cout<<"V215 GMP cases="<<cases<<" new_panel="<<panel<<" fallback="<<fallback<<" unsafe_pair_fallback="<<unsafe<<" wide_A_fallback="<<wide<<"\n";
}
