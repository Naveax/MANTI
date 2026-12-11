#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cfenv>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix203;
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
        require(prepared.output(w)==expected,"V203 exact workspace GMP");
        require(prepared.multiply(a,own,true)==expected,
                "V203 exact owning GMP");
        prepared.multiply_into(a,w,scalar,false);
        require(prepared.output(w)==expected,
                "V203 explicit scalar GMP");
        require(st.route==prepared.route()&&
                st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.retained_right_payload_bytes==
                    prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w),
                "V203 statistics");
        if(prepared.route()==Route::exact_fma_panel){
            ++panel;
            require(st.exact_panel&&st.products==
                        std::uint64_t(m)*st.active_b_rows*n,
                    "V203 selected panel work");
        }else ++fallback;
        if(profile==1)++zero;
        if(profile==2)++singleton;
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto changed=oracle(s,a,b);
        prepared.multiply_into(a,w,st);
        require(prepared.output(w)==changed,
                "V203 fresh A original B immutability");
        ++cases;
    }
    require(cases==1536&&fallback>0&&
            zero==192&&singleton==192,
            "V203 GMP coverage");

    // Force the new packed path at odd m/k and signed20 extrema. n must
    // be a whole 16-column panel; original B must remain immutable.
    Shape odd{135,129,144};
    Values a(odd.m*odd.k),b(odd.k*odd.n);
    for(std::size_t i=0;i<a.size();++i)
        a[i]=i%3?I(1)<<20:-(I(1)<<20);
    for(std::size_t k=0;k<odd.k;++k)
        for(std::size_t j=0;j<odd.n;++j)
            b[k*odd.n+j]=(k%2)?
                -(I(1)<<20)+I(53*j+7*k):
                (I(1)<<20)-I(53*j+7*k);
    PreparedRight p(odd,b);
    if(fma512_available()||fma256_available())
        require(p.route()==Route::exact_fma_panel,"odd signed20 panel admission");
    const auto expected=oracle(odd,a,b);
    b.assign(b.size(),-7);
    Workspace w;Stats st;
    p.multiply_into(a,w,st);
    require(p.output(w)==expected,"odd 8/4/2/1-row binary64 exact GMP");
    if(fma512_available())
        require(st.panel_avx2&&st.isa==44,"V203 AVX512 exact FMA executed");
    else if(fma256_available())
        require(st.panel_avx2&&st.isa==45,"V203 AVX2 exact FMA executed");
    p.multiply_into(a,w,st,false);
    require(p.output(w)==expected&&!st.panel_avx2,
            "V203 scalar forced exact parity");

    const auto before=w.panel_output;
    Stats sentinel;sentinel.products=735;
    sentinel.original_a_reads=339;
    try{p.multiply_into({1},w,sentinel);
        throw std::runtime_error("invalid A shape accepted");}
    catch(const std::invalid_argument&){}
    Values invalid_a=a;invalid_a[odd.k-1]=INT64_MIN;
    try{p.multiply_into(invalid_a,w,sentinel);
        throw std::runtime_error("invalid original A accepted");}
    catch(const std::range_error&){}
    try{p.multiply_into(w.panel_output,w,sentinel);
        throw std::runtime_error("A aliases panel output accepted");}
    catch(const std::invalid_argument&){}
    try{p.multiply_into(w.legacy.legacy.legacy.output,w,sentinel);
        throw std::runtime_error("A aliases legacy output accepted");}
    catch(const std::invalid_argument&){}
    require(w.panel_output==before&&sentinel.products==735&&
            sentinel.original_a_reads==339,
            "failed A and alias preserved workspace/stats");

    // Full B must be validated even if an invalid coordinate lies
    // outside all sampled rows and columns.
    Values badb(odd.k*odd.n,I(1)<<20);
    for(std::size_t k=0;k<odd.k;++k)
        for(std::size_t j=0;j<odd.n;++j)
            badb[k*odd.n+j]=(I(1)<<20)-I(j*31+k*7);
    badb[7*odd.n+13]=INT64_MIN;
    try{PreparedRight bad(odd,badb);
        throw std::runtime_error("invalid unsampled B accepted");}
    catch(const std::range_error&){}
    try{PreparedRight bad(odd,{1});
        throw std::runtime_error("invalid B dimensions accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight bad({513,2,2},Values(4,0));
        throw std::runtime_error("invalid shape accepted");}
    catch(const std::invalid_argument&){}

    // Deliberate sample-equivalent-but-full-different B columns must not
    // be merged: the panel kernel keeps all original columns, exactly.
    Values collision(odd.k*odd.n);
    for(std::size_t k=0;k<odd.k;++k)
        for(std::size_t j=0;j<odd.n;++j)
            collision[k*odd.n+j]=(I(1)<<20)-I((j%8)*13+k*17);
    collision[3*odd.n+13]+=1;
    PreparedRight adversarial(odd,collision);
    Workspace aw;Stats ast;
    adversarial.multiply_into(a,aw,ast);
    require(adversarial.output(aw)==oracle(odd,a,collision),
            "sample-equivalent B columns never silently merged");

    // The fallback V202 branch performs its own complete alias rejection,
    // without V203 walking nested workspaces a second time.
    Shape fallback_shape{16,16,16};
    Values fallback_a(256,17),fallback_b(256,23);
    PreparedRight fallback_engine(fallback_shape,fallback_b);
    require(fallback_engine.route()==Route::previous202,
            "small dense fallback must remain V202");
    Workspace fallback_workspace;
    Stats fallback_stats;
    fallback_engine.multiply_into(
        fallback_a,fallback_workspace,fallback_stats);
    const auto saved=fallback_engine.output(fallback_workspace);
    const auto saved_products=fallback_stats.products;
    try{
        fallback_engine.multiply_into(
            fallback_workspace.legacy.legacy.legacy.output,
            fallback_workspace,fallback_stats);
        throw std::runtime_error("fallback nested output alias accepted");
    }catch(const std::invalid_argument&){}
    require(fallback_engine.output(fallback_workspace)==saved&&
            fallback_stats.products==saved_products,
            "V202 fallback alias transaction");

    Shape widebound{2,512,9};
    Values maxa(widebound.m*widebound.k,I(1)<<20),
           maxb(widebound.k*widebound.n,I(1)<<20);
    maxb[0]=-(I(1)<<20);
    PreparedRight bound(widebound,maxb);
    Workspace bw;Stats bs;
    bound.multiply_into(maxa,bw,bs);
    require(bound.output(bw)==oracle(widebound,maxa,maxb),
            "signed64 k512 bound 2^49 exact");

    // Direct and selected support-compaction proof, including arbitrary
    // noncontiguous rows, all original A validation, and exact counters.
    unsigned support_cases=0, selected_cases=0;
    for(const std::size_t active:{8u,16u,32u,56u,64u})
    for(const I mag:{I(63),I(32767),I(1)<<20}){
        Shape sh{65,64,64};
        Values aa(sh.m*sh.k),bb(sh.k*sh.n,0);
        for(I& x:aa)x=I(rng()%(2*mag+1))-mag;
        for(std::size_t q=0;q<active;++q){
            const std::size_t k=q*17%64;
            for(std::size_t j=0;j<sh.n;++j)
                bb[k*sh.n+j]=I(rng()%(2*mag+1))-mag;
            bb[k*sh.n]=mag;
        }
        const auto ref=oracle(sh,aa,bb);
        SupportFmaRight direct_support(sh,bb);
        Values compact,out;
        Stats ds;
        direct_support.multiply_into(aa,compact,out,ds,true);
        require(out==ref&&ds.active_b_rows==active&&
            ds.products==std::uint64_t(sh.m)*active*sh.n&&
            ds.original_a_reads==aa.size(),
            "support compact exact and arithmetic counts");
        direct_support.multiply_into(aa,compact,out,ds,false);
        require(out==ref,"support compact scalar");
        PreparedRight selected(sh,bb);
        Workspace sw; Stats ss;
        selected.multiply_into(aa,sw,ss);
        require(selected.output(sw)==ref,"support selected exact");
        if(selected.route()==Route::exact_fma_panel)++selected_cases;
        ++support_cases;
        if(active<64){
            const auto old_out=out,old_compact=compact;
            const auto old_products=ds.products;
            std::size_t hidden=0;
            for(;hidden<64;++hidden){
                bool nonzero=false;
                for(std::size_t j=0;j<64;++j)
                    nonzero|=bb[hidden*64+j]!=0;
                if(!nonzero)break;
            }
            auto bad=aa;bad[hidden]=INT64_MIN;
            try{direct_support.multiply_into(bad,compact,out,ds);
                throw std::runtime_error("discarded A unchecked");}
            catch(const std::range_error&){}
            require(out==old_out&&compact==old_compact&&
                    ds.products==old_products,"discarded A transaction");
        }
    }
    require(support_cases==15,"support coverage");
    if(fma512_available()||fma256_available())
        require(selected_cases>0,"selected compact route exercised");
    std::cout<<"SUPPORT_cases="<<support_cases
             <<" selected="<<selected_cases<<" discarded_A=PASS\n";

    // Exercise both SIMD kernels explicitly, even on an AVX512 host.
    // All intermediate integer sums must be exactly representable
    // regardless of the caller's rounding direction. Cover both signs
    // of the full 2^49 bound and cancellation at maximum k.
    Shape extreme{15,512,32};
    Values ea(extreme.m*extreme.k),eb(extreme.k*extreme.n);
    for(std::size_t i=0;i<extreme.m;++i)
        for(std::size_t k=0;k<extreme.k;++k)
            ea[i*extreme.k+k]=i%3==0?(I(1)<<20):
                i%3==1?-(I(1)<<20):(k%2?-(I(1)<<20):(I(1)<<20));
    for(std::size_t k=0;k<extreme.k;++k)
        for(std::size_t j=0;j<extreme.n;++j)
            eb[k*extreme.n+j]=j%4==0?(I(1)<<20):
                j%4==1?-(I(1)<<20):
                j%4==2?(I(1)<<20)-I(k):
                -(I(1)<<20)+I(k+j);
    const auto eo=oracle(extreme,ea,eb);
    require(eo[0]==(I(1)<<49)&&eo[1]==-(I(1)<<49)&&
            eo[2*extreme.n]==0,"signed49 endpoints and cancellation");
    FmaPanelRight direct(extreme,eb);
    Values actual; manti::matrix202::Stats direct_stats;
    direct.multiply_into(ea,actual,direct_stats,false);
    require(actual==eo,"explicit panel scalar bound");
    std::vector<double> packed(eb.size());
    for(std::size_t j=0;j<extreme.n;j+=16)
        for(std::size_t k=0;k<extreme.k;++k)
            for(std::size_t l=0;l<16;++l)
                packed[(j/16)*extreme.k*16+k*16+l]=
                    double(eb[k*extreme.n+j+l]);
    unsigned rounding_modes=0,simd512=0,simd256=0;
    const int original_round=std::fegetround();
    require(original_round!=-1,"read original rounding mode");
    for(const int rounding:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        require(std::fesetround(rounding)==0,"set rounding mode");
        ++rounding_modes;
        direct.multiply_into(ea,actual,direct_stats);
        require(actual==eo,"prepared FMA exact in caller rounding mode");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(fma512_available()){
            kernel512(extreme,ea,packed,actual);
            require(actual==eo,"AVX512 signed49 exact direct test");
            ++simd512;
        }
        if(fma256_available()){
            kernel256(extreme,ea,packed,actual);
            require(actual==eo,"AVX2 bias conversion signed49 exact test");
            ++simd256;
        }
#endif
    }
    require(std::fesetround(original_round)==0,"restore rounding mode");
    require(rounding_modes==4,"all rounding directions covered");
    std::cout<<"FMA512_modes="<<simd512<<" FMA256_modes="<<simd256
             <<" rounding_modes="<<rounding_modes
             <<" exact_signed49=PASS\n";

    std::cout<<"GMP_cases="<<cases<<" panel="<<panel
             <<" fallback="<<fallback<<" zero="<<zero
             <<" singleton="<<singleton
             <<" signed20_odd=PASS snapshot=PASS"
             <<" sample_collision=PASS alias=PASS"
             <<" invalid=PASS k512=PASS ALL_PARITY_PASS\n";
}
