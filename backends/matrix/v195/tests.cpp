#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix195;

static void require(bool ok,const char* what){
    if(!ok)throw std::runtime_error(what);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class total=0;
            for(std::size_t k=0;k<s.k;++k)
                total+=mpz_class(long(a[i*s.k+k]))*
                       mpz_class(long(b[k*s.n+j]));
            out[i*s.n+j]=std::stoll(total.get_str());
        }
    return out;
}
int main(){
    std::mt19937_64 rng(195101);
    std::size_t cases=0,compact=0,legacy=0,wide=0;
    std::size_t zero=0,singleton=0,exact_b_unique=0,wide_avx=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const auto active=std::min(k,std::max(std::size_t(2),k/4));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4||profile==5||profile==7){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        if(profile==5){
            for(std::size_t t=k/2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==6){
            for(std::size_t t=7;t<k;t+=8)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==7&&k>8){
            // Hidden unique column at an unsampled inner row: sampling
            // cannot prove equality. V178 must keep it distinct.
            b[1*n+(n-1)]=mag;
        }
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);
        Stats st,own,forced;
        Workspace w;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,
                "V195 exact selected workspace GMP parity");
        const auto owned=p.multiply(a,own);
        const auto noavx=p.multiply(a,forced,false);
        require(owned==expected&&noavx==expected,
                "V195 GMP own + explicit no AVX2");
        require(st.original_a_reads==a.size()&&
                st.retained_right_bytes==p.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                   PreparedRight::workspace_capacity_bytes(w)&&
                st.products<=std::uint64_t(m)*k*n&&
                st.route==p.route()&&
                st.compact_optimized==
                   (p.route()==Route::exact_compact_columns),
                "V195 stats/retained bytes");
        if(p.route()==Route::exact_compact_columns){
            ++compact;
            if(st.exact_unique_columns<n)++exact_b_unique;
            require(st.exact_unique_columns>=1 &&
                    st.active_b_rows<=k,
                    "exact compact axis bounds");
        }else ++legacy;
        if(st.wide_avx2)++wide_avx;
        if(profile==1)++zero;
        if(profile==2)++singleton;
        // Repeated calls must validate every new A, not reuse assumptions.
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto refreshed=oracle(s,a,b);
        p.multiply_into(a,w,st);
        require(p.output(w)==refreshed,
                "V195 fresh-A exact reuse");
        ++cases;
    }
    require(cases==1536&&compact&&legacy&&
            exact_b_unique&&zero==192&&singleton==192,
            "coverage counts");

    Shape s{4,17,33};
    Values a(s.m*s.k,3),b(s.k*s.n,7);
    for(std::size_t t=4;t<s.k;++t)
        std::fill_n(b.begin()+t*s.n,s.n,0);
    // Four genuinely distinct exact B columns, each repeated across n.
    for(std::size_t t=0;t<4;++t)
        for(std::size_t j=0;j<4;++j)
            b[t*s.n+j]=I(7+t*5+j*11);
    for(std::size_t j=4;j<s.n;++j)
        for(std::size_t t=0;t<s.k;++t)
            b[t*s.n+j]=b[t*s.n+(j%4)];
    PreparedRight snap(s,b);
    require(snap.route()==Route::exact_compact_columns,
            "single exact compact chosen");
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-7);
    Workspace work;Stats stats;
    snap.multiply_into(a,work,stats);
    require(snap.output(work)==expected&&
            stats.exact_unique_columns==4&&
            stats.active_b_rows==4,
            "immutable B; proven exact row/column reduction");

    auto beforeOutput=work.output;
    auto beforeCompact=work.compact;
    auto beforeLegacy=work.legacy.reduced.output;
    Stats sentinel;sentinel.products=771;sentinel.original_a_reads=339;
    try{snap.multiply_into({1},work,sentinel);
        throw std::runtime_error("bad A shape accepted");}
    catch(const std::invalid_argument&){}
    Values wrong=a;wrong[s.k-1]=INT64_MIN;
    try{snap.multiply_into(wrong,work,sentinel);
        throw std::runtime_error("eliminated A invalid not rejected");}
    catch(const std::range_error&){}
    try{snap.multiply_into(work.output,work,sentinel);
        throw std::runtime_error("A aliased output");}
    catch(const std::invalid_argument&){}
    try{snap.multiply_into(work.compact,work,sentinel);
        throw std::runtime_error("A aliased compact");}
    catch(const std::invalid_argument&){}
    require(work.output==beforeOutput&&
            work.compact==beforeCompact&&
            work.legacy.reduced.output==beforeLegacy&&
            sentinel.products==771&&
            sentinel.original_a_reads==339,
            "invalid A and alias workspace/stats transaction");

    try{PreparedRight bad(s,{1});
        throw std::runtime_error("B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight bad(s,Values(s.k*s.n,INT64_MIN));
        throw std::runtime_error("invalid unsampled B magnitude accepted");}
    catch(const std::range_error&){}
    try{PreparedRight bad({513,2,2},Values(4,0));
        throw std::runtime_error("invalid large dimension accepted");}
    catch(const std::invalid_argument&){}

    // All sampled B rows match across columns. The unsampled row below
    // is different. Hash signatures may collide; full equality does not.
    Shape coll{4,17,33};
    Values hidden(coll.k*coll.n);
    for(std::size_t k=0;k<coll.k;++k)
        for(std::size_t j=0;j<coll.n;++j)
            hidden[k*coll.n+j]=I(k+1);
    for(std::size_t j=0;j<coll.n;++j)
        hidden[3*coll.n+j]=I(100+j);
    PreparedRight misleading(coll,hidden);
    require(misleading.route()==Route::exact_compact_columns,
            "adversarial signature routes to exact verifier");
    Workspace hw;Stats hs;
    misleading.multiply_into(a,hw,hs);
    require(hs.exact_unique_columns==coll.n&&
            misleading.output(hw)==oracle(coll,a,hidden),
            "sampled signature collision preserves all distinct columns");
    hidden[4*coll.n+5]=INT64_MIN; // outside four sampled rows
    try{PreparedRight invalid_hidden(coll,hidden);
        throw std::runtime_error("invalid unsampled B accepted");}
    catch(const std::range_error&){}

    // The 16x16 repeated-column case formerly paid scalar packing cost.
    // Verify its compact AVX2 threshold and exactness independently.
    Shape small_s{16,16,16};
    Values small_a(small_s.m*small_s.k,32767);
    Values small_b(small_s.k*small_s.n);
    for(std::size_t k=0;k<small_s.k;++k)
        for(std::size_t j=0;j<small_s.n;++j)
            small_b[k*small_s.n+j]=I(k*5+j%4)-100;
    PreparedRight small_compact(small_s,small_b);
    require(small_compact.route()==Route::exact_compact_columns,
            "tiny four-column exact admission");
    Workspace small_ws;Stats small_st;
    small_compact.multiply_into(small_a,small_ws,small_st);
    require(small_compact.output(small_ws)==
                oracle(small_s,small_a,small_b),
            "tiny four-column exact GMP");
    if(manti::matrix172::avx2_available())
        require(small_st.compact_simd,
                "tiny four-column AVX2 threshold");
    small_compact.multiply_into(small_a,small_ws,small_st,false);
    require(!small_st.compact_simd&&
            small_compact.output(small_ws)==
                oracle(small_s,small_a,small_b),
            "tiny four-column scalar exact");

    // Four exact columns must support odd k and 4/2/1 A row tiles,
    // including full signed20 products and no-AVX2 exact fallback.
    Shape four_s{65,33,64};
    Values four_a(four_s.m*four_s.k);
    Values four_b(four_s.k*four_s.n);
    for(std::size_t i=0;i<four_a.size();++i)
        four_a[i]=i%3==0?-(I(1)<<20):I(1)<<20;
    for(std::size_t k=0;k<four_s.k;++k)
        for(std::size_t j=0;j<four_s.n;++j)
            four_b[k*four_s.n+j]=(k+j%4)%3==0?
                -(I(1)<<20)+I(j%4):
                (I(1)<<20)-I((k*11+j%4)%1021);
    PreparedRight four_engine(four_s,four_b);
    require(four_engine.route()==Route::exact_compact_columns,
            "four-column exact compressed admission");
    Workspace fw;Stats fs;
    four_engine.multiply_into(four_a,fw,fs,true);
    require(four_engine.output(fw)==oracle(four_s,four_a,four_b)&&
            fs.exact_unique_columns==4,
            "four-column AVX2 signed64 exact parity");
    if(manti::matrix172::avx2_available())
        require(fs.compact_simd&&fs.isa==32,
                "four-column AVX2 actually selected");
    four_engine.multiply_into(four_a,fw,fs,false);
    require(!fs.compact_simd&&
            four_engine.output(fw)==oracle(four_s,four_a,four_b),
            "four-column forced scalar exact parity");

    // Eight independently verified unique columns must exercise the
    // already-proven V194 tiled signed32 AVX2 kernel on compact B.
    Shape simd_s{64,64,64};
    Values simd_a(simd_s.m*simd_s.k);
    Values simd_b(simd_s.k*simd_s.n);
    for(std::size_t i=0;i<simd_a.size();++i)
        simd_a[i]=(i%3==0)?-(I(1)<<20):I(1)<<20;
    for(std::size_t k=0;k<simd_s.k;++k)
        for(std::size_t j=0;j<simd_s.n;++j)
            simd_b[k*simd_s.n+j]=(k+(j%8))%3==0?
                -(I(1)<<20)+I(j%8):
                (I(1)<<20)-I((k*11+j%8)%1021);
    PreparedRight simd_engine(simd_s,simd_b);
    require(simd_engine.route()==Route::exact_compact_columns,
            "eight unique B columns must select compact path");
    Workspace simd_ws;Stats simd_stats;
    simd_engine.multiply_into(simd_a,simd_ws,simd_stats,true);
    require(simd_engine.output(simd_ws)==
                oracle(simd_s,simd_a,simd_b)&&
            simd_stats.exact_unique_columns==8,
            "compact SIMD exact signed20 GMP");
    if(manti::matrix172::avx2_available())
        require(simd_stats.compact_simd&&simd_stats.isa==32,
                "actual compact signed64 AVX2 execution");
    simd_engine.multiply_into(simd_a,simd_ws,simd_stats,false);
    require(!simd_stats.compact_simd&&
            simd_engine.output(simd_ws)==
                oracle(simd_s,simd_a,simd_b),
            "forced no-AVX2 compact parity");

    // Full signed20 matrix at k=512 is within signed64 bound 2^49.
    Shape wide_s{2,512,9};
    Values wa(wide_s.m*wide_s.k,I(1)<<20);
    Values wb(wide_s.k*wide_s.n,I(1)<<20);
    wb[0]=-(I(1)<<20);
    PreparedRight exactwide(wide_s,wb);
    Workspace ww;Stats ws;
    exactwide.multiply_into(wa,ww,ws,true);
    require(exactwide.output(ww)==oracle(wide_s,wa,wb),
            "signed64 512-summand bound");
    std::cout<<"GMP_cases="<<cases<<" compact="<<compact
             <<" legacy="<<legacy<<" exact_compact_unique="<<exact_b_unique
             <<" zero="<<zero<<" singleton="<<singleton
             <<" wide_avx="<<wide_avx
             <<" snapshot=PASS invalid=PASS collision=PASS 512boundary=PASS ALL_PARITY_PASS\n";
}
