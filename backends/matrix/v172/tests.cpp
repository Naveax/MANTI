#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <string>
using namespace manti::matrix172;
void check(bool b,int line){if(!b)throw std::runtime_error("V172 parity line "+std::to_string(line));}
#define ck(expr) check((expr),__LINE__)
Values oracle(Shape s,const Values& a,const Values& b){
    Values c;
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class sum=0;
        for(std::size_t k=0;k<s.k;++k)sum+=mpz_class(std::to_string(a[i*s.k+k]))*mpz_class(std::to_string(b[k*s.n+j]));
        c.push_back(std::stoll(sum.get_str()));
    }
    return c;
}
int main(){
    std::mt19937_64 rng(1610101);std::uint64_t checks=0,rejects=0,delta_cases=0,zero_cases=0;
    for(auto s:{Shape{1,1,1},Shape{3,7,5},Shape{17,9,13},Shape{32,31,16},Shape{1,512,2},Shape{2,512,1}}){
        Values a(s.m*s.k),b(s.k*s.n);
        Session rebuild,affected,delta,adaptive,structured,hybrid,screened;
        for(unsigned f=0;f<48;++f){
            if(!f||f%8==7){
                for(auto& x:a)x=(rng()&1)?limit:-limit;
                for(auto& x:b)x=(rng()&1)?limit:-limit;
            }else if(f%8==1)a[rng()%a.size()]=I(rng()%41)-20;
            else if(f%8==2)b[rng()%b.size()]=I(rng()%41)-20;
            else if(f%8==3){auto k=rng()%s.k;a[k]=-a[k];b[k*s.n]=-b[k*s.n];}
            else if(f%8==4){auto k=rng()%s.k;for(std::size_t i=0;i<s.m;++i)a[i*s.k+k]=0;}
            else if(f%8==5){auto j=rng()%s.n;for(std::size_t k=0;k<s.k;++k)b[k*s.n+j]=0;}
            const auto expected=oracle(s,a,b);
            ck(full(s,a,b)==expected&&transposed(s,a,b)==expected);
            ck(rebuild.update(s,a,b,Mode::rebuild).values==expected);
            auto af=affected.update(s,a,b,Mode::affected),de=delta.update(s,a,b,Mode::delta),ad=adaptive.update(s,a,b);
            ck(af.values==expected&&de.values==expected&&ad.values==expected);
            ck(structured.update(s,a,b,Mode::structured).values==expected&&blocked(s,a,b)==expected);
            ck(hybrid.update(s,a,b,Mode::hybrid).values==expected);
            ck(screened.update(s,a,b,Mode::screened).values==expected);
            if(f){ck(de.stats.products==de.stats.changes_a*s.n+de.stats.changes_b*s.m);++delta_cases;}
            if(f%8==6){ck(de.stats.products==0&&af.stats.products==0);++zero_cases;}
            checks+=10*expected.size();
            de.values[0]=123;
            ck(delta.update(s,a,b,Mode::delta).values==expected);
            if(f%8==3){
                auto bad=a;bad[0]=limit+1;
                try{delta.update(s,bad,b);throw std::logic_error("bad value");}catch(const std::range_error&){++rejects;}
                ck(delta.update(s,a,b,Mode::delta).values==expected);
                try{delta.update(s,{},b);throw std::logic_error("bad size");}catch(const std::invalid_argument&){++rejects;}
            }
        }
        auto other=Shape{2,3,4};Values x(6,limit),y(12,-limit);
        ck(delta.update(other,x,y).values==oracle(other,x,y));
    }
    // Exact rectangular shifts, simultaneous extreme changes, nonuniform
    // fallback and unchanged snapshots. Independent GMP reference each step.
    std::uint64_t structured_cases=0,fallback_cases=0;
    for(auto sh:{Shape{2,7,3},Shape{19,17,23},Shape{3,512,4},Shape{1,1,1}}){
        Session shift;Values a(sh.m*sh.k),b(sh.k*sh.n);
        for(std::size_t i=0;i<sh.m;++i)for(std::size_t k=0;k<sh.k;++k)a[i*sh.k+k]=i%2?limit:-limit;
        for(std::size_t k=0;k<sh.k;++k)for(std::size_t j=0;j<sh.n;++j)b[k*sh.n+j]=j%2?limit:-limit;
        ck(shift.update(sh,a,b,Mode::structured).values==oracle(sh,a,b));
        for(unsigned f=0;f<24;++f){
            if(f%4==0||f%4==2)for(auto& x:a)x=-x;
            if(f%4==1||f%4==2)for(auto& x:b)x=-x;
            if(f%4==3&&sh.k>1){a[0]=a[0]==0?1:0;}
            auto out=shift.update(sh,a,b,Mode::structured);
            ck(out.values==oracle(sh,a,b));checks+=out.values.size();
            if(f%4==3&&sh.k>1){ck(!out.stats.structured);++fallback_cases; a[0]=a[1];ck(shift.update(sh,a,b,Mode::structured).values==oracle(sh,a,b));}
            else{ck(out.stats.structured&&out.stats.products<=2*sh.m*sh.n);++structured_cases;}
            auto same=shift.update(sh,a,b,Mode::structured);ck(same.stats.structured&&same.stats.products==0&&same.stats.sum_terms==0&&same.values==oracle(sh,a,b));
            out.values[0]=99;ck(shift.update(sh,a,b,Mode::structured).values==same.values);
            auto bad=a;bad[0]=limit+1;
            try{shift.update(sh,bad,b,Mode::structured);throw std::logic_error("bad shift");}catch(const std::range_error&){++rejects;}
            ck(shift.update(sh,a,b,Mode::structured).values==same.values);
        }
    }
    ck(structured_cases>0&&fallback_cases>0);
    std::cout<<"structured_cases="<<structured_cases<<" fallback_cases="<<fallback_cases<<"\n";
    std::uint64_t hybrid_cases=0,hybrid_fallback=0;
    for(auto sh:{Shape{3,32,5},Shape{19,33,23},Shape{2,512,3}}){
        Values a(sh.m*sh.k),b(sh.k*sh.n);Session mix;
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%19)-9;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i%23)-11;
        ck(mix.update(sh,a,b,Mode::hybrid).values==oracle(sh,a,b));
        for(unsigned f=0;f<24;++f){
            for(std::size_t i=0;i<sh.m;++i)for(std::size_t k=0;k<sh.k;++k)a[i*sh.k+k]+=I(i%3)-1;
            for(std::size_t k=0;k<sh.k;++k)for(std::size_t j=0;j<sh.n;++j)b[k*sh.n+j]+=I(j%3)-1;
            // Hit each of the three candidate positions in turn; one
            // sample outlier cannot alter the correct majority baseline.
            std::size_t k=f%3==0?0:f%3==1?sh.k/2:sh.k-1;
            a[k]+=5;b[k*sh.n]+=7;
            auto q=mix.update(sh,a,b,Mode::hybrid);
            ck(q.values==oracle(sh,a,b)&&q.stats.hybrid&&q.stats.residual_a==1&&q.stats.residual_b==1);
            ck(q.stats.products<=2*sh.m*sh.n+sh.m+sh.n);
            ++hybrid_cases;checks+=q.values.size();
            q.values[0]=123;auto same=mix.update(sh,a,b,Mode::hybrid);
            ck(same.stats.hybrid&&same.stats.products==0&&same.values==oracle(sh,a,b));
            auto bad=b;bad[0]=limit+1;
            try{mix.update(sh,a,bad,Mode::hybrid);throw std::logic_error("bad hybrid");}catch(const std::range_error&){++rejects;}
            ck(mix.update(sh,a,b,Mode::hybrid).values==same.values);
        }
        // Arbitrary dense residuals force bounded fallback.
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%sh.k)*1000;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i/sh.n)*(-1000);
        auto dense=mix.update(sh,a,b,Mode::hybrid);
        ck(!dense.stats.hybrid&&dense.values==oracle(sh,a,b));++hybrid_fallback;
        // Extreme input magnitudes exercise the 4*limit residual bound.
        for(auto& x:a)x=-limit;for(auto& x:b)x=limit;
        ck(mix.update(sh,a,b,Mode::hybrid).values==oracle(sh,a,b));
        for(auto& x:a)x=limit;for(auto& x:b)x=-limit;
        a[0]=-limit;b[0]=limit;
        auto extreme=mix.update(sh,a,b,Mode::hybrid);
        ck(extreme.stats.hybrid&&extreme.stats.residual_a==1&&extreme.stats.residual_b==1&&extreme.values==oracle(sh,a,b));
        ck(mix.update(sh,a,b,Mode::structured).values==extreme.values);
    }
    std::cout<<"hybrid_cases="<<hybrid_cases<<" hybrid_fallback="<<hybrid_fallback<<"\n";
    std::uint64_t sparse_cases=0,screen_fallback=0;
    for(auto sh:{Shape{3,37,5},Shape{19,33,23},Shape{2,512,3}}){
        Values a(sh.m*sh.k),b(sh.k*sh.n);Session screen;
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%19)-9;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i%23)-11;
        ck(screen.update(sh,a,b,Mode::screened).values==oracle(sh,a,b));
        for(unsigned f=0;f<24;++f){
            const std::size_t count=f%4==0?0:f%4==1?1:f%4==2?16:32;
            for(std::size_t j=0;j<count;++j){
                if(j%2)a[j/2]+=1;else b[j/2]-=1;
            }
            auto z=screen.update(sh,a,b,Mode::screened);
            ck(z.stats.sparse_screen&&!z.stats.hybrid&&!z.stats.direct_rebuild);
            ck(z.stats.input_writes==count&&z.stats.changes_a+z.stats.changes_b==count);
            ck(z.stats.products==z.stats.changes_a*sh.n+z.stats.changes_b*sh.m&&z.values==oracle(sh,a,b));
            ++sparse_cases;checks+=z.values.size();
            z.values[0]=123;
            auto same=screen.update(sh,a,b,Mode::screened);
            ck(same.stats.sparse_screen&&same.stats.input_writes==0&&same.values==oracle(sh,a,b));
            auto bad=a;bad.back()=limit+1;
            try{screen.update(sh,bad,b,Mode::screened);throw std::logic_error("bad screen");}catch(const std::range_error&){++rejects;}
            ck(screen.update(sh,a,b,Mode::screened).values==same.values);
        }
        // Exactly 33 edits must never be accepted by the fixed-capacity
        // sparse screen. Subsequent hybrid/full result is still exact.
        for(std::size_t j=0;j<33;++j)a[j]+=2;
        auto cap=screen.update(sh,a,b,Mode::screened);
        ck(!cap.stats.sparse_screen&&cap.values==oracle(sh,a,b));
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%sh.k)*1000;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i/sh.n)*(-1000);
        auto dense=screen.update(sh,a,b,Mode::screened);
        ck(dense.stats.direct_rebuild&&!dense.stats.hybrid&&dense.stats.products==sh.m*sh.k*sh.n&&dense.values==oracle(sh,a,b));++screen_fallback;
        // Dense fallback must publish new snapshots for the next sparse update.
        a.back()+=1;b.back()-=1;
        auto next=screen.update(sh,a,b,Mode::screened);
        ck(next.stats.sparse_screen&&next.stats.input_writes==2&&next.values==oracle(sh,a,b));
        auto other=Shape{2,3,4};Values x(6,limit),y(12,-limit);
        ck(screen.update(other,x,y,Mode::screened).values==oracle(other,x,y));
        x[0]=-limit;y[0]=limit;
        ck(screen.update(other,x,y,Mode::screened).values==oracle(other,x,y));
    }
    std::cout<<"sparse_cases="<<sparse_cases<<" direct_rebuild_cases="<<screen_fallback<<"\n";
    std::uint64_t packed_cases=0,avx2_cases=0,packed_fallback=0;
    for(std::size_t k:{1u,7u,8u,9u,15u,16u,17u,31u,33u,511u,512u}){
        Shape sh{3,k,5};Values a(sh.m*sh.k),b(sh.k*sh.n);
        Session scalar,automatic;
        for(unsigned step=0;step<8;++step){
            for(auto& x:a)x=step%2?((rng()&1)?limit:-limit):I(rng()%(2*limit+1))-limit;
            for(auto& x:b)x=step%2?((rng()&1)?limit:-limit):I(rng()%(2*limit+1))-limit;
            const auto expected=oracle(sh,a,b);
            unsigned sa=0,aa=0;
            ck(packed(sh,a,b,false,sa)==expected&&sa==1);
            ck(packed(sh,a,b,true,aa)==expected&&aa==(avx2_available()&&k>=8?2u:1u));
            auto x=scalar.update(sh,a,b,Mode::packed_scalar_screened);
            auto y=automatic.update(sh,a,b,Mode::packed_auto_screened);
            ck(x.values==expected&&y.values==expected);
            if(x.stats.direct_rebuild||step==0)ck(x.stats.packed_isa==1);
            else ck(x.stats.packed_isa==0);
            if(y.stats.direct_rebuild||step==0)ck(y.stats.packed_isa==(avx2_available()&&k>=8?2u:1u));
            else ck(y.stats.packed_isa==0);
            ++packed_cases;avx2_cases+=aa==2;packed_fallback+=aa==1;
            checks+=4*expected.size();
            auto same=automatic.update(sh,a,b,Mode::packed_auto_screened);
            ck(same.stats.sparse_screen&&same.stats.packed_isa==0&&same.values==expected);
            auto bad=a;bad[0]=limit+1;
            try{automatic.update(sh,bad,b,Mode::packed_auto_screened);throw std::logic_error("bad packed");}catch(const std::range_error&){++rejects;}
            ck(automatic.update(sh,a,b,Mode::packed_scalar_screened).values==expected);
        }
    }
    ck(packed_cases==88&&packed_fallback>0);
    if(avx2_available())ck(avx2_cases==72);
    else ck(avx2_cases==0);
    std::cout<<"packed_cases="<<packed_cases<<" avx2_cases="<<avx2_cases<<" scalar_cases="<<packed_fallback<<" avx2_available="<<avx2_available()<<"\n";
    std::uint64_t narrow_cases=0,narrow_vector=0,narrow_scalar_cases=0,wide_cases=0;
    for(std::size_t k:{1u,7u,15u,16u,17u,31u,32u,33u,511u,512u}){
        Shape sh{3,k,5};Values a(sh.m*sh.k),b(sh.k*sh.n);
        Session scalar,automatic;
        for(unsigned step=0;step<8;++step){
            // Bound-safe, near signed32 overflow, wide16 rejection,
            // mixed signs and zero-matrix cases.
            const I av=step==0?63:step==1?1023:step==2?32767:step==3?32767:step==4?32768:step==5?limit:step==6?0:2047;
            const I bv=step==0?63:step==1?1023:step==2?1:step==3?32767:step==4?1:step==5?limit:step==6?32767:2047;
            for(auto& x:a)x=(rng()&1)?av:-av;
            for(auto& x:b)x=(rng()&1)?bv:-bv;
            a[0]=av;b[0]=bv;
            const bool eligible=av<=32767&&bv<=32767&&I(k)*av*bv<=INT32_MAX;
            ck(narrow_eligible(sh,a,b)==eligible);
            auto expected=oracle(sh,a,b);unsigned sa=0,aa=0;
            const unsigned auto_isa=eligible?(avx2_available()&&k>=16?5u:4u):(avx2_available()&&k>=8?2u:1u);
            ck(narrow(sh,a,b,false,sa)==expected&&sa==(eligible?4u:1u));
            ck(narrow(sh,a,b,true,aa)==expected&&aa==auto_isa);
            auto x=scalar.update(sh,a,b,Mode::narrow_scalar_screened);
            auto y=automatic.update(sh,a,b,Mode::narrow_auto_screened);
            ck(x.values==expected&&y.values==expected);
            ck(x.stats.packed_isa==((step==0||x.stats.direct_rebuild)?sa:0u));
            ck(y.stats.packed_isa==((step==0||y.stats.direct_rebuild)?aa:0u));
            ++narrow_cases;narrow_vector+=aa==5;narrow_scalar_cases+=aa==4;wide_cases+=!eligible;
            checks+=4*expected.size();
            auto same=automatic.update(sh,a,b,Mode::narrow_auto_screened);
            ck(same.stats.sparse_screen&&same.stats.packed_isa==0&&same.values==expected);
            auto bad=a;bad.back()=limit+1;
            try{automatic.update(sh,bad,b,Mode::narrow_auto_screened);throw std::logic_error("narrow range");}catch(const std::range_error&){++rejects;}
            ck(automatic.update(sh,a,b,Mode::narrow_scalar_screened).values==expected);
        }
    }
    // Exact all-positive worst case, not merely random cancellation.
    for(std::size_t k:{2u,3u,511u,512u}){
        Shape sh{1,k,1};Values a(k,k<=3?32767:2047),b=a;
        unsigned isa=0;auto expected=oracle(sh,a,b);
        ck(narrow(sh,a,b,true,isa)==expected);
        ck((isa>=4)==(I(k)*a[0]*b[0]<=INT32_MAX));
        checks+=expected.size();
    }
    ck(narrow_cases==80&&wide_cases>0&&narrow_scalar_cases>0);
    if(avx2_available())ck(narrow_vector>0);
    else ck(narrow_vector==0);
    std::cout<<"narrow_cases="<<narrow_cases<<" narrow_avx2="<<narrow_vector<<" narrow_scalar="<<narrow_scalar_cases<<" wide_fallback="<<wide_cases<<"\n";
    std::uint64_t tiled_cases=0,tiled_vector=0,tiled_wide=0;
    for(std::size_t m:{1u,2u,3u,5u})for(std::size_t n:{1u,2u,3u,9u})for(std::size_t k:{1u,15u,16u,17u,33u,512u}){
        Shape sh{m,k,n};Values a(m*k),b(k*n);Session dot,tile;
        for(unsigned f=0;f<4;++f){
            I bound=f==0?63:f==1?1023:f==2?32767:limit;
            for(auto& x:a)x=(rng()&1)?bound:-bound;
            for(auto& x:b)x=(rng()&1)?bound:-bound;
            const bool eligible=bound<=32767&&I(k)*bound*bound<=INT32_MAX;
            unsigned di=0,ti=0;
            const unsigned expected_isa=eligible?(avx2_available()&&k>=16?6u:4u):(avx2_available()&&n>=8?3u:1u);
            auto expected=oracle(sh,a,b);
            ck(unified(sh,a,b,true,ti)==expected&&ti==expected_isa);
            ck(unified(sh,a,b,false,di)==expected&&di==(ti==6?5u:ti));
            auto x=dot.update(sh,a,b,Mode::unified_dot_screened);
            auto y=tile.update(sh,a,b,Mode::unified_tile_screened);
            ck(x.values==expected&&y.values==expected);
            ck(x.stats.packed_isa==((f==0||x.stats.direct_rebuild)?di:0u));
            ck(y.stats.packed_isa==((f==0||y.stats.direct_rebuild)?ti:0u));
            ++tiled_cases;tiled_vector+=ti==6;tiled_wide+=!eligible;checks+=4*expected.size();
            auto same=tile.update(sh,a,b,Mode::unified_tile_screened);
            ck(same.values==expected&&same.stats.sparse_screen&&same.stats.packed_isa==0);
            auto bad=b;bad.back()=limit+1;
            try{tile.update(sh,a,bad,Mode::unified_tile_screened);throw std::logic_error("tile range");}catch(const std::range_error&){++rejects;}
            ck(tile.update(sh,a,b,Mode::unified_dot_screened).values==expected);
        }
    }
    ck(tiled_cases==384&&tiled_wide==176);
    ck(tiled_vector==(avx2_available()?128u:0u));
    std::cout<<"tiled_cases="<<tiled_cases<<" tiled_avx2="<<tiled_vector<<" tiled_wide="<<tiled_wide<<"\n";
    std::uint64_t lane_cases=0,expanded=0,large_results=0,wide_rejects=0;
    for(std::size_t k:{1u,15u,16u,17u,31u,32u,33u,63u,64u,65u,127u,128u,255u,256u,511u,512u}){
        Shape sh{3,k,9};Values a(sh.m*k),b(k*sh.n);
        for(I mag:{I(63),I(2047),I(4095),I(8191),I(16383),I(32767),I(32768)}){
            Session global,lane;
            for(unsigned step=0;step<2;++step){
                for(auto& x:a)x=step?((rng()&1)?mag:-mag):mag;
                for(auto& x:b)x=step?((rng()&1)?mag:-mag):mag;
                a[0]=-mag;b[0]=-mag;
                const bool g=mag<=32767&&I(k)*mag*mag<=INT32_MAX;
                const bool l=mag<=32767&&I(2*(k/16))*mag*mag<=INT32_MAX;
                ck(narrow_eligible(sh,a,b)==g&&narrow_eligible(sh,a,b,true)==l);
                const bool use_lane=avx2_available()&&k>=16;
                const unsigned gi=g?(use_lane?5u:4u):(avx2_available()?3u:1u);
                const unsigned li=use_lane?(l?7u:3u):gi;
                const auto expected=oracle(sh,a,b);unsigned x=0,y=0;
                ck(lane_dot(sh,a,b,false,x)==expected&&x==gi);
                ck(lane_dot(sh,a,b,true,y)==expected&&y==li);
                auto gx=global.update(sh,a,b,Mode::unified_dot_screened);
                auto ly=lane.update(sh,a,b,Mode::lane_dot_screened);
                ck(gx.values==expected&&ly.values==expected);
                ck(gx.stats.packed_isa==((step==0||gx.stats.direct_rebuild)?gi:0u));
                ck(ly.stats.packed_isa==((step==0||ly.stats.direct_rebuild)?li:0u));
                if(!g&&l&&use_lane){
                    ++expanded;
                    for(auto v:expected)if(v>INT32_MAX||v<INT32_MIN)++large_results;
                }
                if(!l)++wide_rejects;
                ++lane_cases;checks+=4*expected.size();
                auto bad=a;bad.back()=limit+1;
                try{lane.update(sh,bad,b,Mode::lane_dot_screened);throw std::logic_error("bad lane");}catch(const std::range_error&){++rejects;}
                auto same=lane.update(sh,a,b,Mode::lane_dot_screened);
                ck(same.values==expected&&same.stats.sparse_screen&&same.stats.packed_isa==0);
            }
        }
    }
    ck(lane_cases==224&&wide_rejects>0);
    if(avx2_available())ck(expanded>0&&large_results>0);
    else ck(expanded==0&&large_results==0);
    std::cout<<"lane_cases="<<lane_cases<<" expanded="<<expanded<<" large_results="<<large_results<<" wide_rejects="<<wide_rejects<<"\n";
    std::uint64_t chunk_cases=0,chunk_vector=0,chunk_large=0,chunk_wide=0;
    for(std::size_t k:{1u,15u,16u,17u,31u,32u,33u,63u,64u,65u,127u,128u,255u,256u,511u,512u}){
        Shape sh{3,k,9};Values a(sh.m*k),b(k*sh.n);
        for(I mag:{I(0),I(63),I(4095),I(8191),I(16383),I(32767),I(32768),limit}){
            Session sess;
            for(unsigned step=0;step<3;++step){
                for(auto& x:a)x=step==0?mag:step==1?-mag:((rng()&1)?mag:-mag);
                for(auto& x:b)x=step==2?((rng()&1)?mag:-mag):mag;
                a[0]=step==1?-mag:mag;b[0]=mag;
                const bool fit=mag<=32767,g=fit&&I(k)*mag*mag<=INT32_MAX;
                const bool l=fit&&I(2*(k/16))*mag*mag<=INT32_MAX;
                const bool active=avx2_available()&&k>=16;
                const unsigned want=active?(fit?(l?7u:8u):3u):(g?4u:avx2_available()?3u:1u);
                auto expected=oracle(sh,a,b);unsigned ai=0,si=0;
                ck(chunk(sh,a,b,true,ai)==expected&&ai==want);
                ck(chunk(sh,a,b,false,si)==expected&&si==(g?4u:1u));
                auto z=sess.update(sh,a,b,Mode::chunk_screened);
                ck(z.values==expected&&z.stats.packed_isa==((step==0||z.stats.direct_rebuild)?want:0u));
                ++chunk_cases;chunk_vector+=ai==8;chunk_wide+=!fit;
                if(ai==8)for(auto v:expected)chunk_large+=v>INT32_MAX||v<INT32_MIN;
                checks+=3*expected.size();
                auto bad=b;bad.back()=limit+1;
                try{sess.update(sh,a,bad,Mode::chunk_screened);throw std::logic_error("bad chunk");}catch(const std::range_error&){++rejects;}
                auto same=sess.update(sh,a,b,Mode::chunk_screened);
                ck(same.values==expected&&same.stats.sparse_screen&&same.stats.packed_isa==0);
            }
        }
    }
    ck(chunk_cases==384&&chunk_wide==96);
    if(avx2_available())ck(chunk_vector>0&&chunk_large>0);
    else ck(chunk_vector==0&&chunk_large==0);
    std::cout<<"chunk_cases="<<chunk_cases<<" chunk_avx2="<<chunk_vector<<" chunk_large="<<chunk_large<<" chunk_wide="<<chunk_wide<<"\n";
    std::uint64_t column_cases=0,column_vector=0,column_large=0;
    for(std::size_t m:{1u,3u})for(std::size_t n:{1u,7u,8u,9u,17u})for(std::size_t k:{1u,2u,3u,15u,16u,17u,33u,512u}){
        Shape sh{m,k,n};Values a(m*k),b(k*n);
        for(I mag:{I(0),I(63),I(8191),I(32767),I(32768),limit}){
            Session session;
            for(unsigned step=0;step<2;++step){
                for(auto& x:a)x=step?-mag:mag;
                for(auto& x:b)x=step?((rng()&1)?mag:-mag):mag;
                a[0]=step?-mag:mag;b[0]=mag;
                auto expected=oracle(sh,a,b);unsigned ci=0,si=0,old=0;
                ck(columns(sh,a,b,true,ci)==expected);
                ck(columns(sh,a,b,false,si)==expected);
                ck(chunk(sh,a,b,true,old)==expected);
                const bool active=avx2_available()&&k>=2&&n>=8;
                ck(ci==(active?(mag<=32767?9u:3u):old));
                const bool scalar_safe=mag<=32767&&I(k)*mag*mag<=INT32_MAX;
                ck(si==(scalar_safe?4u:1u));
                auto z=session.update(sh,a,b,Mode::columns_screened);
                ck(z.values==expected&&z.stats.packed_isa==((step==0||z.stats.direct_rebuild)?ci:0u));
                ++column_cases;column_vector+=ci==9;
                if(ci==9)for(auto v:expected)column_large+=v>INT32_MAX||v<INT32_MIN;
                checks+=4*expected.size();
                auto bad=a;bad.back()=limit+1;
                try{session.update(sh,bad,b,Mode::columns_screened);throw std::logic_error("bad columns");}catch(const std::range_error&){++rejects;}
                auto same=session.update(sh,a,b,Mode::columns_screened);
                ck(same.values==expected&&same.stats.sparse_screen&&same.stats.packed_isa==0);
            }
        }
    }
    ck(column_cases==960);
    if(avx2_available())ck(column_vector==336&&column_large>0);
    else ck(column_vector==0&&column_large==0);
    std::cout<<"column_cases="<<column_cases<<" column_avx2="<<column_vector<<" column_large="<<column_large<<"\n";
    std::uint64_t paired_cases=0,paired_vector=0,paired_large=0;
    for(std::size_t m:{1u,2u,3u,5u})for(std::size_t n:{7u,8u,9u,17u})for(std::size_t k:{1u,2u,3u,16u,17u,33u,512u}){
        Shape sh{m,k,n};Values a(m*k),b(k*n);
        for(I mag:{I(0),I(63),I(8191),I(32767),I(32768),limit}){
            Session one,two;
            for(unsigned step=0;step<2;++step){
                for(auto& x:a)x=step?((rng()&1)?mag:-mag):mag;
                for(auto& x:b)x=step?((rng()&1)?mag:-mag):-mag;
                a[0]=mag;b[0]=-mag;
                auto expected=oracle(sh,a,b);unsigned old=0,si=0,di=0,scalar=0;
                ck(columns(sh,a,b,true,old)==expected);
                ck(paired(sh,a,b,true,false,si)==expected);
                ck(paired(sh,a,b,true,true,di)==expected);
                ck(paired(sh,a,b,false,true,scalar)==expected);
                const bool active=avx2_available()&&k>=2&&n>=8&&mag<=32767;
                ck(si==(active?10u:old)&&di==(active?11u:old));
                ck(scalar==(mag<=32767&&I(k)*mag*mag<=INT32_MAX?4u:1u));
                auto x=one.update(sh,a,b,Mode::paired_single_screened),y=two.update(sh,a,b,Mode::paired_dual_screened);
                ck(x.values==expected&&y.values==expected);
                ck(x.stats.packed_isa==((step==0||x.stats.direct_rebuild)?si:0u));
                ck(y.stats.packed_isa==((step==0||y.stats.direct_rebuild)?di:0u));
                ++paired_cases;paired_vector+=di==11;
                if(di==11)for(auto v:expected)paired_large+=v>INT32_MAX||v<INT32_MIN;
                checks+=6*expected.size();
                auto bad=b;bad.back()=limit+1;
                try{two.update(sh,a,bad,Mode::paired_dual_screened);throw std::logic_error("bad paired");}catch(const std::range_error&){++rejects;}
                auto same=two.update(sh,a,b,Mode::paired_single_screened);
                ck(same.values==expected&&same.stats.sparse_screen&&same.stats.packed_isa==0);
            }
        }
    }
    ck(paired_cases==1344);
    if(avx2_available())ck(paired_vector==576&&paired_large>0);
    else ck(paired_vector==0&&paired_large==0);
    std::cout<<"paired_cases="<<paired_cases<<" paired_avx2="<<paired_vector<<" paired_large="<<paired_large<<"\n";
    Session s;
    try{s.update({0,1,1},{},{1});throw std::logic_error("zero dimension");}catch(const std::invalid_argument&){++rejects;}
    try{s.update({513,1,1},{},{1});throw std::logic_error("dimension");}catch(const std::invalid_argument&){++rejects;}
    try{s.update({1,1,1},{1},{1},static_cast<Mode>(99));throw std::logic_error("mode");}catch(const std::invalid_argument&){++rejects;}
    ck(s.update({1,1,1},{2},{3}).values==Values{6});
    std::cout<<"checks="<<checks<<" delta_cases="<<delta_cases<<" unchanged_cases="<<zero_cases<<" rejects="<<rejects<<"\n";
}
