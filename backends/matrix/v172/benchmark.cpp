#include "matrix.hpp"
#include "../v161/matrix.hpp"
#include "../v162/matrix.hpp"
#include "../v163/matrix.hpp"
#include "../v164/matrix.hpp"
#include "../v165/matrix.hpp"
#include "../v166/matrix.hpp"
#include "../v167/matrix.hpp"
#include "../v168/matrix.hpp"
#include "../v169/matrix.hpp"
#include "../v170/matrix.hpp"
#include "../v171/matrix.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <numeric>
#include <array>
using namespace manti::matrix161;
using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 input(1610201),order_rng(1610202),new_input(1620201),new_order(1620202),mixed_input(1630201),mixed_order(1630202),screen_input(1640201),screen_order(1640202),packed_input(1650201),packed_order(1650202),narrow_input(1670201),narrow_order(1670202),lane_input(1690201),lane_order(1690202);
    std::cout<<"n,profile,route,rep,ns,products,structured,sum_terms,residual_a,residual_b,hybrid,sparse_screen,direct_rebuild,input_writes,packed_isa,eligible,lane_eligible,fit16\n";
    std::cout<<"ISA,"<<manti::matrix165::avx2_available()<<'\n';
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<28;++p){
        Shape s{n,n,n};Values a(n*n),b(n*n);auto& rng=p<7?input:p<12?new_input:p<15?mixed_input:p<18?screen_input:p<21?packed_input:p<24?narrow_input:lane_input;
        for(auto& x:a)x=I(rng()%127)-63;for(auto& x:b)x=I(rng()%127)-63;
        Session full_state,affected,delta,adaptive;manti::matrix162::Session matched,shift;manti::matrix163::Session prior,hybrid;manti::matrix164::Session matched4,screen;manti::matrix165::Session packed_scalar,packed_auto;manti::matrix167::Session narrow_scalar,narrow_auto;manti::matrix166::Session outer_scalar,outer_auto;manti::matrix168::Session unified_dot,unified_tile;manti::matrix169::Session global_dot,lane_dot;manti::matrix170::Session matched_lane,chunk_session;manti::matrix171::Session matched_chunk,column_session;manti::matrix172::Session one_row,two_rows;
        auto expected=full(s,a,b);
        for(auto* q:{&full_state,&affected,&delta,&adaptive})if(q->update(s,a,b).values!=expected)throw std::runtime_error("init");
        const manti::matrix162::Shape sh{n,n,n};
        if(matched.update(sh,a,b).values!=expected||shift.update(sh,a,b,manti::matrix162::Mode::structured).values!=expected)throw std::runtime_error("init162");
        const manti::matrix163::Shape sh3{n,n,n};
        if(prior.update(sh3,a,b,manti::matrix163::Mode::structured).values!=expected||hybrid.update(sh3,a,b,manti::matrix163::Mode::hybrid).values!=expected)throw std::runtime_error("init163");
        const manti::matrix164::Shape sh4{n,n,n};
        if(matched4.update(sh4,a,b,manti::matrix164::Mode::hybrid).values!=expected||screen.update(sh4,a,b,manti::matrix164::Mode::screened).values!=expected)throw std::runtime_error("init164");
        const manti::matrix165::Shape sh5{n,n,n};
        if(packed_scalar.update(sh5,a,b,manti::matrix165::Mode::packed_scalar_screened).values!=expected||packed_auto.update(sh5,a,b,manti::matrix165::Mode::packed_auto_screened).values!=expected)throw std::runtime_error("init165");
        const manti::matrix167::Shape sh7{n,n,n};
        if(narrow_scalar.update(sh7,a,b,manti::matrix167::Mode::narrow_scalar_screened).values!=expected||narrow_auto.update(sh7,a,b,manti::matrix167::Mode::narrow_auto_screened).values!=expected)throw std::runtime_error("init167");
        const manti::matrix166::Shape sh6{n,n,n};
        const manti::matrix168::Shape sh8{n,n,n};
        if(outer_scalar.update(sh6,a,b,manti::matrix166::Mode::outer_scalar_screened).values!=expected||outer_auto.update(sh6,a,b,manti::matrix166::Mode::outer_auto_screened).values!=expected)throw std::runtime_error("init166");
        if(unified_dot.update(sh8,a,b,manti::matrix168::Mode::unified_dot_screened).values!=expected||unified_tile.update(sh8,a,b,manti::matrix168::Mode::unified_tile_screened).values!=expected)throw std::runtime_error("init168");
        const manti::matrix169::Shape sh9{n,n,n};
        if(global_dot.update(sh9,a,b,manti::matrix169::Mode::unified_dot_screened).values!=expected||lane_dot.update(sh9,a,b,manti::matrix169::Mode::lane_dot_screened).values!=expected)throw std::runtime_error("init169");
        const manti::matrix170::Shape sh10{n,n,n};
        if(matched_lane.update(sh10,a,b,manti::matrix170::Mode::lane_dot_screened).values!=expected||chunk_session.update(sh10,a,b,manti::matrix170::Mode::chunk_screened).values!=expected)throw std::runtime_error("init170");
        const manti::matrix171::Shape sh11{n,n,n};
        if(matched_chunk.update(sh11,a,b,manti::matrix171::Mode::chunk_screened).values!=expected||column_session.update(sh11,a,b,manti::matrix171::Mode::columns_screened).values!=expected)throw std::runtime_error("init171");
        const manti::matrix172::Shape sh12{n,n,n};
        if(one_row.update(sh12,a,b,manti::matrix172::Mode::paired_single_screened).values!=expected||two_rows.update(sh12,a,b,manti::matrix172::Mode::paired_dual_screened).values!=expected)throw std::runtime_error("init172");
        std::cout<<"PROFILE,"<<n<<','<<p<<"\n";
        for(unsigned rep=0;rep<10;++rep){
            auto i=rng()%n,k=rng()%n,j=rng()%n;
            if(p==1||p==3)a[i*n+k]+=1;
            if(p==2||p==3)b[k*n+j]-=1;
            if(p==4){for(std::size_t x=0;x<n;++x){a[i*n+x]+=1;b[x*n+j]-=1;}}
            if(p==5){for(auto& x:a)x+=1;for(auto& x:b)x-=1;}
            if(p==6){for(unsigned x=0;x<16;++x){a[rng()%a.size()]+=1;b[rng()%b.size()]-=1;}}
            if(p==7||p==9||p==11)for(std::size_t i0=0;i0<n;++i0){
                const I d=I(i0%5)-2;
                for(std::size_t k0=0;k0<n;++k0)a[i0*n+k0]+=d;
            }
            if(p==8||p==9||p==11)for(std::size_t j0=0;j0<n;++j0){
                const I d=I(j0%7)-3;
                for(std::size_t k0=0;k0<n;++k0)b[k0*n+j0]+=d;
            }
            if(p==10){for(auto& x:a)x=I(rng()%127)-63;for(auto& x:b)x=I(rng()%127)-63;}
            if(p==11)a[i*n+k]+=1;
            if(p>=12&&p<=14){
                for(std::size_t i0=0;i0<n;++i0)for(std::size_t k0=0;k0<n;++k0)a[i0*n+k0]+=I(i0%5)-2;
                for(std::size_t j0=0;j0<n;++j0)for(std::size_t k0=0;k0<n;++k0)b[k0*n+j0]+=I(j0%7)-3;
                if(p==12){a[i*n]+=3;b[(n/2)*n+j]+=5;}
                if(p==13)for(unsigned z=0;z<16;++z){a[rng()%a.size()]+=1;b[rng()%b.size()]-=1;}
                if(p==14)for(auto& x:b)x=I(rng()%127)-63;
            }
            if(p==15){
                if(rep%4==1){a[i*n+k]+=1;b[k*n+j]-=1;}
                if(rep%4==2)for(auto& x:a)x+=1;
                if(rep%4==3){for(auto& x:a)x=I(rng()%127)-63;for(auto& x:b)x=I(rng()%127)-63;}
            }
            if(p==16)for(unsigned z=0;z<33;++z)a[z]+=1;
            if(p==17)for(std::size_t x=0;x<n;++x)b[x*n+j]+=I(x%5)-2;
            if(p==18){
                for(auto& x:a)x=I(rng()%(2*manti::matrix165::limit+1))-manti::matrix165::limit;
                for(auto& x:b)x=I(rng()%(2*manti::matrix165::limit+1))-manti::matrix165::limit;
            }
            if(p==19)for(auto& x:b)x=I(rng()%127)-63;
            if(p==20){
                for(auto& x:a)x=(rng()&1)?manti::matrix165::limit:-manti::matrix165::limit;
                for(auto& x:b)x=(rng()&1)?manti::matrix165::limit:-manti::matrix165::limit;
            }
            if(p>=21&&p<24){
                const I ma=p==21?32767:p==22?1023:32767;
                const I mb=p==21?32767:p==22?1023:1;
                for(auto& x:a)x=I(rng()%(2*ma+1))-ma;
                for(auto& x:b)x=I(rng()%(2*mb+1))-mb;
                a[0]=ma;b[0]=mb;
            }
            if(p>=24){
                const I mag=p==24?4095:p==25?8191:p==26?16383:32767;
                for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
                for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
                a[0]=mag;b[0]=mag;
            }
            expected=full(s,a,b);
            I ma=0,mb=0;
            for(auto x:a)ma=std::max(ma,x<0?-x:x);
            for(auto x:b)mb=std::max(mb,x<0?-x:x);
            const bool eligible=ma<=32767&&mb<=32767&&I(n)*ma*mb<=INT32_MAX;
            const bool lane_ok=ma<=32767&&mb<=32767&&I(2*(n/16))*ma*mb<=INT32_MAX;
            std::array<unsigned,45> order{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44};std::shuffle(order.begin(),order.end(),p<7?order_rng:p<12?new_order:p<15?mixed_order:p<18?screen_order:p<21?packed_order:p<24?narrow_order:lane_order);
            for(auto route:order){
                auto begin=Clock::now();Result out;bool selected=false,hybrid_selected=false,sparse_selected=false,direct=false;std::uint64_t sums=0,ra=0,rb=0,writes=0;unsigned isa=0;
                if(route==0){out.values=full(s,a,b);out.stats.products=n*n*n;}
                else if(route==1){out.values=transposed(s,a,b);out.stats.products=n*n*n;}
                else if(route==2)out=full_state.update(s,a,b,Mode::rebuild);
                else if(route==3)out=affected.update(s,a,b,Mode::affected);
                else if(route==4)out=delta.update(s,a,b,Mode::delta);
                else if(route==5)out=adaptive.update(s,a,b,Mode::adaptive);
                else if(route==6){out.values=manti::matrix162::blocked(sh,a,b);out.stats.products=n*n*n;}
                else if(route<9){
                    auto z=route==7?matched.update(sh,a,b,manti::matrix162::Mode::adaptive):shift.update(sh,a,b,manti::matrix162::Mode::structured);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                }else if(route<11){
                    auto z=route==9?prior.update(sh3,a,b,manti::matrix163::Mode::structured):hybrid.update(sh3,a,b,manti::matrix163::Mode::hybrid);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                }else if(route<13){
                    auto z=route==11?matched4.update(sh4,a,b,manti::matrix164::Mode::hybrid):screen.update(sh4,a,b,manti::matrix164::Mode::screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;
                }else if(route<15){
                    out.values=manti::matrix165::packed(sh5,a,b,route==14,isa);out.stats.products=n*n*n;
                }else if(route<17){
                    auto z=route==15?packed_scalar.update(sh5,a,b,manti::matrix165::Mode::packed_scalar_screened):packed_auto.update(sh5,a,b,manti::matrix165::Mode::packed_auto_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<19){
                    out.values=manti::matrix167::narrow(sh7,a,b,route==18,isa);out.stats.products=n*n*n;
                }else if(route<21){
                    auto z=route==19?narrow_scalar.update(sh7,a,b,manti::matrix167::Mode::narrow_scalar_screened):narrow_auto.update(sh7,a,b,manti::matrix167::Mode::narrow_auto_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<23){
                    out.values=manti::matrix166::outer(sh6,a,b,route==22,isa);out.stats.products=n*n*n;
                }else if(route<25){
                    auto z=route==23?outer_scalar.update(sh6,a,b,manti::matrix166::Mode::outer_scalar_screened):outer_auto.update(sh6,a,b,manti::matrix166::Mode::outer_auto_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<27){
                    out.values=manti::matrix168::unified(sh8,a,b,route==26,isa);out.stats.products=n*n*n;
                }else if(route<29){
                    auto z=route==27?unified_dot.update(sh8,a,b,manti::matrix168::Mode::unified_dot_screened):unified_tile.update(sh8,a,b,manti::matrix168::Mode::unified_tile_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<31){
                    out.values=manti::matrix169::lane_dot(sh9,a,b,route==30,isa);out.stats.products=n*n*n;
                }else if(route<33){
                    auto z=route==31?global_dot.update(sh9,a,b,manti::matrix169::Mode::unified_dot_screened):lane_dot.update(sh9,a,b,manti::matrix169::Mode::lane_dot_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<35){
                    out.values=route==33?manti::matrix170::lane_dot(sh10,a,b,true,isa):manti::matrix170::chunk(sh10,a,b,true,isa);out.stats.products=n*n*n;
                }else if(route<37){
                    auto z=route==35?matched_lane.update(sh10,a,b,manti::matrix170::Mode::lane_dot_screened):chunk_session.update(sh10,a,b,manti::matrix170::Mode::chunk_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<39){
                    out.values=route==37?manti::matrix171::chunk(sh11,a,b,true,isa):manti::matrix171::columns(sh11,a,b,true,isa);out.stats.products=n*n*n;
                }else if(route<41){
                    auto z=route==39?matched_chunk.update(sh11,a,b,manti::matrix171::Mode::chunk_screened):column_session.update(sh11,a,b,manti::matrix171::Mode::columns_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }else if(route<43){
                    out.values=manti::matrix172::paired(sh12,a,b,true,route==42,isa);out.stats.products=n*n*n;
                }else{
                    auto z=route==43?one_row.update(sh12,a,b,manti::matrix172::Mode::paired_single_screened):two_rows.update(sh12,a,b,manti::matrix172::Mode::paired_dual_screened);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                    sparse_selected=z.stats.sparse_screen;direct=z.stats.direct_rebuild;writes=z.stats.input_writes;isa=z.stats.packed_isa;
                }
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-begin).count();
                if(out.values!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<p<<','<<route<<','<<rep-1<<','<<ns<<','<<out.stats.products<<','<<selected<<','<<sums<<','<<ra<<','<<rb<<','<<hybrid_selected<<','<<sparse_selected<<','<<direct<<','<<writes<<','<<isa<<','<<eligible<<','<<lane_ok<<','<<(ma<=32767&&mb<=32767)<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
