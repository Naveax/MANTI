#include "reuse.hpp"
#include "../v141/coverage.hpp"
#include "../v136/tile.hpp"
#include "../v137/tile.hpp"
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
using namespace manti::geometry144;using manti::geometry143::IndexMode;using Clock=std::chrono::steady_clock;
using manti::geometry140::summarize_bytes;
int main(){
    std::mt19937_64 rng(1440102),order_rng(1440103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{128u,4096u,16384u})for(unsigned profile:{0u,1u,2u,3u,4u,5u,6u,7u})for(unsigned count:{1u,8u,32u,128u}){
        I origin=profile==2?INT64_MAX-16384:0;
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;q.reserve(n);
        for(unsigned j=0;j<n;++j){
            if(profile==5)q.push_back({origin+4096,origin+4096});
            else if(j%11==0)q.push_back({INT64_MIN,INT64_MAX});
            else q.push_back({origin+I(rng()%16385),origin+I(rng()%16385)});
        }
        std::vector<Triangle> ts;ts.reserve(count);
        for(unsigned k=0;k<count;++k){
            unsigned slot=profile==6?(k==count-1?0:k):profile==7?(k==1?0:k):profile==0?k:profile==3?k%4:profile==4?k%3:0;
            I a=I(slot*31+17);
            Triangle t{{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}};
            if(profile==4&&slot==0)t[2]=t[1];
            if(profile==2||profile==3||profile==4||profile==5){
                std::rotate(t.begin(),t.begin()+k%3,t.end());
                if(k%2)std::swap(t[0],t[1]);
            }
            ts.push_back(t);
        }
        Summary expected;expected.rows.resize(count);
        std::vector<bool> covered(n,false);
        for(unsigned k=0;k<count;++k)for(unsigned j=0;j<n;++j){
            auto& t=ts[k];auto p=q[j];
            unsigned code=static_cast<unsigned>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
            ++expected.rows[k][code];covered[j]=covered[j]||code==1||code==2;
        }
        for(bool v:covered)expected.covered+=v;
        manti::geometry142::Batch plain(lo,hi,ts),repeat(lo,hi,ts,RepeatPolicy::adaptive);
        manti::geometry143::Batch sorted(lo,hi,ts),tree(lo,hi,ts,IndexMode::tree),both(lo,hi,ts,IndexMode::sorted,RepeatPolicy::adaptive);
        Batch adaptive(lo,hi,ts,ReusePolicy::adaptive),always(lo,hi,ts,ReusePolicy::always),off(lo,hi,ts,ReusePolicy::off);
        const std::size_t unique=(profile==6||profile==7)?(count>1?count-1:1):profile==0?count:profile==3?std::min(count,4u):profile==4?std::min(count,3u):1u;
        if(sorted.unique_size()!=unique||tree.unique_size()!=unique||both.unique_size()!=unique)throw std::runtime_error("unique count");
        using F=std::function<Summary()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v136_byte_full",[&]{return summarize_bytes(manti::geometry136::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v137_byte_full",[&]{return summarize_bytes(manti::geometry137::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v141_full",[&]{return manti::geometry141::Batch(lo,hi,ts).summarize(q);}},
            {"v142_plain_full",[&]{return manti::geometry142::Batch(lo,hi,ts).summarize(q);}},
            {"v142_repeat_full",[&]{return manti::geometry142::Batch(lo,hi,ts,RepeatPolicy::adaptive).summarize(q);}},
            {"v142_plain_prepared",[&]{return plain.summarize(q);}},
            {"v142_repeat_prepared",[&]{return repeat.summarize(q);}},
            {"v143_tree_full",[&]{return manti::geometry143::Batch(lo,hi,ts,IndexMode::tree).summarize(q);}},
            {"v143_tree_prepared",[&]{return tree.summarize(q);}},
            {"v143_sorted_full",[&]{return manti::geometry143::Batch(lo,hi,ts).summarize(q);}},
            {"v143_sorted_prepared",[&]{return sorted.summarize(q);}},
            {"v143_both_full",[&]{return manti::geometry143::Batch(lo,hi,ts,IndexMode::sorted,RepeatPolicy::adaptive).summarize(q);}},
            {"v143_both_prepared",[&]{return both.summarize(q);}},
            {"v144_adaptive_full",[&]{return Batch(lo,hi,ts,ReusePolicy::adaptive).summarize(q);}},
            {"v144_always_full",[&]{return Batch(lo,hi,ts,ReusePolicy::always).summarize(q);}},
            {"v144_off_full",[&]{return Batch(lo,hi,ts,ReusePolicy::off).summarize(q);}},
            {"v144_adaptive_prepared",[&]{return adaptive.summarize(q);}},
            {"v144_always_prepared",[&]{return always.summarize(q);}},
            {"v144_off_prepared",[&]{return off.summarize(q);}}};
        std::cout<<"PROFILE,"<<n<<','<<profile<<','<<count<<','<<routes.size()<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(!(got==expected))throw std::runtime_error("summary parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
