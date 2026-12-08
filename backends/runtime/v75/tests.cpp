#include "domains.hpp"
#include <iostream>
#include <random>
using namespace manti::runtime75;
void ck(bool v){if(!v)throw std::runtime_error("V75 parity");}
void verify(const Decision& d,std::size_t count,const Policy& p){
    ck(d.training.size()==count);for(auto& e:d.training)ck(e.raw.size()==p.repeats);
    ck(d.selected==(d.accepted?d.winner:d.training.front().id));
    ck(d.accepted==(d.holdout.size()==2&&manti::dag74::accept(d.holdout[0].timing,d.holdout[1].timing,d.calibration_ms,p)));
}
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!manti::dag73::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Policy p{1000000,3,.05,.1};
    manti::dag74::Builder b;auto x=b.input(),y=b.input(),sum=b.binary(manti::dag74::Op::add,x,y),out=b.binary(manti::dag74::Op::mul,sum,sum);
    auto mr=math_routes(b,{out},{gpu,65536,32});
    std::vector<MathRows> a,c;
    for(long k=0;k<3;++k){MathRows rows,other;for(long i=0;i<32;++i){rows.push_back({manti::dag74::Q(i+k),2});other.push_back({manti::dag74::Q(i+17+k,3),2});}a.push_back(rows);c.push_back(other);}
    auto md=calibrate(mr,mr.front().factory,a,c,p);verify(md,mr.size(),p);
    ContactOptions o;o.routes.baseline={2,1,101,2};o.routes.alternate=o.routes.baseline;o.routes.alternate.use_sparse_force=true;o.routes.enable_gpu=gpu;o.concurrent_threads=2;
    auto cr=contact_routes(o);ck(cr.size()==(gpu?12:3));
    auto trace=[](I offset){
        std::vector<Point> points;for(I i=0;i<64;++i)points.push_back({i*3+offset,0,0});
        std::vector<ContactCall> r{{true,8,points,{}}};
        for(I i=0;i<3;++i)r.push_back({false,0,{},{{static_cast<std::uint64_t>(i),{i*3+offset+2,1,0}}}});
        return r;
    };
    auto cd=calibrate(cr,contact_oracle(),trace(0),trace(9),p);verify(cd,cr.size(),p);
    auto gr=geometry_routes();
    std::vector<GeometryBatch> ga(3),gb(3);std::mt19937 rng(750076);
    for(auto* tr:{&ga,&gb})for(auto& batch:*tr)for(unsigned i=0;i<64;++i){
        GeometryCase c{};for(auto& pt:c.p2)for(auto& v:pt)v=static_cast<I>(rng()%2001)-1000;
        for(auto& pt:c.p3)for(auto& v:pt)v=static_cast<I>(rng()%2001)-1000;
        if(i%8==0)c.p3[0][0]=INT64_MIN;batch.push_back(c);
    }
    auto gd=calibrate(gr,gr.front().factory,ga,gb,p);verify(gd,gr.size(),p);
    using C=Candidate<int,int>;std::vector<C> synthetic{{"baseline",[]{return [](const int& x){return x;};}},{"wrong",[]{return [](const int& x){return x+1;};}}};
    unsigned rejected=0;
    try{calibrate(synthetic,synthetic[0].factory,std::vector<int>{1,2},std::vector<int>{3,4},p);throw std::logic_error("wrong route accepted");}catch(const std::runtime_error&){++rejected;}
    p.expected_calls=0;auto off=calibrate(synthetic,synthetic[0].factory,std::vector<int>{1,2},std::vector<int>{3,4},p);ck(off.selected=="baseline"&&off.training.empty());
    synthetic[1].id="baseline";try{calibrate(synthetic,synthetic[0].factory,std::vector<int>{1,2},std::vector<int>{3,4},p);throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){++rejected;}
    ck(rejected==2);
    for(auto* d:{&md,&cd,&gd}){std::cout<<"decision,"<<d->training.front().id<<','<<d->winner<<','<<d->selected<<','<<d->accepted<<','<<d->calibration_ms<<'\n';
        for(auto stage:{0,1})for(auto& e:stage?d->holdout:d->training)for(std::size_t i=0;i<e.raw.size();++i)for(std::size_t j=0;j<e.raw[i].warm_ms.size();++j)
            std::cout<<"sample,"<<d->training.front().id<<','<<stage<<','<<e.id<<','<<i<<','<<e.raw[i].cold_ms<<','<<j<<','<<e.raw[i].warm_ms[j]<<'\n';
    }
    std::cout<<"math_routes="<<mr.size()<<" contact_routes="<<cr.size()<<" geometry_routes="<<gr.size()<<" rejects="<<rejected<<" physical="<<gpu<<'\n';
}
