#include "pipeline.hpp"
#include <iostream>
using namespace manti::dag79;
int main(int argc,char**){
 bool gpu=argc>1;if(gpu&&!manti::dag73::gpu_available())return 77;
 Builder b;auto x=b.input(),y=b.input(),z=b.input(),zero=b.constant(0),one=b.constant(1),a=b.binary(Op::add,x,zero);
 auto out=b.binary(Op::add,b.binary(Op::mul,a,y),b.binary(Op::mul,a,z));
 for(unsigned i=0;i<24;++i){out=b.binary(Op::add,out,zero);out=b.binary(Op::mul,out,one);out=b.binary(Op::mul,out,b.constant(2));}
 Options o;o.execution={gpu,64u*1024u*1024u,4096};
 for(unsigned n:{128u,1024u})for(bool mixed:{false,true}){
    manti::dag74::Trace train,holdout;
    for(unsigned k=0;k<4;++k){Rows a,c;for(unsigned i=0;i<n;++i){a.push_back({mixed&&i%8==0?Q(1,3):Q(i%127+k),2,3});c.push_back({mixed&&i%8==0?Q(2,7):Q((i+19)%127+k),3,4});}train.push_back(a);holdout.push_back(c);}
    auto d=calibrate(b,{out},train,holdout,o,{1000000,5,.05,.1});
    for(auto stage:{0,1})for(auto& e:stage?d.holdout:d.training)for(std::size_t i=0;i<e.raw.size();++i)for(std::size_t j=0;j<e.raw[i].warm_ms.size();++j)
        std::cout<<"sample,"<<n<<','<<mixed<<','<<stage<<','<<e.id<<','<<i<<','<<e.raw[i].cold_ms<<','<<j<<','<<e.raw[i].warm_ms[j]<<'\n';
    std::cout<<"decision,"<<n<<','<<mixed<<','<<d.winner<<','<<d.selected<<','<<d.accepted<<','<<d.calibration_ms<<'\n';
 }
}
