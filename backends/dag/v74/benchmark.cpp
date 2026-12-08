#include "selector.hpp"
#include <iostream>
using namespace manti::dag74;
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!manti::dag73::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Builder b;auto x=b.input(),zero=b.constant(0),one=b.constant(1),two=b.constant(2),a=x;
    for(unsigned i=0;i<8;++i){a=b.binary(Op::add,a,zero);a=b.binary(Op::mul,a,one);a=b.binary(Op::add,a,two);a=b.binary(Op::mul,a,two);}
    std::cout<<"rows,mixed,stage,route,repeat,cold_ms,warm_index,warm_ms\n";
    for(unsigned n:{128u,1024u})for(bool mixed:{false,true}){
        Trace train,holdout;
        for(unsigned k=0;k<4;++k){Rows a,b;for(unsigned i=0;i<n;++i){a.push_back({mixed&&i%8==0?Q(1,3):Q(static_cast<long>((i+k)%127))});b.push_back({mixed&&i%8==0?Q(2,7):Q(static_cast<long>((i+19+k)%127))});}train.push_back(a);holdout.push_back(b);}
        auto r=calibrate(b,{a},train,holdout,{gpu,64u*1024u*1024u,n},{1000000,5,.05,.1});
        for(auto stage:{0,1})for(auto& e:stage?r.holdout:r.training)for(std::size_t i=0;i<e.raw.size();++i)
            for(std::size_t j=0;j<e.raw[i].warm_ms.size();++j)std::cout<<n<<','<<mixed<<','<<stage<<','<<static_cast<int>(e.route)<<','<<i<<','<<e.raw[i].cold_ms<<','<<j<<','<<e.raw[i].warm_ms[j]<<'\n';
        std::cout<<"decision,"<<n<<','<<mixed<<','<<static_cast<int>(r.winner)<<','<<static_cast<int>(r.selected)<<','<<r.accepted<<','<<r.calibration_ms<<'\n';
    }
}
