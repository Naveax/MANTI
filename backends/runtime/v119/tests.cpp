#include "policy.hpp"
#include <iostream>
using namespace manti::runtime119;
void ck(bool b){if(!b)throw std::runtime_error("V119 policy");}
int main(){
    std::vector<Evidence> e{{"base",{100,100,100},{100,100,100}},{"fast",{50,50,50},{50,50,50}},
        {"third",{70,70,70},{1,1,1}}};
    ck(decide(e,"base",0).selected=="fast");
    ck(decide(e,"base",60000,{1000,.05,1.05}).selected=="base");
    ck(decide(e,"base",0,{0,.05,1.05}).selected=="base");
    e[1].validation={50,50,110};ck(decide(e,"base",0).selected=="base");
    e[1].validation={110,110,110};ck(decide(e,"base",0).winner=="fast"&&decide(e,"base",0).selected=="base");
    e[1].train={100,100,100};e[2].train={100,100,100};
    ck(decide(e,"base",0).winner=="base");
    unsigned rejects=0;
    auto invalid=[&](const auto& fn){try{fn();throw std::logic_error("accepted invalid policy");}catch(const std::invalid_argument&){++rejects;}};
    invalid([&]{decide(e,"missing",0);});
    invalid([&]{decide(e,"base",-1);});
    invalid([&]{decide(e,"base",0,{1,1,1});});
    auto bad=e;bad[1].id="base";invalid([&]{decide(bad,"base",0);});
    bad=e;bad[1].train={1,2};invalid([&]{decide(bad,"base",0);});
    bad=e;bad[1].validation[0]=std::numeric_limits<double>::quiet_NaN();invalid([&]{decide(bad,"base",0);});
    bad=e;bad[1].validation[0]=0;invalid([&]{decide(bad,"base",0);});
    ck(quantile({1,2,3,4,5},50)==3&&quantile({1,2,3,4,5},95)==5);
    std::cout<<"V119 policy PASS rejects="<<rejects<<"\n";
}
