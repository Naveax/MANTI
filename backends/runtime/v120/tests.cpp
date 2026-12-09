#include "policy.hpp"
#include <iostream>
using namespace manti::runtime120;
void ck(bool b){if(!b)throw std::runtime_error("V120 contract");}
int main(){
    std::vector<Evidence> e{{"base",{100,100,100},{100,100,100}},{"fast",{50,50,50},{50,50,50}},
        {"third",{70,70,70},{}}};
    ck(training_winner(e,"base")==1);
    ck(manti::runtime120::decide(e,"base",0).selected=="fast");
    ck(manti::runtime120::decide(e,"base",60000).selected=="base");
    e[1].validation={50,50,120};ck(manti::runtime120::decide(e,"base",0).selected=="base");
    unsigned rejects=0;
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted invalid");}catch(const std::invalid_argument&){++rejects;}};
    auto bad=e;bad[2].validation={1,1,1};invalid([&]{manti::runtime120::decide(bad,"base",0);});
    bad=e;bad[1].validation.clear();invalid([&]{manti::runtime120::decide(bad,"base",0);});
    bad=e;bad[0].train.clear();invalid([&]{training_winner(bad,"base");});
    invalid([&]{manti::runtime120::decide(e,"base",-1);});
    for(auto& x:e){x.train={100,100,100};x.validation.clear();}
    ck(training_winner(e,"base")==0&&manti::runtime120::decide(e,"base",0).selected=="base");
    std::cout<<"V120 staged policy PASS rejects="<<rejects<<"\n";
}
