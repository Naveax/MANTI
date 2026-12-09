#include "policy.hpp"
#include <iostream>
using manti::runtime121::admit;
void ck(bool x){if(!x)throw std::runtime_error("V121 admission");}
int main(){
    ck(!admit({})&&!admit({1023,64,1000})&&!admit({1024,7,1000})&&!admit({1024,8,999}));
    ck(admit({1024,8,1000})&&admit({3072,64,10000}));
    unsigned rejects=0;
    try{admit({1,2,1000});throw std::logic_error("invalid accepted");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"V121 admission PASS rejects="<<rejects<<"\n";
}
