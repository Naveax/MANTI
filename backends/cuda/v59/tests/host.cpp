#include "edits.hpp"
#include <random>
#include <iostream>
using namespace manti::cuda59;
void ck(bool v){if(!v)throw std::runtime_error("edit validation");}
int main(){
 std::mt19937_64 g(590059);std::vector<Point> p(257);std::size_t checks=0;
 for(unsigned f=0;f<512;++f){
    std::vector<Edit> edits;for(unsigned i=0;i<f%258;++i)edits.push_back({i,{static_cast<I>(g()%2000)-1000,static_cast<I>(g()%2000)-1000,0}});
    std::shuffle(edits.begin(),edits.end(),g);auto s=validated_edits(p.size(),edits);
    ck(s.size()==edits.size());for(std::size_t i=0;i<s.size();++i){ck(s[i].id==i);p[s[i].id]=s[i].point;}
    for(auto& e:edits){ck(p[e.id]==e.point);checks+=3;}
 }
 unsigned rejected=0;
 for(auto edits:{std::vector<Edit>{{257,{0,0,0}}},std::vector<Edit>{{0,{0,0,0}},{0,{1,2,3}}}})try{validated_edits(257,edits);throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejected;}
 try{validated_edits(257,{{0,{manti::cuda58::coordinate_limit+1,0,0}}});throw std::logic_error("accepted");}catch(const std::range_error&){++rejected;}
 try{validated_edits(0,{{0,{0,0,0}}});throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejected;}
 ck(validated_edits(0,{}).empty());std::cout<<"edit_coordinate_checks="<<checks<<" rejects="<<rejected<<'\n';
}
