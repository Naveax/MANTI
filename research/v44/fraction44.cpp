#include "graph44.hpp"
#include <iostream>
using namespace u44;
int main(){Graph<R> g({{Op::Input},{Op::Input},{Op::Input},{Op::Input},{Op::Affine,0,1},{Op::Affine,4,2},{Op::Div,5,3},{Op::Mul,6,0},{Op::Sub,7,3}},{5,8},{3,12,12,3},true);std::string s;while(std::cin>>s){std::vector<V> in(4);in[0].push_back(Q(s));for(S j=0;j<4;j++){S n=(j==1||j==2)?12:3;while(in[j].size()<n){if(!(std::cin>>s))return 2;in[j].push_back(Q(s));}}g.run(in);for(S j=0;j<2;j++)for(auto&q:g.output(j))std::cout<<q.get_str()<<' ';std::cout<<'\n';}}
