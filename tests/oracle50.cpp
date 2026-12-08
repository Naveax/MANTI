#include "bridge50.hpp"
#include <iostream>
using namespace u50;
Q read(){std::string s;if(!(std::cin>>s))throw std::runtime_error("input");return canonical(Q(s));}
int main(){S n,frames;unsigned fac;std::cin>>n>>frames>>fac;Q r=read(),k=read();if(r!=canonical(Q(7,3)))throw std::runtime_error("radius");Bridge c(24,56,k,{1+fac%4,fac,50,8});V p(3*n);for(auto& x:p)x=read();c.reset(p);for(S t=0;t<frames;t++){S m;std::cin>>m;std::vector<Edit> es(m);for(auto& e:es){std::cin>>e.id;for(auto&x:e.p)x=read();}c.update(es);for(auto& x:c.force())std::cout<<x<<' ';std::cout<<'\n';}}
