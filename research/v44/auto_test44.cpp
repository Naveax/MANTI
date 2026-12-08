#include "auto44.hpp"
#include <iostream>
using namespace u44;
int main(){S frames=0,checks=0,rejected=0,selected=0;for(unsigned p=0;p<2;p++)for(S n:{64,512})for(unsigned d:{1u,4u,8u}){GeometryPlan a(p,n,d,true),b(p,n,d,false);selected+=a.hybrid();std::vector<V> in(1,V(3*n,Q(1,p?7:1)));for(unsigned j=0;j<d;j++){V m(12,Q(1,p?3:1));in.push_back(m);}for(unsigned f=0;f<4;f++){in[0][f]=Q(f);a.run(in);b.run(in);if(a.output(0)!=b.output(0))return 1;checks+=3*n;frames++;}auto old=a.output(0);in[0][0]=65;try{a.run(in);return 2;}catch(const std::domain_error&){}if(a.output(0)!=old)return 3;rejected++;}std::cout<<"frames="<<frames<<" comparisons="<<checks<<" rejected="<<rejected<<" selected="<<selected<<'\n';}
