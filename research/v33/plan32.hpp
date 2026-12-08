#pragma once
#include "exact32.hpp"
struct Plan32{
 std::vector<S> map,input;std::vector<Node> work;std::vector<S> dest;S slots=1, maxbits=0;
 explicit Plan32(const Graph&g){for(S i=0;i<g.nodes.size();i++){auto n=g.nodes[i];maxbits=std::max(maxbits,g.bounds[i]);S d=0;
 if(n.op=='I'){d=g.bounds[i]?slots++:0;input.push_back(d);}
 else if(g.bounds[i]){S a=map[n.a],b=n.op=='S'?0:map[n.b];S prev=slots;switch(n.op){case '+':case '^':case 'D':if(!a||!b)d=a?a:b;else if(a==b&&n.op!='+')d=0;else d=slots++;break;case '&':if(!a||!b)d=0;else if(a==b)d=a;else d=slots++;break;case '*':d=a&&b?slots++:0;break;case 'S':d=!a?0:!n.b?a:slots++;break;}
 if(slots!=prev){work.push_back({n.op,a,n.op=='S'?n.b:b});dest.push_back(d);}}
 map.push_back(d);}}
 template<class T>void execute(std::vector<T>&v,const std::vector<T>&in)const{for(S i=0;i<input.size();i++)if(input[i])v[input[i]]=in[i];for(S i=0;i<work.size();i++){auto n=work[i];v[dest[i]]=calc<T>(n.op,v[n.a],n.op=='S'?0:v[n.b],n.b);}}
 void executeZ(std::vector<Z>&v,const std::vector<Z>&in)const{for(S i=0;i<input.size();i++)if(input[i])v[input[i]]=in[i];for(S i=0;i<work.size();i++){auto n=work[i];calcZ(v[dest[i]],n.op,v[n.a],v[n.op=='S'?0:n.b],n.b);}}
};
