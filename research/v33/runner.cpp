#include "dyad33.hpp"
#include <iostream>
using namespace u33;
int main(){try{S n,m;unsigned threshold,fast;std::cin>>n>>m>>threshold>>fast;std::vector<Node> nodes(n);for(auto&t:nodes)std::cin>>t.op>>t.a>>t.b>>t.shift;Graph g(nodes);Engine e(g,fast);std::vector<D> in;for(S i=0;i<g.inputs.size();i++){std::string z;unsigned s;std::cin>>z>>s;in.emplace_back(Z(z),s);}e.full(in);auto dump=[&]{for(S i=0;i<n;i++){auto&d=e.value(i);std::cout<<d.n<<' '<<d.s<<'\n';}};dump();for(S j=0;j<m;j++){S k;std::cin>>k;std::vector<std::pair<S,D>> edits;for(S x=0;x<k;x++){S idx;std::string z;unsigned s;std::cin>>idx>>z>>s;edits.emplace_back(idx,D(Z(z),s));}e.update(edits,threshold);dump();}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
