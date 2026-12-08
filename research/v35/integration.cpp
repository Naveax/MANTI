#define main oldmain
#include "graph_test.cpp"
#undef main
#include "frontier35.hpp"
#include "packed35.hpp"
#include "profile35.hpp"
int main(){std::mt19937_64 r(35005);S count=0,frames=0,packchecks=0;for(int p=0;p<4;++p)for(int sh=0;sh<3;++sh)for(S k:{1,16,64,255}){Graph g(graph(8195,256,sh));Engine<Rat> b(g);u35::Frontier<Rat>a(g);Engine<Q> ref(g);std::vector<Q> in(256);for(auto&x:in)x=gen(r,p);in[0]=Q(3,7);auto h=convert(in);auto policy=u35::profile(p,sh,k);if(policy.threads)a.full(h);else b.full(h);for(int j=0;j<3;++j){std::vector<S> ix;for(S i=1;i<256;++i)ix.push_back(i);std::shuffle(ix.begin(),ix.end(),r);ix.resize(k);std::sort(ix.begin(),ix.end());std::vector<std::pair<S,Rat>> edits;for(S i:ix){in[i]=gen(r,p);edits.emplace_back(i,Rat::from(in[i]));}if(policy.threads)a.update(edits,policy.threads,policy.cutoff);else b.update(edits);ref.full(in);for(S i=0;i<g.nodes.size();++i){assert((policy.threads?a.value(i).exact():b.value(i).exact())==ref.value(i));++count;}++frames;}}
for(unsigned b=0;b<=64;++b)for(unsigned cap=b;cap<=64;++cap){auto w=u35::width_choice(b,cap);assert(w>=b&&w<=cap);std::vector<uint64_t>v(65);for(auto&x:v)x=b==64?r():b?r()&((uint64_t(1)<<b)-1):0;auto f=u35::Field::pack(v,w);for(S i=0;i<v.size();++i){assert(f.get(i)==v[i]);++packchecks;}}
std::cout<<"{\"frames\":"<<frames<<",\"dag_values\":"<<count<<",\"packed_values\":"<<packchecks<<",\"mismatches\":0}\n";}
