#define main oldmain
#include "graph_test.cpp"
#undef main
#include "frontier35.hpp"
#include "packed35.hpp"
int main(){std::mt19937_64 r(35001);size_t checks=0,frames=0,fields=0,blocks=0,reject=0;for(int p=0;p<4;++p)for(int sh=0;sh<3;++sh){Graph g(graph(1027,64,sh));u35::Frontier<Rat>a(g);Engine<Q>b(g);std::vector<Q>in(64);for(auto&x:in)x=gen(r,p);in[0]=Q(3,7);a.full(convert(in));b.full(in);for(int j=0;j<40;++j){std::vector<std::pair<S,Rat>> e;for(S k=1;k<64;++k)if(r()%8==0){in[k]=gen(r,p);e.emplace_back(k,Rat::from(in[k]));}a.update(e,1+j%4,1+(j%5)*8);b.full(in);for(S i=0;i<g.nodes.size();++i){assert(a.value(i).exact()==b.value(i));++checks;}++frames;}}
for(unsigned w=0;w<=64;++w)for(size_t n:{0,1,7,63,64,65,257}){std::vector<uint64_t> v(n);for(auto&x:v)x=w==64?r():w?r()&((uint64_t(1)<<w)-1):0;auto f=u35::Field::pack(v,w);for(S i=0;i<n;++i){assert(f.get(i)==v[i]);++fields;}++blocks;}
for(unsigned w=0;w<=64;++w){std::vector<int64_t> n(513);std::vector<uint64_t>d(513);for(S i=0;i<n.size();++i){uint64_t x=w==64?r():w?r()&((uint64_t(1)<<w)-1):0;n[i]=u35::unzz(x);if(n[i]==INT64_MIN)n[i]=0;d[i]=1+(w>=63?r()&uint64_t(INT64_MAX-1):w?r()&((uint64_t(1)<<w)-1):0);}auto b=u35::SmallBlock::pack(n,d,w,std::min(w,63u));for(S i=0;i<n.size();++i){assert(b.get(i)==std::make_pair(n[i],d[i]));++fields;}++blocks;}
Graph g({{'I'},{'I'},{'/',0,1},{'+',2,0}});u35::Frontier<Rat>a(g);a.full({Rat::from(Q(1)),Rat::from(Q(1))});try{a.update({{1,Rat()}},4,1);assert(false);}catch(std::domain_error&){++reject;}assert(!a.ready());a.full({Rat::from(Q(2)),Rat::from(Q(1))});assert(a.value(3).exact()==4);try{a.update({{2,Rat()}});assert(false);}catch(std::invalid_argument&){++reject;}assert(a.ready());try{u35::Field::pack({2},1);assert(false);}catch(std::invalid_argument&){++reject;}
std::cout<<"{\"dag_values\":"<<checks<<",\"frames\":"<<frames<<",\"packed_values\":"<<fields<<",\"packed_cases\":"<<blocks<<",\"rejections\":"<<reject<<",\"mismatch\":0}\n";}
