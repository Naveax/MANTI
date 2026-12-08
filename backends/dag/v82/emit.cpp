#include "generator.hpp"
#include "fixtures.hpp"
#include <fstream>
#include <iostream>
int main(int argc,char** argv){
    if(argc!=2)return 2;
    std::ofstream f(argv[1],std::ios::binary|std::ios::trunc);if(!f)throw std::runtime_error("open output");
    f<<"#pragma once\n#include \"../v70/native_program.hpp\"\n#if defined(__CUDACC__)\n#define MANTI82_HD __host__ __device__\n#else\n#define MANTI82_HD\n#endif\nnamespace manti::generated82 {\nusing dag70::I;template<unsigned K> struct Kernel;\n";
    for(unsigned i=0;i<manti::dag82::fixture_count;++i){auto x=manti::dag82::fixture(i);auto g=manti::dag82::generate(x.graph,x.outputs,i);f<<g.source;
        std::cout<<"kernel="<<i<<" nodes="<<g.nodes<<" ops="<<g.operations<<" bytes="<<g.source.size()<<" native="<<g.native_constants<<'\n';}
    f<<"}\n#undef MANTI82_HD\n";f.close();if(!f)throw std::runtime_error("write output");
}
