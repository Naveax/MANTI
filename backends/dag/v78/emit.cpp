#include "generator.hpp"
#include "fixtures.hpp"
#include <fstream>
#include <iostream>
int main(int argc,char** argv){
    if(argc!=2)return 2;
    std::ofstream file(argv[1],std::ios::binary|std::ios::trunc);if(!file)throw std::runtime_error("open output");
    file<<"#pragma once\n";
    for(unsigned i=0;i<5;++i){auto f=manti::dag78::fixture(i);auto g=manti::dag78::generate(f.graph,f.outputs,i);file<<g.source;
        std::cout<<"kernel="<<i<<" nodes="<<g.nodes<<" operations="<<g.operations<<" source_bytes="<<g.source.size()<<" native_constants="<<g.native_constants<<'\n';}
    file.close();if(!file)throw std::runtime_error("write output");
}
