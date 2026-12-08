#include "persistent.hpp"
#include <iostream>
using namespace manti::dag73;
void ck(bool b){if(!b)throw std::runtime_error("V73 parity");}
int main(int argc,char**){
    bool physical=argc>1;if(physical&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Builder b;auto x=b.input(),y=b.input(),sum=b.binary(manti::dag70::Op::add,x,y),p=b.binary(manti::dag70::Op::mul,sum,sum),d=b.binary(manti::dag70::Op::div,p,y);
    manti::dag70::Batch ref(b,{sum,p,d});std::size_t frames=0,checks=0,creations=0,uploads=0;
    for(std::size_t cap:{1u,7u,32u,129u}){
        Options o{physical?Mode::cuda:Mode::host_model,65536,cap};PersistentBatch e(b,{sum,p,d},o);ck(e.capacity_rows()==cap);
        ck(e.evaluate({}).stats.workspace_creations==0);
        ck(e.evaluate({{Q(1,3),2}}).stats.workspace_creations==0);
        bool made=false;
        for(unsigned k=0;k<48;++k){
            auto n=(k*31)%258;Rows rows;for(unsigned i=0;i<n;++i)rows.push_back({(i+k)%9==0?Q(1,3):Q(static_cast<long>(i+k)),Q(1+(i%5))});
            auto out=e.evaluate(rows);ck(out.outputs==ref.evaluate(rows).outputs);
            auto s=out.stats;ck(s.native_rows+s.gmp_rows==n&&s.capacity_rows==cap&&s.payload_bytes<=o.buffer_budget);
            ck(s.workspace_creations<=1);if(made)ck(!s.workspace_creations&&!s.program_upload_bytes);
            made|=s.workspace_creations!=0;creations+=s.workspace_creations;uploads+=s.program_upload_bytes;
            if(physical&&s.chunks)ck(s.input_upload_bytes>0&&s.download_bytes>0);
            if(!physical)ck(!s.program_upload_bytes&&!s.input_upload_bytes&&!s.download_bytes);
            ++frames;checks+=3*n;
        }
        ck(made);try{e.evaluate({{1,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){}
        auto valid=e.evaluate({{1,1}});ck(valid.outputs==ref.evaluate({{1,1}}).outputs&&!valid.stats.workspace_creations);
    }
    Builder c;auto q=c.constant(Q(1,3));PersistentBatch constant(c,{q},{physical?Mode::cuda:Mode::host_model,1024,1});
    ck(constant.evaluate({{}, {}}).stats.gmp_rows==2);
    try{PersistentBatch bad(b,{d},{physical?Mode::cuda:Mode::host_model,1,1});throw std::logic_error("budget accepted");}catch(const std::range_error&){}
    ck(creations==4);std::cout<<"frames="<<frames<<" output_checks="<<checks<<" workspace_creations="<<creations<<" program_upload_bytes="<<uploads<<" physical="<<physical<<'\n';
}
