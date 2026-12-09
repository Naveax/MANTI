#pragma once
#include "../v85/dispatch.hpp"
namespace manti::dag112 {
using dag85::Rows;using dag85::Call;
struct Model {
    double cpu_per_row=0,accelerator_per_row=0,transfer_per_row=0,launch_ms=0;
    std::size_t capacity=0,minimum=1;
    double min_gain=.05;
};
inline void validate(const Model& m){
    for(auto x:{m.cpu_per_row,m.accelerator_per_row,m.transfer_per_row,m.launch_ms,m.min_gain})
        if(!std::isfinite(x)||x<0)throw std::invalid_argument("dispatch cost");
    if(m.cpu_per_row<=0||m.accelerator_per_row<=0||!m.minimum||m.min_gain>=1)throw std::invalid_argument("dispatch model");
}
struct Choice{std::size_t accelerator_rows=0;long double predicted_ms=0;};
// Single accelerator submission, no hidden batching. CPU and accelerator
// overlap; launch and transfer costs are included in accelerator path.
inline Choice choose(std::size_t n,const Model& m){
    validate(m);
    const long double c=m.cpu_per_row,a=static_cast<long double>(m.accelerator_per_row)+m.transfer_per_row,l=m.launch_ms;
    const auto limit=std::min(n,m.capacity);
    const long double base=c*n;
    if(!std::isfinite(base)||!std::isfinite(a))throw std::overflow_error("cost model");
    Choice best{0,base};
    if(limit<m.minimum||base<=l)return best;
    const long double root=(base-l)/(c+a);
    auto middle=root>=limit?limit:static_cast<std::size_t>(std::max(0.L,root));
    auto test=[&](std::size_t k){
        if(k<m.minimum||k>limit)return;
        auto cost=std::max(c*(n-k),l+a*k);
        if(cost<best.predicted_ms)best={k,cost};
    };
    test(m.minimum);test(limit);test(middle);if(middle<limit)test(middle+1);
    if(best.predicted_ms>base*(1-m.min_gain))return {0,base};
    return best;
}
struct Stats{std::size_t cpu_rows=0,accelerator_rows=0,replayed_rows=0;bool retired=false;};
struct Result{Rows outputs;Stats stats;};
// Explicit backend failure type: do not misclassify domain/shape errors
// or arbitrary programming errors as recoverable device failure.
struct BackendFailure:std::runtime_error{using std::runtime_error::runtime_error;};
class Dispatcher{
    Call cpu_,accelerator_;Model model_;bool retired_=false;std::mutex lock_;
    static Rows run(const Call& f,const Rows& r){
        auto out=f(r);if(out.size()!=r.size())throw std::logic_error("row count");return out;
    }
    static Rows slice(const Rows& r,std::size_t lo,std::size_t hi){
        Rows out;out.reserve(hi-lo);
        for(auto i=lo;i<hi;++i){
            std::vector<dag66::Q> row(r[i].size());
            for(std::size_t j=0;j<row.size();++j){
                auto src=r[i][j].get_mpq_t();auto dst=row[j].get_mpq_t();
                mpz_set(mpq_numref(dst),mpq_numref(src));mpz_set(mpq_denref(dst),mpq_denref(src));
            }
            out.push_back(std::move(row));
        }return out;
    }
public:
    Dispatcher(Call cpu,Call accelerator,Model m):cpu_(std::move(cpu)),accelerator_(std::move(accelerator)),model_(m){
        validate(m);if(!cpu_)throw std::invalid_argument("CPU route");
    }
    Result evaluate(const Rows& rows){
        std::lock_guard<std::mutex> guard(lock_);
        for(auto& row:rows)for(auto& q:row)if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");
        auto n=rows.size(),k=accelerator_&&!retired_?choose(n,model_).accelerator_rows:0;
        Result out;
        if(!k){out.outputs=run(cpu_,rows);out.stats.cpu_rows=n;out.stats.retired=retired_;return out;}
        auto left=slice(rows,0,n-k),right=slice(rows,n-k,n);
        auto task=std::async(std::launch::async,[&]{return run(accelerator_,right);});
        Rows c,a;std::exception_ptr cpu_error,device_error;
        try{c=run(cpu_,left);}catch(...){cpu_error=std::current_exception();}
        try{a=task.get();}catch(const BackendFailure&){retired_=true;out.stats.replayed_rows=k;}
        catch(...){retired_=true;device_error=std::current_exception();}
        if(cpu_error)std::rethrow_exception(cpu_error);
        if(device_error)std::rethrow_exception(device_error);
        if(out.stats.replayed_rows)a=run(cpu_,right);
        out.stats.cpu_rows=n-k+out.stats.replayed_rows;
        out.stats.accelerator_rows=k-out.stats.replayed_rows;out.stats.retired=retired_;
        out.outputs=std::move(c);
        out.outputs.insert(out.outputs.end(),std::make_move_iterator(a.begin()),std::make_move_iterator(a.end()));
        return out;
    }
};
}
