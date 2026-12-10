#pragma once
#include "normalization.hpp"
namespace manti::dag175 {
using dag160::Layout;using dag102::Q;using dag102::Z;using dag102::I;using dag102::Id;using dag102::Rows;using dag102::Builder;using dag102::Program;using dag102::Code;
struct Stats{
    std::size_t integer_ops=0,fraction_ops=0,integer_slots=0,fraction_slots=0;
    std::size_t native_rows=0,gmp_rows=0,integral_rows=0;
    std::size_t integer_aliases=0,fraction_aliases=0;
    std::size_t integer_native_slots=0,fraction_native_slots=0;
    std::size_t native_reduced=0,native_wide_reduced=0,gmp_word_reduced=0;
};
class Workspace {
    const Layout& layout_;
    std::vector<Z> storage_;
    std::vector<mpz_srcptr> refs_;
    enum class GmpCode{add,mul,mul_small};
    // Pointers to ref entries are stable for the workspace lifetime.
    // Input entries are refreshed per row, never baked into instructions.
    struct GmpStep{GmpCode code;mpz_ptr dst;const mpz_srcptr* a;const mpz_srcptr* b;long small;};
    struct Binding{std::size_t node,symbol;};
    std::vector<GmpStep> gmp_tape_;
    std::vector<Binding> bindings_;
#if defined(__SIZEOF_INT128__)
    std::vector<dag102::W> native_;
#endif
public:
    explicit Workspace(const Layout& l):layout_(l),storage_(l.slots),refs_(l.program.nodes.size())
#if defined(__SIZEOF_INT128__)
    ,native_(l.native_slots)
#endif
    {
        for(std::size_t i=0;i<refs_.size();++i){
            const auto& n=l.program.nodes[i];
            if(n.code==Code::constant)refs_[i]=n.value.get_mpz_t();
            else if(n.code!=Code::input)refs_[i]=storage_[l.slot[i]].get_mpz_t();
        }
        if(l.decode_gmp){
            auto small=[](const auto& n){return n.code==Code::constant&&n.fits&&n.small>=std::numeric_limits<long>::min()&&n.small<=std::numeric_limits<long>::max();};
            gmp_tape_.reserve(l.program.arithmetic);
            for(std::size_t i=0;i<refs_.size();++i){
                const auto& n=l.program.nodes[i];
                if(n.code==Code::input){bindings_.push_back({i,n.a});continue;}
                if(n.code==Code::constant)continue;
                auto dst=storage_[l.slot[i]].get_mpz_t();
                if(n.code==Code::add)gmp_tape_.push_back({GmpCode::add,dst,&refs_[n.a],&refs_[n.b],0});
                else if(small(l.program.nodes[n.a]))gmp_tape_.push_back({GmpCode::mul_small,dst,&refs_[n.b],nullptr,static_cast<long>(l.program.nodes[n.a].small)});
                else if(small(l.program.nodes[n.b]))gmp_tape_.push_back({GmpCode::mul_small,dst,&refs_[n.a],nullptr,static_cast<long>(l.program.nodes[n.b].small)});
                else gmp_tape_.push_back({GmpCode::mul,dst,&refs_[n.a],&refs_[n.b],0});
            }
        }
    }
    // Self-referential tape must never be copied or relocated.
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    Workspace(Workspace&&)=delete;
    Workspace& operator=(Workspace&&)=delete;
    bool native(const std::vector<Q>& row){
#if defined(__SIZEOF_INT128__)
        for(const auto& n:layout_.tape){
            if(n.code==Code::input){I v;if(!dag96::read64(dag102::Workspace::symbol(row,n.a),v))return false;native_[n.dst]=v;}
            else if(n.code==Code::constant){if(!n.fits)return false;native_[n.dst]=n.small;}
            else{
                // Capture both source values before overwriting an alias.
                // On overflow abandon this row; GMP restarts from inputs.
                const auto a=native_[n.a],b=native_[n.b];dag102::W value;
                const bool overflow=n.code==Code::add?__builtin_add_overflow(a,b,&value):__builtin_mul_overflow(a,b,&value);
                if(overflow)return false;
                native_[n.dst]=value;
            }
        }
        return true;
#else
        (void)row;return false;
#endif
    }
    void gmp(const std::vector<Q>& row){
        if(layout_.decode_gmp){
            for(const auto& b:bindings_)refs_[b.node]=dag102::Workspace::symbol(row,b.symbol);
            for(const auto& s:gmp_tape_){
                switch(s.code){
                    case GmpCode::add:mpz_add(s.dst,*s.a,*s.b);break;
                    case GmpCode::mul:mpz_mul(s.dst,*s.a,*s.b);break;
                    case GmpCode::mul_small:mpz_mul_si(s.dst,*s.a,s.small);break;
                }
            }
            return;
        }
        const auto& p=layout_.program;
        for(std::size_t i=0;i<p.nodes.size();++i){
            const auto& n=p.nodes[i];
            if(n.code==Code::input)refs_[i]=dag102::Workspace::symbol(row,n.a);
            else if(n.code==Code::constant)continue;
            else{
                auto dst=storage_[layout_.slot[i]].get_mpz_t();
                if(n.code==Code::add)mpz_add(dst,refs_[n.a],refs_[n.b]);
                else{
                    const auto& a=p.nodes[n.a];const auto& b=p.nodes[n.b];
                    if(a.code==Code::constant&&a.fits&&a.small>=std::numeric_limits<long>::min()&&a.small<=std::numeric_limits<long>::max())
                        mpz_mul_si(dst,refs_[n.b],static_cast<long>(a.small));
                    else if(b.code==Code::constant&&b.fits&&b.small>=std::numeric_limits<long>::min()&&b.small<=std::numeric_limits<long>::max())
                        mpz_mul_si(dst,refs_[n.a],static_cast<long>(b.small));
                    else mpz_mul(dst,refs_[n.a],refs_[n.b]);
                }
            }
        }
    }
    Q output(std::size_t index,bool used_native,std::size_t* reduced=nullptr,std::size_t* wide=nullptr,std::size_t* word=nullptr)const{
        auto [n,d]=layout_.program.outputs[index];Q q;
#if defined(__SIZEOF_INT128__)
        if(used_native){
            auto [nn,dd]=layout_.native_outputs[index];
            const auto a=native_[nn],b=native_[dd];
            if(layout_.reduce_native&&dag160::reduce_word_fraction(q.get_mpq_t(),a,b)){
                if(reduced)++*reduced;return q;
            }
            if(layout_.reduce_native&&reduce_wide_word(q.get_mpq_t(),a,b)){if(wide)++*wide;return q;}
            dag102::set_w(mpq_numref(q.get_mpq_t()),a);dag102::set_w(mpq_denref(q.get_mpq_t()),b);
        }
        else
#endif
        {mpz_set(mpq_numref(q.get_mpq_t()),refs_[n]);mpz_set(mpq_denref(q.get_mpq_t()),refs_[d]);}
        if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0){
            if(!used_native&&layout_.reduce_native&&reduce_gmp_word(q.get_mpq_t())){if(word)++*word;}
            else q.canonicalize();
        }
        return q;
    }
    // Clear borrowed input pointers at the end of every GMP row, including
    // exceptional exits. No row storage is retained by the session.
    void clear_inputs()noexcept{
        for(auto i:inputs_)refs_[i]=nullptr;
    }
private:
    std::vector<std::size_t> inputs_;
public:
    void prepare_inputs(){
        inputs_.clear();
        for(std::size_t i=0;i<layout_.program.nodes.size();++i)
            if(layout_.program.nodes[i].code==Code::input)inputs_.push_back(i);
    }
};
class Session;
class Plan {
    friend class Session;
    Layout integral_,fraction_;
    std::vector<Id> inputs_;
    std::vector<std::size_t> map_,last_;
    Plan()=default;
public:
    static std::shared_ptr<const Plan> compile(const Builder& b,const std::vector<Id>& out,dag96::Limits limits={},bool reuse=true,bool compact=true,bool decode=true,bool reduce=true){
        auto base=dag96::Plan::compile(b,out,limits);if(!base)return {};
        std::shared_ptr<Plan> p(new Plan);
        try{
            p->integral_=Layout(Program::compile(base->formulas(),true),reuse,compact,decode,reduce);
            p->fraction_=Layout(Program::compile(base->formulas(),false),reuse,compact,decode,reduce);
        }catch(const std::length_error&){return {};}
        p->inputs_=base->inputs();p->map_=base->output_map();
        p->last_.resize(base->formulas().size());
        for(std::size_t i=0;i<p->map_.size();++i)p->last_[p->map_[i]]=i;
        return p;
    }
    const auto& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return {integral_.program.arithmetic,fraction_.program.arithmetic,integral_.slots,fraction_.slots,0,0,0,integral_.aliases,fraction_.aliases,integral_.native_slots,fraction_.native_slots};}
};
class Session{
    std::shared_ptr<const Plan> plan_;
    Workspace integer_,fraction_;
    static std::shared_ptr<const Plan> checked(std::shared_ptr<const Plan> p){
        if(!p)throw std::invalid_argument("missing plan");return p;
    }
public:
    explicit Session(std::shared_ptr<const Plan> p):plan_(checked(std::move(p))),
        integer_(plan_->integral_),fraction_(plan_->fraction_){
        integer_.prepare_inputs();fraction_.prepare_inputs();
    }
    Session(const Session&)=delete;Session& operator=(const Session&)=delete;
    // Single caller. The immutable plan can be shared by independent sessions.
    Rows evaluate(const Rows& rows,Stats* evidence=nullptr){
        Stats s=plan_->stats();Rows result;result.reserve(rows.size());
        std::vector<Q> unique(plan_->last_.size());
        for(const auto& row:rows){
            if(row.size()!=plan_->inputs_.size())throw std::invalid_argument("input count");
            bool all_integer=true;
            for(const auto& q:row){
                auto d=mpq_denref(q.get_mpq_t());
                if(mpz_sgn(d)==0)throw std::domain_error("zero denominator");
                all_integer=all_integer&&mpz_cmp_ui(d,1)==0;
            }
            if(all_integer)++s.integral_rows;
            auto& w=all_integer?integer_:fraction_;
            bool native=w.native(row);
            struct Clear{Workspace& w;bool active;~Clear(){if(active)w.clear_inputs();}} guard{w,!native};
            if(native)++s.native_rows;else{w.gmp(row);++s.gmp_rows;}
            std::vector<Q> out;out.reserve(plan_->map_.size());
            if(plan_->map_.size()==1)out.push_back(w.output(plan_->map_[0],native,&s.native_reduced,&s.native_wide_reduced,&s.gmp_word_reduced));
            else{
                for(std::size_t i=0;i<plan_->last_.size();++i)unique[i]=w.output(i,native,&s.native_reduced,&s.native_wide_reduced,&s.gmp_word_reduced);
                for(std::size_t i=0;i<plan_->map_.size();++i){
                    auto k=plan_->map_[i];if(plan_->last_[k]==i)out.push_back(std::move(unique[k]));else out.push_back(unique[k]);
                }
            }
            result.push_back(std::move(out));
        }
        if(evidence)*evidence=s;return result;
    }
};
using Candidate=runtime75::Candidate<Rows,Rows>;
inline void append(std::vector<Candidate>& r,const Builder& b,const std::vector<Id>& out){auto p=Plan::compile(b,out);if(!p)return;r.push_back({"v175/word_denominator",[p](){auto s=std::make_shared<Session>(p);return [s](const Rows& rows){return s->evaluate(rows);};}});}
}
