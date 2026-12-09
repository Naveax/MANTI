#pragma once
#include "../v92/contact.hpp"
namespace manti::physics99 {
using physics92::Point;using physics92::Points;using physics92::I;using physics92::W;
using physics92::Bounds;using physics92::Moment;
struct Options{std::size_t leaf=16,min_aggregate=12;};
struct Stats{std::uint64_t explicit_pairs=0,aggregated_pairs=0,pruned_pairs=0,moment_evaluations=0,box_tests=0;std::size_t nodes=0;};
struct Result{Points force;Stats stats;};
struct Node{
    Bounds box;std::size_t begin=0,end=0,left=0,right=0;
    bool compact=false;Moment moment;
    std::size_t count()const{return end-begin;}
    bool leaf()const{return left==right;}
};
inline std::uint64_t pair_count(std::size_t n){return n<2?0:std::uint64_t(n)*(n-1)/2;}
class Tree{
    const Points& p_;I r_;Options o_;
    std::vector<std::size_t> ids_;std::vector<Node> nodes_;
    Result result_;
    std::size_t build(std::size_t lo,std::size_t hi){
        Node n;n.begin=lo;n.end=hi;n.box.lo=n.box.hi=p_[ids_[lo]];
        for(auto i=lo+1;i<hi;++i)physics92::extend(n.box,p_[ids_[i]]);
        auto id=nodes_.size();nodes_.push_back(n);
        // Compact local origins: moments are never formed across enormous
        // world-coordinate spans. For full-contact cross boxes, this test
        // must hold since every coordinate span is < 2R.
        n.compact=true;
        for(unsigned a=0;a<3;++a)if(physics92::axis(n.box.hi,a)-physics92::axis(n.box.lo,a)>=2*r_)n.compact=false;
        if(n.compact&&hi-lo>=o_.min_aggregate)
            for(auto i=lo;i<hi;++i)n.moment.add(p_[ids_[i]],n.box.lo);
        if(hi-lo>o_.leaf){
            auto axis=physics92::sweep_axis(n.box),mid=lo+(hi-lo)/2;
            std::nth_element(ids_.begin()+lo,ids_.begin()+mid,ids_.begin()+hi,[&](auto i,auto j){
                auto a=physics92::axis(p_[i],axis),b=physics92::axis(p_[j],axis);return a<b||(a==b&&i<j);});
            n.left=build(lo,mid);n.right=build(mid,hi);
        }
        nodes_[id]=std::move(n);return id;
    }
    void visit(std::size_t ai,std::size_t bi){
        auto& a=nodes_[ai];auto& b=nodes_[bi];bool same=ai==bi;
        auto count=same?pair_count(a.count()):std::uint64_t(a.count())*b.count();
        if(!count)return;
        ++result_.stats.box_tests;
        if(!same&&physics92::separate(a.box,b.box,r_)){result_.stats.pruned_pairs+=count;return;}
        if(a.compact&&b.compact&&a.count()>=o_.min_aggregate&&b.count()>=o_.min_aggregate&&physics92::complete(a.box,b.box,r_)){
            for(auto i=a.begin;i<a.end;++i)cuda58::add(result_.force[ids_[i]],b.moment.force(p_[ids_[i]],b.box.lo,r_));
            result_.stats.moment_evaluations+=a.count();
            if(!same){
                for(auto i=b.begin;i<b.end;++i)cuda58::add(result_.force[ids_[i]],a.moment.force(p_[ids_[i]],a.box.lo,r_));
                result_.stats.moment_evaluations+=b.count();
            }
            result_.stats.aggregated_pairs+=count;return;
        }
        if(a.leaf()&&b.leaf()){
            for(auto i=a.begin;i<a.end;++i)
                for(auto j=same?i+1:b.begin;j<b.end;++j)
                    physics92::add_pair(result_.force,p_,ids_[i],ids_[j],r_);
            result_.stats.explicit_pairs+=count;return;
        }
        if(same){visit(a.left,a.left);visit(a.left,a.right);visit(a.right,a.right);}
        else if(!a.leaf()&&(b.leaf()||a.count()>=b.count())){visit(a.left,bi);visit(a.right,bi);}
        else{visit(ai,b.left);visit(ai,b.right);}
    }
public:
    Tree(const Points& p,I r,Options o):p_(p),r_(r),o_(o){
        if(!o.leaf||o.leaf>256||o.min_aggregate<2||o.min_aggregate>256)throw std::invalid_argument("tree options");
        cuda58::validate(p,r);
    }
    Result run(){
        result_={};result_.force.resize(p_.size());
        if(p_.empty())return std::move(result_);
        // Existing full-scene O(N) shortcut, bypass tree construction.
        auto box=physics92::bounds(p_);
        if(physics92::complete(box,box,r_)){
            auto v=physics92::aggregate(p_,r_);result_.force=std::move(v.force);
            result_.stats.aggregated_pairs=v.stats.aggregated_pairs;result_.stats.moment_evaluations=v.stats.moment_evaluations;return std::move(result_);
        }
        // Telemetry uses uint64 pair accounting. Reject impossible-to-count sizes.
        if(p_.size()>UINT32_MAX)throw std::range_error("pair accounting");
        nodes_.clear();ids_.resize(p_.size());std::iota(ids_.begin(),ids_.end(),0);
        build(0,p_.size());result_.stats.nodes=nodes_.size();visit(0,0);
        if(result_.stats.explicit_pairs+result_.stats.aggregated_pairs+result_.stats.pruned_pairs!=pair_count(p_.size()))throw std::logic_error("pair partition");
        return std::move(result_);
    }
};
inline Result compute(const Points& p,I r,Options o={}){return Tree(p,r,o).run();}
}
