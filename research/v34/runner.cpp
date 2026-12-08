#include "rational34.hpp"
#include <iostream>
using namespace u34;
int main(){std::string a,b,c,d;char op;while(std::cin>>op>>a>>b>>c>>d){try{Q x{Z(a),Z(b)},y{Z(c),Z(d)};auto r=Rat::calc(op,Rat::from(x),Rat::from(y));auto z=r.exact();std::cout<<z.get_num()<<' '<<z.get_den()<<' '<<r.small()<<'\n';}catch(const std::exception&e){std::cout<<"ERR\n";}}}
