#include "wide41.hpp"
#include <iostream>
#include <string>
int main(){std::string x,y;int d;while(std::cin>>d>>x>>y){try{auto r=u41::general({mpz_class(x,16)},{mpz_class(y,16)},d!=0);std::cout<<r[0].get_str(16)<<'\n';}catch(const std::domain_error&){std::cout<<"ZERO\n";}}}
