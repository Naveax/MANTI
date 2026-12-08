#pragma once
#include <array>
#include <cstddef>
namespace contact46 {
inline constexpr std::array<std::array<size_t,4>,8> profiles46={{
    {{0,256,4,1}},
    {{0,1024,4,1}},
    {{1,256,4,1}},
    {{1,1024,4,1}},
    {{2,256,1,1}},
    {{2,1024,1,1}},
    {{3,256,3,1}},
    {{3,1024,4,1}},
}};
}
