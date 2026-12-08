#pragma once
// Migration facade: preserve original implementations and semantics.
#include "legacy/bridge50.hpp"
#include "legacy/profiles50.hpp"
namespace manti {
using NativeContact = u50::Contact;
using RationalContact = u50::Bridge;
using Config = u50::Config;
using NativeEdit = u50::NativeEdit;
using RationalEdit = u50::Edit;
using Point = u50::P;
using Rational = contact46::Q;
}
