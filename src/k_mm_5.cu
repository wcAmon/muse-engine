#include "k_mm.inc"
void mm_mt5(const MMArgs& a, int ND, Epi e, cudaStream_t s) {
  if (e == E_SWIGLU) { if (ND == 1) go<5, 1, E_SWIGLU>(a, s); else go<5, 3, E_SWIGLU>(a, s); }
  else if (e == E_F16) { if (ND == 1) go<5, 1, E_F16>(a, s); else go<5, 3, E_F16>(a, s); }
  else if (e == E_F32) go<5, 3, E_F32>(a, s); else go<5, 3, E_HEAD>(a, s);
}
