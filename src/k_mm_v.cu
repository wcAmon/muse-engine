// 視覺 fc1：NVFP4 權重 x 2 digit activation
#include "k_mm.inc"
void op_vfc1(const Mat& m, const float* bias, const uint8_t* A, const float* ags, int T, uint8_t* out, cudaStream_t s) {
  MMArgs a{}; a.W = m.w; a.wgs = m.wgs; a.g = m.g; a.A = A; a.ags = ags; a.T = T; a.MB = VMB; a.out = out; a.w1 = 1; a.bias = bias; const int g = (T + VMB - 1) / VMB;
  k_mm<8, 2, E_GELU8, true><<<m.g.G * g, 256, 0, s>>>(a, g); CK(cudaGetLastError());
}
