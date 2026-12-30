// tensor core 指令的實際吞吐與能耗（運算元都在暫存器，不碰記憶體）。這張卡受 300 W 功耗上限限制，耗電與資料有關，所以分固定值與亂數兩種運算元
#include "../src/common.h"
#include "../src/layout.h"
#include "../src/mma.h"
#include "meter.h"
#define UR _Pragma("unroll")
__device__ uint32_t rng(uint32_t& s) { s ^= s << 13; s ^= s >> 17; return s ^= s << 5; }
template <int KIND, int NA> __global__ void k(int it, int rnd, float* out) {
  float c[NA][4]; uint32_t a[4][4], b[NA][2], s = 0x7f7f7f7f, r = (blockIdx.x * 256 + threadIdx.x) * 2654435761u + 1; UR for (int i = 0; i < NA; i++) UR for (int j = 0; j < 4; j++) c[i][j] = 0;
  auto g = [&]() -> uint32_t { uint32_t x = rng(r); if (KIND == 1 || KIND == 2) x &= 0xbfbfbfbfu; else if (KIND >= 3) x = (x & 0xbfffbfffu); return rnd ? x : KIND == 0 ? 0x11111111u : KIND < 3 ? 0x30303030u : 0x3c003c00u; };  // 避開 NaN 與溢位
  UR for (int i = 0; i < 4; i++) UR for (int j = 0; j < 4; j++) a[i][j] = g(); UR for (int i = 0; i < NA; i++) UR for (int j = 0; j < 2; j++) b[i][j] = g();
  for (int n = 0; n < it; n++) UR for (int i = 0; i < NA; i++) { const uint32_t* A = a[i & 3];
    if constexpr (KIND == 0) mma_nvfp4<0, 0>(c[i], A[0], A[1], A[2], A[3], b[i][0], b[i][1], s, s);
    if constexpr (KIND == 1) mma_fp8(c[i], A[0], A[1], A[2], A[3], b[i][0], b[i][1]);
    if constexpr (KIND == 2) mma_mxfp8<0, 0, 0, 0>(c[i], A[0], A[1], A[2], A[3], b[i][0], b[i][1], s, s);
    if constexpr (KIND == 3) mma_f16(c[i], A[0], A[1], A[2], A[3], b[i][0], b[i][1]);
    if constexpr (KIND == 4) mma_bf16(c[i], A[0], A[1], A[2], A[3], b[i][0], b[i][1]); }
  float t = 0; UR for (int i = 0; i < NA; i++) UR for (int j = 0; j < 4; j++) t += c[i][j]; if (t == 1.2345f) out[0] = t;
}
template <int KIND> void run(const char* name, int kdim, float* o, cudaStream_t s) {
  constexpr int NA = 8, W = 8; const int it = 40000;
  for (int rnd = 0; rnd < 2; rnd++) { Meter m; auto go = [&](double ms) { const double t0 = now_ms(); int n = 0; while (now_ms() - t0 < ms) { k<KIND, NA><<<NSM, W * 32, 0, s>>>(it, rnd, o); CK(cudaStreamSynchronize(s)); n++; } return n / (now_ms() - t0); };
    go(400); m.begin(); const double r = go(600); m.end(); const double mac = (double)NSM * W * NA * it * 16 * 8 * kdim * r * 1e3;
    printf("%-10s %s：%6.1f TMAC/s，%3.0f W，%4.0f MHz，利用率 %3.0f%%，每 MAC %.2f pJ\n", name, rnd ? "亂數  " : "固定值", mac / 1e12, m.W, m.clk, mac / (NSM * (double)m.clk * 1e6 * 32 * kdim) * 100, m.W / mac * 1e12); }
}
int main() { cuda_setup(); cudaStream_t s; CK(cudaStreamCreate(&s)); float* o; CK(cudaMalloc(&o, 64)); run<0>("NVFP4 k64", 64, o, s); run<1>("FP8 k32", 32, o, s); run<2>("MXFP8 k32", 32, o, s); run<3>("F16 k16", 16, o, s); run<4>("BF16 k16", 16, o, s); }
