// kernel 共用小工具：CTA 內 reduce、16 維一組的載入與儲存、FP4 量化
#pragma once
#include "ops.h"
#include "mma.h"

template <int N> __device__ __forceinline__ float cta_reduce(float v, float* sh, bool mx) {
#pragma unroll
  for (int o = 16; o; o >>= 1) { const float u = __shfl_xor_sync(0xffffffffu, v, o); v = mx ? fmaxf(v, u) : v + u; }
  const int w = threadIdx.x >> 5; if ((threadIdx.x & 31) == 0) sh[w] = v; __syncthreads(); float r = sh[0]; for (int i = 1; i < N; i++) r = mx ? fmaxf(r, sh[i]) : r + sh[i]; __syncthreads(); return r;
}
// 16 維一組寫成 FP4；ND>1 時逐次量化殘差
template <int ND> __device__ __forceinline__ void put_a4(uint8_t* A, int t, int d0, float (&x)[16], float gs, int MB, int K) {
  const float igs = rcp_a(gs); const int r = t & 15, m = (t >> 4) & 1, kb = (d0 >> 4) & 3, g = r & 7, hi = r >> 3;
#pragma unroll
  for (int d = 0; d < ND; d++) {
    float mx = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) mx = fmaxf(mx, fabsf(x[i]));
    float s; const uint32_t sb = f32_to_ue4m3v(mx * gs * (1.f / 6.f), s); const float f = gs * rcp_a(s), b = s * igs; uint32_t v[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 16; i += 2) { const uint32_t q = f32x2_to_fp4x2(x[i] * f, x[i + 1] * f); v[i >> 3] |= q << (4 * (i & 7)); if (d + 1 < ND) { const uint32_t u = fp4x2_to_f16x2(q); x[i] -= f16lo(u) * b; x[i + 1] -= f16hi(u) * b; } }
    uint8_t* B = A + a4_blk(t, d0, MB, K, ND, d); const int ln = 4 * g + (kb & 1) * 2, o = m * 16 + (hi + 2 * (kb >> 1)) * 4;
    *(uint32_t*)(B + ln * 32 + o) = v[0]; *(uint32_t*)(B + (ln + 1) * 32 + o) = v[1]; *(B + 1024 + (4 * g + m * 2 + hi) * 4 + kb) = (uint8_t)sb;
  }
}
__device__ __forceinline__ void ld16f(float (&x)[16], const uint16_t* p) { uint32_t r[8]; ld256<0, 0>(r, p);
#pragma unroll
  for (int i = 0; i < 8; i++) { x[2 * i] = f16lo(r[i]); x[2 * i + 1] = f16hi(r[i]); } }
// NP 份部分和（f16，間隔 st 個元素）依固定順序相加；先把載入都送出去再加，才不會每份各等一次 L2
template <int NP> __device__ __forceinline__ void ld16s(float (&x)[16], const uint16_t* p, size_t st) { uint32_t r[NP][8];
#pragma unroll
  for (int k = 0; k < NP; k++) ld256<0, 0>(r[k], p + k * st);
#pragma unroll
  for (int i = 0; i < 8; i++) { x[2 * i] = f16lo(r[0][i]); x[2 * i + 1] = f16hi(r[0][i]); }
#pragma unroll
  for (int k = 1; k < NP; k++)
#pragma unroll
    for (int i = 0; i < 8; i++) { x[2 * i] += f16lo(r[k][i]); x[2 * i + 1] += f16hi(r[k][i]); } }
__device__ __forceinline__ void ld16bf(float (&x)[16], const uint16_t* p) { uint32_t r[8]; ld256<0, 0>(r, p);
#pragma unroll
  for (int i = 0; i < 8; i++) { x[2 * i] = bf16_to_f32(r[i] & 0xffff); x[2 * i + 1] = bf16_to_f32(r[i] >> 16); } }
__device__ __forceinline__ void st16f(uint16_t* p, const float (&x)[16]) { uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = pack_f16x2(x[2 * i], x[2 * i + 1]); st256(p, r); }
__device__ __forceinline__ float sq(const float (&x)[16]) { float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) s += x[i] * x[i]; return s; }
__device__ __forceinline__ float amax(const float (&x)[16]) { float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) s = fmaxf(s, fabsf(x[i])); return s; }
#define SH extern __shared__ float sh[]
#define EACH _Pragma("unroll") for (int i = 0; i < 16; i++)
// h -> 正規化 -> 3 digit。center=1：權重為 1+w（層內 norm）；0：權重為 w（最後的 norm）
__device__ __forceinline__ void norm_digits(float (&x)[16], const uint16_t* w, int center, uint8_t* A, float* ags, int t, int d0, int MB, float* sh) {
  float wn[16]; ld16bf(wn, w + d0); const float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + RMS_EPS); EACH x[i] *= n * (center + wn[i]);
  const float mx = fmaxf(cta_reduce<13>(amax(x), sh, true), 1e-12f); put_a4<ND16>(A, t, d0, x, 2688.f * rcp_a(mx), MB, DM); if (threadIdx.x == 0) ags[t] = mx * (1.f / 2688.f);
}
// 8 個執行緒共有一個 128 維向量（每個 16 維）
__device__ __forceinline__ float sum8(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); return x + __shfl_xor_sync(0xffffffffu, x, 4); }
// 旋轉：第 d 維與第 d+64 維是一對，分屬第 b 與第 b+4 個執行緒
__device__ __forceinline__ void rot16(float (&x)[16], const float2* R, int b) {
  EACH { const float2 r = R[(b & 3) * 16 + i]; const float y = __shfl_xor_sync(0xffffffffu, x[i], 4); x[i] = x[i] * r.x + (b & 4 ? y * r.y : -y * r.y); }
}
