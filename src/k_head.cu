// lm_head 的 top-64。第一波 strip 是整個詞表的均勻抽樣，用它的第 64 大「分段最大值」當門檻（必定不高於真正的第 64 名），
// 之後的 strip 只收集超過門檻的候選，因此不必把 20 萬個 logits 寫回記憶體，結果仍然精確。
#include "ops.h"
#include "mma.h"
__device__ __forceinline__ float cap_logit(float x) { return SOFTCAP * tanhf(x * (OUT_MULT / SOFTCAP)); }
__global__ void k_head_thr(const float* l0, int n0, HeadOut h, float* thr, int T) {
  __shared__ float sm[256]; __shared__ float th_; const int t = blockIdx.x, th = threadIdx.x; const float* X = l0 + (size_t)t * n0; float mx = -INFINITY, z = 0;
  for (int i = th * 4; i < n0; i += 1024) { const float4 v = *(const float4*)(X + i); mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); if (h.z) z += __expf(cap_logit(v.x)) + __expf(cap_logit(v.y)) + __expf(cap_logit(v.z)) + __expf(cap_logit(v.w)); }
  sm[th] = mx; __syncthreads(); int rk = 0; for (int i = 0; i < 256; i++) rk += sm[i] > mx || (sm[i] == mx && i < th); __syncthreads(); if (rk == TOPN - 1) th_ = mx; __syncthreads(); const float thv = th_;
  if (th == 0) { h.cnt[t] = 0; thr[t] = thv; } __syncthreads();
  for (int i = th * 4; i < n0; i += 1024) { const float4 v = *(const float4*)(X + i); const float u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) if (u[j] >= thv) { const int p = atomicAdd(h.cnt + t, 1); if (p < h.cap) { h.cv[(size_t)t * h.cap + p] = u[j]; h.ci[(size_t)t * h.cap + p] = h.ids[(i + j) >> 5] + ((i + j) & 31); } } }
  if (h.z) { sm[th] = z; __syncthreads(); if (th == 0) { double a = 0; for (int i = 0; i < 256; i++) a += sm[i]; h.z[t] = (float)a; } }
}
// 候選通常有一兩千個。先用 256 個執行緒各自最大值的第 64 名當新門檻（至少有 64 個值不小於它），留下的只剩一兩百個，再做精確排名
__global__ void k_head_final(HeadOut h, float* val, int* idx, float* lse, bool cap) {
  __shared__ float sm[256]; __shared__ float cv[1024]; __shared__ int ci[1024]; __shared__ int cnt_; __shared__ float th_; const int t = blockIdx.x, n = min(h.cnt[t], h.cap), th = threadIdx.x; const float* V = h.cv + (size_t)t * h.cap; const int* I = h.ci + (size_t)t * h.cap;
  float mx = -INFINITY; for (int i = th; i < n; i += 256) mx = fmaxf(mx, V[i]); sm[th] = mx; if (th == 0) { cnt_ = 0; th_ = -INFINITY; } __syncthreads();
  int rk = 0; for (int i = 0; i < 256; i++) rk += sm[i] > mx || (sm[i] == mx && i < th); __syncthreads(); if (rk == TOPN - 1) th_ = mx; __syncthreads(); const float thv = th_;
  for (int i = th; i < n; i += 256) { const float v = V[i]; if (v >= thv) { const int p = atomicAdd(&cnt_, 1); if (p < 1024) { cv[p] = v; ci[p] = I[i]; } } } __syncthreads(); const int m = cnt_;
  if (m <= 1024) { for (int i = th; i < m; i += 256) { const float v = cv[i]; const int id = ci[i]; int q = 0; for (int j = 0; j < m && q < TOPN; j++) { const float u = cv[j]; q += u > v || (u == v && ci[j] < id); } if (q < TOPN) { val[t * TOPN + q] = cap ? cap_logit(v) : v; idx[t * TOPN + q] = id; } } }
  else for (int i = th; i < n; i += 256) { const float v = V[i]; const int id = I[i]; int q = 0; for (int j = 0; j < n && q < TOPN; j++) { const float u = V[j]; q += u > v || (u == v && I[j] < id); } if (q < TOPN) { val[t * TOPN + q] = cap ? cap_logit(v) : v; idx[t * TOPN + q] = id; } }
  if (th == 0) lse[t] = h.cnt[t] > h.cap ? INFINITY : h.z ? logf(h.z[t]) : 0.f;  // INFINITY：候選溢出，呼叫端要重算
}
void op_head_thr(const float* l0, int n0, const HeadOut& h, float* thr, int T, cudaStream_t s) { k_head_thr<<<T, 256, 0, s>>>(l0, n0, h, thr, T); CK(cudaGetLastError()); }
void op_head_final(const HeadOut& h, int T, float* val, int* idx, float* lse, bool cap, cudaStream_t s) { k_head_final<<<T, 256, 0, s>>>(h, val, idx, lse, cap); CK(cudaGetLastError()); }
