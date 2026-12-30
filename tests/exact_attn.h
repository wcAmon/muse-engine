// 精確版注意力（只供測試）：KV 存 f32、內積與 softmax 全用 f32，不經 tensor core。用連結器 --wrap 換掉 op_qprep、op_attn、op_attn_out
#pragma once
#include "../src/ops.h"
#include "../src/mma.h"
#include <map>
static bool g_exact = false; static int g_cap = 4096, g_qs = 0, g_qg = 0;  // g_qs／g_qg：在滑動視窗層／全域層模擬 E4M3 量化，位元 1=K、2=V、4=Q
__device__ __forceinline__ float q8(float x, float gain, int qm) { const int mb = qm >> 3 ? qm >> 3 : 3; const float a = fminf(fabsf(x * gain), 448.f); int e; frexpf(a, &e); e = max(e - 1, -6); const float st = ldexpf(1.f, e - mb);  // qm 的高位：尾數位元數（預設 3，即 E4M3）
  return copysignf(rintf(a / st) * st, x) / gain; }
struct XKV { float *k, *v; }; static std::map<const uint8_t*, XKV> g_x;
static XKV xkv(const uint8_t* base) { auto& x = g_x[base]; if (!x.k) { const size_t n = (size_t)g_cap * NKV * HD * 4; CK(cudaMalloc(&x.k, n)); CK(cudaMalloc(&x.v, n)); } return x; }
// qkvg 的一個值：把 np 份部分和加起來
__device__ __forceinline__ float yv(const uint16_t* Y, int np, int t, int i) { float r = 0; for (int p = 0; p < np; p++) r += f16lo(Y[((size_t)p * PTS + t) * QKVG + i]); return r; }
__global__ void x_append(const uint16_t* Y, int np, float* K, float* V, int64_t L, const float2* rope, int qm) {  // 每個 CTA 一個 (token, head)，128 個執行緒各一維
  extern __shared__ float sh[]; const int t = blockIdx.x / NKV, h = blockIdx.x % NKV, d = threadIdx.x; const float k = yv(Y, np, t, QD + h * HD + d), v = yv(Y, np, t, QD + KD + h * HD + d);
  sh[d] = k; __syncthreads(); float s = 0; for (int i = 0; i < HD; i++) s += sh[i] * sh[i]; const float n = 1.f / sqrtf(s / HD + RMS_EPS); float y = k * n;
  if (rope) { const float2 r = rope[t * 64 + (d & 63)]; const float a = sh[d & 63] * n, b = sh[(d & 63) + 64] * n; y = d < 64 ? a * r.x - b * r.y : b * r.x + a * r.y; }
  const size_t o = ((size_t)(L + t) * NKV + h) * HD + d; K[o] = qm & 1 ? q8(y, K8_GAIN, qm) : y; V[o] = qm & 2 ? q8(v, V8_GAIN, qm) : v;
}
__global__ void x_attn(const uint16_t* Y, int np, const float* K, const float* V, int64_t L, int window, const float2* rope, uint16_t* out, int qm) {  // 每個 CTA 一個 (token, query head)；輸出已乘上 sigmoid(gate)
  extern __shared__ float sh[]; float *q = sh, *p = sh + HD; const int t = blockIdx.x / NH, hd = blockIdx.x % NH, h = hd >> 4, id = threadIdx.x; const int64_t pos = L + t, lo = window ? max((int64_t)0, pos - window + 1) : 0; const int n = (int)(pos + 1 - lo);
  if (id < HD) q[id] = yv(Y, np, t, hd * HD + id); __syncthreads(); float s = 0; for (int i = 0; i < HD; i++) s += q[i] * q[i]; const float inv = 1.f / sqrtf(s / HD + RMS_EPS); float y = 0;
  if (id < HD) { y = q[id] * inv; if (rope) { const float2 r = rope[t * 64 + (id & 63)]; const float a = q[id & 63] * inv, b = q[(id & 63) + 64] * inv; y = id < 64 ? a * r.x - b * r.y : b * r.x + a * r.y; } if (qm & 4) y = q8(y, K8_GAIN, qm); } __syncthreads(); if (id < HD) q[id] = y; __syncthreads();
  float mx = -1e30f; for (int i = id; i < n; i += blockDim.x) { const float* k = K + ((size_t)(lo + i) * NKV + h) * HD; float a = 0; for (int d = 0; d < HD; d++) a += q[d] * k[d]; p[i] = a * (QK_SCALE / 11.313708498984761f); }
  __syncthreads(); for (int i = 0; i < n; i++) mx = fmaxf(mx, p[i]); __syncthreads(); for (int i = id; i < n; i += blockDim.x) p[i] = expf(p[i] - mx); __syncthreads();
  if (id < HD) { double Z = 0, o = 0; for (int i = 0; i < n; i++) { Z += p[i]; o += (double)p[i] * V[((size_t)(lo + i) * NKV + h) * HD + id]; } const float g = yv(Y, np, t, QD + 2 * KD + hd * HD + id); out[(size_t)t * QD + hd * HD + id] = pack_f16x2((float)(o / Z) / (1.f + expf(-g)), 0.f) & 0xffff; }
}
static const uint16_t* g_y; static int g_np; static const float2* g_rope; static uint16_t* g_part; static float* g_sum; constexpr int XTM = 1024;  // 這一層的 qkvg；精確版的輸出（當作只有一段、權重總和為 1）
#define QPREP _Z8op_qprepPKtiRK5KVRefliPK6float2PhPtP11CUstream_st
#define ATTN _Z7op_attnR8AttnArgsP11CUstream_st
#define ATTNOUT _Z11op_attn_outRK8AttnArgsPKtPhPfiP11CUstream_st
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
extern "C" void CAT(__real_, QPREP)(const uint16_t*, int, const KVRef&, int64_t, int, const float2*, uint8_t*, uint16_t*, cudaStream_t);
extern "C" void CAT(__real_, ATTN)(AttnArgs&, cudaStream_t);
extern "C" void CAT(__real_, ATTNOUT)(const AttnArgs&, const uint16_t*, uint8_t*, float*, int, cudaStream_t);
extern "C" void CAT(__wrap_, QPREP)(const uint16_t* y, int np, const KVRef& kv, int64_t L, int T, const float2* rope, uint8_t* qp, uint16_t* gate, cudaStream_t s) {
  CAT(__real_, QPREP)(y, np, kv, L, T, rope, qp, gate, s); if (!g_exact) return; const bool w = kv.blocks != 0; const XKV x = xkv(kv.base); g_y = y; g_np = np; g_rope = w ? rope : nullptr; if (L + T > g_cap || T > XTM) DIE("超過精確版的容量");
  x_append<<<T * NKV, HD, HD * 4, s>>>(y, np, x.k, x.v, L, g_rope, w ? g_qs : g_qg); CK(cudaGetLastError());
}
extern "C" void CAT(__wrap_, ATTN)(AttnArgs& a, cudaStream_t s) {
  CAT(__real_, ATTN)(a, s); if (!g_exact) return; if (a.anc) DIE("精確版只支援一條鏈");  // 原版仍要跑：它決定分段數並回報串流進度
  if (!g_part) { CK(cudaMalloc(&g_part, (size_t)XTM * QD * 2)); CK(cudaMalloc(&g_sum, XTM * NH * 4)); std::vector<float> o(XTM * NH, 1.f); CK(cudaMemcpy(g_sum, o.data(), o.size() * 4, cudaMemcpyHostToDevice)); }
  const XKV x = xkv(a.kv.base); x_attn<<<a.T * NH, 256, (HD + 4096) * 4, s>>>(g_y, g_np, x.k, x.v, a.L, a.window, g_rope, g_part, a.window ? g_qs : g_qg); CK(cudaGetLastError());
}
extern "C" void CAT(__wrap_, ATTNOUT)(const AttnArgs& a, const uint16_t* gate, uint8_t* A, float* ags, int MB, cudaStream_t s) {
  if (!g_exact) { CAT(__real_, ATTNOUT)(a, gate, A, ags, MB, s); return; } AttnArgs b = a; b.part = g_part; b.sum = g_sum; b.splits = 1; b.pst = a.T; CAT(__real_, ATTNOUT)(b, nullptr, A, ags, MB, s);
}
