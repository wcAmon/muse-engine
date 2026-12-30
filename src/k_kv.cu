// 位置編碼、query 準備與 KV 寫入、KV 搬移
#include "model.h"
#include "mma.h"
#include "kutil.h"
#include <algorithm>
#define UR _Pragma("unroll")

__global__ void k_rope(const int* depth, int64_t L, int T, float2* cs) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= T * 64) return; const int t = id >> 6, d = id & 63;
  const float inv = 1.0f / powf(ROPE_THETA, (float)(2 * d) / HD); const double ang = (double)(L + depth[t]) * inv; float s, c; sincosf((float)fmod(ang, 6.283185307179586), &s, &c); cs[id] = make_float2(c, s);
}
// 一個 CTA 一個 token，256 個執行緒。每個執行緒負責 query 與 gate 各 16 維，前 32 個另外負責 K、V
template <int NP, int WIN> __global__ void k_qprep(const uint16_t* y, KVRef kv, int64_t L, const float2* rope, uint8_t* qp, uint16_t* gate) {
  const int t = blockIdx.x, id = threadIdx.x, b = id & 7, h = id >> 3; const uint16_t* Y = y + (size_t)t * QKVG; const size_t st = (size_t)PTS * QKVG; const float2* R = rope + t * 64;
  float q[16], g[16]; ld16s<NP>(q, Y + id * 16, st); ld16s<NP>(g, Y + QD + 2 * KD + id * 16, st);
  { const float n = rsqrtf(sum8(sq(q)) * (1.f / HD) + RMS_EPS) * (WIN ? QK_SCALE : K8_GAIN); EACH q[i] *= n; if (WIN) rot16(q, R, b);
    const int i = h & 15; uint8_t* P = qp + (size_t)(t * NKV + (h >> 4)) * QPB;  // i：在 16 列裡的第幾列
    UR for (int l = 0; l < 4; l++) { const int ln = (i & 7) * 4 + l;
      if constexpr (WIN) UR for (int e = 0; e < 2; e++) *(uint32_t*)(P + (b >> 1) * 1024 + ln * 32 + (b & 1) * 16 + ((i >> 3) + 2 * e) * 4) = pack_f16x2(q[8 * e + 2 * l], q[8 * e + 2 * l + 1]);
      else *(uint32_t*)(P + (b >> 2) * 1024 + ln * 32 + ((b >> 1) & 1) * 16 + ((i >> 3) + 2 * (b & 1)) * 4) = f32x2_to_e4m3x2(q[4 * l], q[4 * l + 1]) | (f32x2_to_e4m3x2(q[4 * l + 2], q[4 * l + 3]) << 16); } }
  EACH g[i] = rcp_a(1.f + __expf(-g[i])); st16f(gate + (size_t)t * QD + id * 16, g);
  if (id >= 32) return;
  const bool val = id >= 16; const int kh = (id >> 3) & 1, s = (L + t) & 63; float x[16]; ld16s<NP>(x, Y + QD + (val ? KD : 0) + (id & 15) * 16, st); uint8_t* B = kv_block(kv, L + t, kh);
  const float n = rsqrtf(sum8(sq(x)) * (1.f / HD) + RMS_EPS); if (!val) EACH x[i] *= n;
  if (WIN) { float r[16]; EACH r[i] = x[i]; rot16(r, R, b); if (!val) EACH x[i] = r[i];
    if (!val) UR for (int i = 0; i < 16; i += 2) *(uint32_t*)(B + k16_off(s, b * 16 + i)) = pack_f16x2(x[i], x[i + 1]);
    else EACH *(uint16_t*)(B + v16_off(s, b * 16 + i)) = pack_bf16x2(x[i], 0.f) & 0xffff; }
  else if (!val) UR for (int i = 0; i < 16; i += 4) *(uint32_t*)(B + k8_off(s, b * 16 + i)) = f32x2_to_e4m3x2(x[i] * K8_GAIN, x[i + 1] * K8_GAIN) | (f32x2_to_e4m3x2(x[i + 2] * K8_GAIN, x[i + 3] * K8_GAIN) << 16);
  else EACH *(B + v8_off(s, b * 16 + i)) = f32x2_to_e4m3x2(x[i] * V8_GAIN, 0.f) & 0xff;
}

// 接受的樹節點搬到連續位置。來源索引遞增且不小於目的索引，同一執行緒依序處理就不會互相覆蓋
struct MoveArgs { KVRef kv[NL]; int64_t L; int n; uint8_t src[128]; };
__global__ void k_kv_move(__grid_constant__ const MoveArgs a) {
  const KVRef& kv = a.kv[blockIdx.x >> 1]; const int h = blockIdx.x & 1, d = threadIdx.x;
  for (int j = 0; j < a.n; j++) { const int i = a.src[j]; if (i == j) continue; const int64_t S = a.L + i, D = a.L + j; const uint8_t* A = kv_block(kv, S, h); uint8_t* B = kv_block(kv, D, h); const int s = S & 63, t = D & 63;
    if (kv.kvb == KVB16) { *(uint16_t*)(B + k16_off(t, d)) = *(const uint16_t*)(A + k16_off(s, d)); *(uint16_t*)(B + v16_off(t, d)) = *(const uint16_t*)(A + v16_off(s, d)); } else { B[k8_off(t, d)] = A[k8_off(s, d)]; B[v8_off(t, d)] = A[v8_off(s, d)]; } }
}
void op_rope(const int* depth, int64_t L, int T, float2* cs, cudaStream_t s) { k_rope<<<(T * 64 + 255) / 256, 256, 0, s>>>(depth, L, T, cs); CK(cudaGetLastError()); }
void op_qprep(const uint16_t* y, int np, const KVRef& kv, int64_t L, int T, const float2* rope, uint8_t* qp, uint16_t* gate, cudaStream_t s) {
  if ((kv.blocks != 0) != (kv.kvb == KVB16) || (np != 1 && np != NP_QKVG)) DIE("參數不一致");
#define GO(N, W) k_qprep<N, W><<<T, 256, 0, s>>>(y, kv, L, rope, qp, gate)
  if (np == 1) { if (kv.blocks) GO(1, 1); else GO(1, 0); } else { if (kv.blocks) GO(NP_QKVG, 1); else GO(NP_QKVG, 0); }
#undef GO
  CK(cudaGetLastError());
}
void op_kv_move(const TextKV& kv, int64_t L, const int* src, int n, cudaStream_t s) { MoveArgs a; for (int l = 0; l < NL; l++) a.kv[l] = kv.layer[l]; a.L = L; a.n = n; for (int i = 0; i < n; i++) a.src[i] = (uint8_t)src[i]; k_kv_move<<<NL * 2, 128, 0, s>>>(a); CK(cudaGetLastError()); }
