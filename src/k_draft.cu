// DFlash-2 drafter 專用 kernel：分組卷積、非因果注意力、候選配對計分
#include "ops.h"
#include "mma.h"
#include "kutil.h"
#include "draft.h"
#include <algorithm>
#define UR _Pragma("unroll")

// bf16 矩陣 -> 兩個 NVFP4 矩陣之和（第二個是第一個的殘差），列數變兩倍
__global__ void k_quant(const uint16_t* W, int rows, int cols, float gs, uint8_t* raw, uint8_t* rs) {
  const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)rows * (cols / 16); if (id >= n) return; const int row = id / (cols / 16), g = id % (cols / 16); float x[16]; ld16bf(x, W + (size_t)row * cols + g * 16);
  UR for (int d = 0; d < 2; d++) { const uint32_t sb = f32_to_ue4m3(amax(x) / (6.f * gs)); const float s = ue4m3_to_f32(sb) * gs, f = 1.f / s; const size_t r = row + (size_t)d * rows; rs[r * (cols / 16) + g] = sb;
    UR for (int i = 0; i < 16; i += 2) { const uint32_t q = f32x2_to_fp4x2(x[i] * f, x[i + 1] * f), u = fp4x2_to_f16x2(q); raw[r * (cols / 2) + g * 8 + i / 2] = q; x[i] -= f16lo(u) * s; x[i + 1] -= f16hi(u) * s; } }
}
// 每 16 個通道一組：係數 = 固定底 + 由輸入投影出的增量；tap 1 取 block 內前一個位置。C 每列有兩份（權重拆成兩個 NVFP4），相加才是增量
template <int NP> __device__ __forceinline__ void conv16(float (&y)[16], const uint16_t* X, const uint16_t* base, float k0, float k1, int t, int d0) {
  float x[16], b[16]; ld16s<NP>(x, X + (size_t)t * DM + d0, (size_t)PTS * DM); ld16bf(b, base + d0); EACH y[i] = (b[i] + k0) * x[i];
  if (t > 0) { ld16s<NP>(x, X + (size_t)(t - 1) * DM + d0, (size_t)PTS * DM); ld16bf(b, base + DM + d0); EACH y[i] += (b[i] + k1) * x[i]; }
}
__device__ __forceinline__ void emit(const float (&x)[16], uint8_t* A, float* ags, int t, int d0, int MB, float* sh) {
  float y[16]; EACH y[i] = x[i]; const float mx = fmaxf(cta_reduce<13>(amax(y), sh, true), 1e-12f); put_a4<ND16>(A, t, d0, y, 2688.f / mx, MB, DM); if (threadIdx.x == 0) ags[t] = mx / 2688.f;
}
// embedding（不正規化）-> h；norm -> xn 與 digit
__global__ void k_d_start(const uint8_t* E, const uint8_t* ES, float wgs, int anchor, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16, id = t ? MASK_TOK : anchor; float x[16], wn[16]; const float sc = ue4m3_to_f32(ES[(size_t)id * (DM / 16) + threadIdx.x]) * wgs; const uint8_t* P = E + (size_t)id * (DM / 2) + threadIdx.x * 8;
  UR for (int i = 0; i < 8; i++) { const uint32_t u = fp4x2_to_f16x2(P[i]); x[2 * i] = f16lo(u) * sc; x[2 * i + 1] = f16hi(u) * sc; }
  st16f(h + (size_t)t * DM + d0, x); ld16bf(wn, w + d0); const float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + RMS_EPS); EACH x[i] *= n * wn[i]; st16f(xn + (size_t)t * DM + d0, x); emit(x, A, ags, t, d0, 32, sh);
}
// 係數先合併（K 方向的部分和、兩個 NVFP4）到 shared memory：前半給這次輸入側的卷積，後半存起來給之後的輸出側
__global__ void k_d_conv0(const uint16_t* xn, const uint16_t* base, const uint16_t* C, float* c1, uint8_t* A, float* ags) {
  SH; __shared__ float cf[CONV_ROWS]; const int t = blockIdx.x, g = threadIdx.x, d0 = g * 16;
  if (g < CONV_ROWS / 16) { float x[16], y[16]; const uint16_t* P = C + (size_t)t * 2 * CONV_ROWS + d0; constexpr size_t st = (size_t)PTS * 2 * CONV_ROWS; ld16s<NP_KP>(x, P, st); ld16s<NP_KP>(y, P + CONV_ROWS, st); EACH cf[d0 + i] = x[i] + y[i]; } __syncthreads();
  c1[(size_t)t * 2 * CONV_G + g] = cf[2 * CONV_G + g]; c1[(size_t)t * 2 * CONV_G + CONV_G + g] = cf[3 * CONV_G + g];
  float y[16]; conv16<1>(y, xn, base, cf[g], cf[CONV_G + g], t, d0); emit(y, A, ags, t, d0, 32, sh);
}
// h += conv(o)；下一段的 norm -> xn 與 digit
__global__ void k_d_conv1(const uint16_t* o, const uint16_t* base, const float* c1, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags) {
  static_assert(NP_O == NP_DN, "o 與 down 的部分和份數必須相同"); SH; const int t = blockIdx.x, g = threadIdx.x, d0 = g * 16; float y[16], x[16], wn[16]; const float* c = c1 + (size_t)t * 2 * CONV_G + g;
  conv16<NP_O>(y, o, base + 2 * DM, c[0], c[CONV_G], t, d0); uint16_t* H = h + (size_t)t * DM + d0; ld16f(x, H); EACH x[i] += y[i]; st16f(H, x);
  ld16bf(wn, w + d0); const float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + RMS_EPS); EACH x[i] *= n * wn[i]; st16f(xn + (size_t)t * DM + d0, x); emit(x, A, ags, t, d0, 32, sh);
}
// q|k|v 的部分和 -> query（運算元排列，每 4 個 token x 4 個 query head 一塊）與 context KV。正規化、乘權重、旋轉
template <int NP, bool QRY> __global__ void k_d_qprep(const uint16_t* y, KVRef kv, int64_t P0, const float2* rope, const uint16_t* wq, const uint16_t* wk, uint8_t* qp) {
  const int t = blockIdx.x, id = threadIdx.x + (QRY ? 0 : QD / 16), b = id & 7, sec = id < QD / 16 ? 0 : id < (QD + DKV * HD) / 16 ? 1 : 2; float x[16], w[16]; ld16s<NP>(x, y + (size_t)t * DQKV + id * 16, (size_t)PTS * DQKV);
  const float n = rsqrtf(sum8(sq(x)) * (1.f / HD) + RMS_EPS); float r[16]; ld16bf(w, (sec ? wk : wq) + b * 16); EACH r[i] = x[i] * n * w[i]; rot16(r, rope + t * 64, b);
  if (sec == 0) { const int qh = id >> 3, i = (t & 3) * 4 + (qh & 3); uint8_t* P = qp + (size_t)((t >> 2) * DKV + (qh >> 2)) * QPB;
    UR for (int l = 0; l < 4; l++) UR for (int e = 0; e < 2; e++) *(uint32_t*)(P + (b >> 1) * 1024 + ((i & 7) * 4 + l) * 32 + (b & 1) * 16 + ((i >> 3) + 2 * e) * 4) = pack_f16x2(r[8 * e + 2 * l], r[8 * e + 2 * l + 1]); return; }
  const int h = ((id - QD / 16) >> 3) & (DKV - 1), s = (P0 + t) & 63; uint8_t* B = kv_block(kv, P0 + t, h);
  if (sec == 1) UR for (int i = 0; i < 16; i += 2) *(uint32_t*)(B + k16_off(s, b * 16 + i)) = pack_f16x2(r[i], r[i + 1]); else EACH *(uint16_t*)(B + v16_off(s, b * 16 + i)) = pack_bf16x2(x[i], 0.f) & 0xffff;
}
// 一個 warp = 4 個 token x 一個 KV head 底下的 4 個 query head；block 內不分因果，所有列看到同一段 [lo, end)
__global__ __maxnreg__(232) void k_d_attn(__grid_constant__ const DAttnArgs a) {
  const int h = blockIdx.x % DKV, sp = blockIdx.x / DKV, tg = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3; const int64_t end = a.P + DBLOCK, lo = a.lo, bs0 = lo >> 6, nb = ((end + 63) >> 6) - bs0, b0 = bs0 + nb * sp / a.splits, b1 = bs0 + nb * (sp + 1) / a.splits;
  uint32_t qa[8][4]; UR for (int i = 0; i < 4; i++) { uint32_t r[8]; ld256<0, 0>(r, a.qp + (size_t)(tg * DKV + h) * QPB + i * 1024 + lane * 32); UR for (int j = 0; j < 4; j++) { qa[2 * i][j] = r[j]; qa[2 * i + 1][j] = r[4 + j]; } }
  float O[16][4], S[2] = {0, 0}; UR for (int d = 0; d < 16; d++) UR for (int i = 0; i < 4; i++) O[d][i] = 0.f;
  for (int64_t b = b0; b < b1; b++) {
    const uint8_t* B = kv_block(a.kv, b << 6, h) + lane * 32; const int64_t base = b << 6; const bool full = base >= lo && base + 64 <= end; uint32_t p[4][4];
    UR for (int j = 0; j < 8; j++) { float c[4] = {0, 0, 0, 0}; uint32_t k[8];
      UR for (int hf = 0; hf < 2; hf++) { ld256<0, 0>(k, B + j * 2048 + hf * 1024); UR for (int s = 0; s < 4; s++) mma_f16(c, qa[hf * 4 + s][0], qa[hf * 4 + s][1], qa[hf * 4 + s][2], qa[hf * 4 + s][3], k[2 * s], k[2 * s + 1]); }
      float e[4]; UR for (int i = 0; i < 4; i++) e[i] = exp2f(c[i] * (0.088388347648f * 1.4426950408889634f));
      if (!full) UR for (int i = 0; i < 2; i++) { const int64_t key = base + j * 8 + 2 * tid + i; if (key < lo || key >= end) e[i] = e[i + 2] = 0.f; }
      const uint32_t p0 = pack_bf16x2(e[0], e[1]), p1 = pack_bf16x2(e[2], e[3]); S[0] += bf16_to_f32(p0 & 0xffff) + bf16_to_f32(p0 >> 16); S[1] += bf16_to_f32(p1 & 0xffff) + bf16_to_f32(p1 >> 16); p[j >> 1][(j & 1) * 2] = p0; p[j >> 1][(j & 1) * 2 + 1] = p1; }
    UR for (int d = 0; d < 16; d++) { uint32_t v[8]; ld256<0, 0>(v, B + 16384 + d * 1024); UR for (int s = 0; s < 4; s++) mma_bf16(O[d], p[s][0], p[s][1], p[s][2], p[s][3], v[2 * s], v[2 * s + 1]); }
  }
  UR for (int r = 0; r < 2; r++) { S[r] += __shfl_xor_sync(0xffffffffu, S[r], 1); S[r] += __shfl_xor_sync(0xffffffffu, S[r], 2); const float inv = S[r] > 0.f ? rcp_a(S[r]) : 0.f;
    const int i = g + 8 * r, qh = h * 4 + (i & 3); const size_t row = (size_t)sp * DBLOCK + tg * 4 + (i >> 2); if (tid == 0) a.sum[row * NH + qh] = S[r]; uint16_t* o = a.part + row * QD + qh * HD;
    UR for (int d = 0; d < 16; d += 4) { uint32_t u[4]; UR for (int n = 0; n < 4; n++) u[n] = pack_f16x2(O[d + n][2 * r] * inv, O[d + n][2 * r + 1] * inv); quad_t4(u, tid); *(uint4*)(o + (d + tid) * 8) = make_uint4(u[0], u[1], u[2], u[3]); } }
}
// score[t][p][c] = unary[t][c] + Σ_r pred[p][r]·hid[t][r]·succ[c][r]；t=0 對應 block 的第 1 個位置，其前一個 token 是 anchor
__global__ void k_d_edges(const int* idx, const float* val, const uint16_t* hid, const uint16_t* pred, const uint16_t* succ, int anchor, float* score, int* cand) {
  __shared__ float hs[DRANK]; const int t = blockIdx.x, th = threadIdx.x, p = th >> 4, c = th & 15; const int pid = t ? idx[t * TOPN + p] : anchor, cid = idx[(t + 1) * TOPN + c]; const uint16_t *P = pred + (size_t)pid * DRANK, *S = succ + (size_t)cid * DRANK, *H = hid + (size_t)(t + 1) * 2 * DRANK; float a = 0;
  if (th < DRANK / 16) { float x[16], y[16]; ld16s<NP_HP>(x, H + th * 16, (size_t)PTS * 2 * DRANK); ld16s<NP_HP>(y, H + DRANK + th * 16, (size_t)PTS * 2 * DRANK); EACH hs[th * 16 + i] = x[i] + y[i]; } __syncthreads();
  for (int r = 0; r < DRANK; r += 16) { float u[16], v[16]; ld16bf(u, P + r); ld16bf(v, S + r); EACH a += u[i] * hs[r + i] * v[i]; }
  score[(t * 16 + p) * 16 + c] = val[(t + 1) * TOPN + c] + a; if (p == 0) cand[t * 16 + c] = cid;
}
#define T16 <<<DBLOCK, 416, 13 * 4, s>>>
void op_quant2(const uint16_t* W, int rows, int cols, float gs, uint8_t* raw, uint8_t* rs, cudaStream_t s) { const size_t n = (size_t)rows * (cols / 16); k_quant<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(W, rows, cols, gs, raw, rs); CK(cudaGetLastError()); }
void op_d_start(const uint8_t* E, const uint8_t* ES, float g, int anchor, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags, cudaStream_t s) { k_d_start T16(E, ES, g, anchor, h, w, xn, A, ags); CK(cudaGetLastError()); }
void op_d_conv0(const uint16_t* xn, const uint16_t* base, const uint16_t* C, float* c1, uint8_t* A, float* ags, cudaStream_t s) { k_d_conv0 T16(xn, base, C, c1, A, ags); CK(cudaGetLastError()); }
void op_d_conv1(const uint16_t* o, const uint16_t* base, const float* c1, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags, cudaStream_t s) { k_d_conv1 T16(o, base, c1, h, w, xn, A, ags); CK(cudaGetLastError()); }
void op_d_qprep(const uint16_t* y, int np, const KVRef& kv, int64_t P0, int T, const float2* rope, const uint16_t* wq, const uint16_t* wk, uint8_t* qp, cudaStream_t s) {
  if (qp) { if (np != NP_DQKV) DIE("部分和份數不符"); k_d_qprep<NP_DQKV, true><<<T, DQKV / 16, 0, s>>>(y, kv, P0, rope, wq, wk, qp); }
  else if (np == 1) k_d_qprep<1, false><<<T, 2 * DKV * HD / 16, 0, s>>>(y, kv, P0, rope, wq, wk, qp); else k_d_qprep<NP_DQKV, false><<<T, 2 * DKV * HD / 16, 0, s>>>(y, kv, P0, rope, wq, wk, qp);
  CK(cudaGetLastError());
}
void op_d_attn(DAttnArgs& a, uint8_t* A, float* ags, cudaStream_t s) {
  const int64_t end = a.P + DBLOCK, nb = ((end + 63) >> 6) - (a.lo >> 6); a.splits = (int)std::min<int64_t>(NSM / DKV, nb); k_d_attn<<<DKV * a.splits, 128, 0, s>>>(a); CK(cudaGetLastError());
  AttnArgs o{}; o.T = DBLOCK; o.part = a.part; o.sum = a.sum; o.splits = a.splits; o.pst = DBLOCK; op_attn_out(o, nullptr, A, ags, 32, s);
}
void op_d_edges(const int* idx, const float* val, const uint16_t* hid, const uint16_t* pred, const uint16_t* succ, int anchor, float* score, int* cand, cudaStream_t s) { k_d_edges<<<DBLOCK - 1, 256, 0, s>>>(idx, val, hid, pred, succ, anchor, score, cand); CK(cudaGetLastError()); }
