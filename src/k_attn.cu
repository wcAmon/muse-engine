// 目標模型的注意力。全域層（每 4 層一層，要看整段 context）的 KV 為 E4M3，長 context 時大部分計算都在這裡，所以主迴圈以 tensor core 滿載為目標；
// 滑動視窗層只看 2048 個 key，精度比速度重要，KV 為 16 位元。
// 一個 warp = 一個 token x 一個 KV head 底下的 16 個 query head；同一個 CTA 的 8 個 warp 是不同 token、相同的 KV 區段，KV 透過 L1 共用。
// context 切成幾段，每段一個 CTA，各自輸出加權平均與權重總和；下一個 kernel（k_attn_out）再合併，所以 CTA 之間不必同步。
#include "ops.h"
#include "mma.h"
#include "kutil.h"
#include <algorithm>
#define UR _Pragma("unroll")
#ifndef AT_AH
#define AT_AH 6   // 沒有背景預抓器時，提早幾塊（每塊 64 個 key，16 KB）把 KV 抓進 L2
#endif
#ifndef AT_DEM
#define AT_DEM 1  // 1：讀完的 KV 在 L2 降級，預抓的權重視窗才不會被擠掉
#endif
#ifndef AT_PD
#define AT_PD 2   // 全域層：提早幾個半塊（各 8 KB）抓進 L1
#endif
#ifndef AT_P16
#define AT_P16 2  // 滑動視窗層：提早幾塊（各 32 KB）抓進 L1
#endif

__device__ __forceinline__ float q_sum(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); return x + __shfl_xor_sync(0xffffffffu, x, 2); }
__device__ __forceinline__ float q_max(float x) { x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1)); return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2)); }
__device__ __forceinline__ float ex2_a(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

// 這一段的結果：平均值 f16、權重總和 f32。quad 內轉置後每個 lane 一次寫 16 bytes 連續資料
__device__ __forceinline__ void put_part(const AttnArgs& a, const int t, const int h, const int sp, const int lane, const float (&O)[16][4], const float s0, const float s1, const float gain) {
  const int g = lane >> 2, tid = lane & 3; const size_t row = (size_t)sp * a.pst + t; const float S[2] = {s0, s1};
  UR for (int r = 0; r < 2; r++) { const int hd = h * 16 + g + 8 * r; const float inv = S[r] > 0.f ? rcp_a(S[r] * gain) : 0.f; uint16_t* P = a.part + row * QD + hd * HD; if (tid == 0) a.sum[row * NH + hd] = S[r];
    UR for (int d = 0; d < 16; d += 4) { uint32_t u[4]; UR for (int n = 0; n < 4; n++) u[n] = pack_f16x2(O[d + n][2 * r] * inv, O[d + n][2 * r + 1] * inv); quad_t4(u, tid); *(uint4*)(P + (d + tid) * 8) = make_uint4(u[0], u[1], u[2], u[3]); } }
}
// 所有 token 用同一組分段邊界，KV 才能在 SM 內共用
struct Span { int64_t b0, b1; };
__device__ __forceinline__ bool key_ok(const AttnArgs& a, int t, int64_t key, int64_t lo, int64_t pos) {
  if (key < lo) return false; if (!a.anc || key < a.L) return key <= pos; const int n = (int)(key - a.L); return n < a.T && ((a.anc[t * 4 + (n >> 5)] >> (n & 31)) & 1);
}
// ---------------------------------------------------------------- 全域層：E4M3，線性定址，沒有位置編碼
// 以 32 個 key 為一步：QK^T 時載入 V，PV 時載入下一步的 K；分母 Σp 也由 tensor core 計算（乘上全 1 的欄）。
// L2 命中也要約 1000 cycles，比一步還長，所以資料要先進 L1。prefetch.global.L1 沒有作用，必須用真正的載入：每個 lane 讀 4 bytes，就把整個 32-byte 扇區帶進 L1。
__device__ __forceinline__ void attn8_item(const AttnArgs& a, const int t, const int h, const int sp, const int tg, const int lane) {
  const int tid = lane & 3, pi = threadIdx.x; const int64_t pos = a.L + a.depth[t], end = a.anc ? a.L + a.T : pos + 1, nb0 = (a.L + a.T + 63) >> 6; const int b0 = (int)(nb0 * sp / a.splits), b1 = (int)min(nb0 * (sp + 1) / a.splits, (end + 63) >> 6);
  const uint8_t* const B0 = a.kv.base + h * a.kv.hs; const bool act = !a.prog && tg == 0 && pi * 128 < KVB8, dem = AT_DEM && tg == a.ntg - 1 && pi * 128 < KVB8, lead = a.prog && blockIdx.x == 0 && pi == 0;
  auto at = [&](int b) { return B0 + (size_t)b * KVB8; }; auto pf2 = [&](int b) { if (act && b < b1) prefetch_l2(at(b) + pi * 128); };
  UR for (int i = 0; i < AT_AH; i++) pf2(b0 + i);
  uint32_t qa[4][4]; UR for (int i = 0; i < 2; i++) { uint32_t r[8]; ld256<0, 0>(r, a.qp + (size_t)(t * NKV + h) * QPB + i * 1024 + lane * 32); UR for (int j = 0; j < 4; j++) { qa[2 * i][j] = r[j]; qa[2 * i + 1][j] = r[4 + j]; } }
  float O[16][4], S[4] = {0, 0, 0, 0}; UR for (int i = 0; i < 64; i++) O[i >> 2][i & 3] = 0.f;
  constexpr float scale = 0.088388347648f * 1.4426950408889634f * QK_SCALE / (K8_GAIN * K8_GAIN);  // 1/sqrt(128) * log2(e)
  uint32_t k[4][8], v[4][8], tq[8], t0 = 0, t1 = 0, ac = 0; UR for (int i = 0; i < 8; i++) tq[i] = 0;
  auto ld4 = [&](uint32_t (&x)[4][8], const uint8_t* p) { UR for (int j = 0; j < 4; j++) ld256<0, 0>(x[j], p + j * 1024); };
  auto demote = [&](int b) { if (dem && b >= b0) { asm volatile("" : : "r"(tq[0]), "r"(tq[1]), "r"(tq[2]), "r"(tq[3]), "r"(tq[4]), "r"(tq[5]), "r"(tq[6]), "r"(tq[7])); touch_ef(at(b) + pi * 128, tq); } };
  auto pf1 = [&](int i) { const int b = b0 + (i >> 1); if (b < b1) { ac ^= t0; t0 = t1; t1 = *(const uint32_t*)(at(b) + (i & 1) * 4096 + pi * 32 + (pi < 128 ? 0 : 4096)); } };
  // P 以遞增取得（不要每塊重算位址）：編譯器會因此把 V 的載入排得夠早，差別有 30%
  const uint8_t* P = at(b0) + lane * 32; if (b0 < b1) { pf1(0); pf1(1); ld4(k, P); }
  for (int b = b0; b < b1; b++) {
    pf2(b + AT_AH); if (lead) st_rlx(a.prog, a.v + (uint64_t)(b - b0) * 4 * a.splits * FCH); const uint8_t* PN = P + KVB8; const int64_t base = (int64_t)b << 6; const bool full = base + 63 < (a.anc ? a.L : pos + 1), more = b + 1 < b1;
    UR for (int q = 0; q < 2; q++) {
      pf1((b - b0) * 2 + q + AT_PD); ld4(v, P + 8192 + q * 4096); float c[4][4]; UR for (int i = 0; i < 16; i++) c[i >> 2][i & 3] = 0.f;
      UR for (int s = 0; s < 4; s++) UR for (int j = 0; j < 4; j++) mma_fp8(c[j], qa[s][0], qa[s][1], qa[s][2], qa[s][3], k[j][2 * s], k[j][2 * s + 1]);
      if (q == 0) ld4(k, P + 4096); else if (more) ld4(k, PN);
      if (!full) UR for (int j = 0; j < 4; j++) UR for (int i = 0; i < 2; i++) if (!key_ok(a, t, base + q * 32 + j * 8 + 2 * tid + i, 0, pos)) c[j][i] = c[j][i + 2] = -INFINITY;
      // 每列取最大分數決定 2 的次方 scale，機率以 E4M3 表示（最大值落在 (128, 256]）
      uint32_t pa[4], sa = 0;
      UR for (int r = 0; r < 2; r++) { float mx = -200.f / scale; UR for (int j = 0; j < 4; j++) mx = fmaxf(mx, fmaxf(c[j][2 * r], c[j][2 * r + 1])); const float E = ceilf(q_max(mx) * scale) - 8.f; uint32_t p[4];
        UR for (int j = 0; j < 4; j++) p[j] = f16x2_to_e4m3x2(ex2_f16x2(pack_f16x2(c[j][2 * r] * scale - E, c[j][2 * r + 1] * scale - E)));
        pa[r] = p[0] | (p[1] << 16); pa[r + 2] = p[2] | (p[3] << 16); if (tid == r) sa = (uint32_t)((int)E + 127) & 0xff; }
      UR for (int n = 0; n < 4; n++) UR for (int d = 0; d < 4; d++) mma_mxfp8<0, 0, 0, 0>(O[4 * d + n], pa[0], pa[1], pa[2], pa[3], v[d][2 * n], v[d][2 * n + 1], sa, 127u);
      mma_mxfp8<0, 0, 0, 0>(S, pa[0], pa[1], pa[2], pa[3], 0x38383838u, 0x38383838u, sa, 127u);  // 分母用量化後的機率，權重總和才會剛好是 1
    }
    demote(b - 2); P = PN;  // 晚 2 塊，等其他 token 組讀完
  }
  demote(b1 - 2); demote(b1 - 1); asm volatile("" : : "r"(ac ^ t0 ^ t1));
  put_part(a, t, h, sp, lane, O, S[0], S[2], V8_GAIN);
}
// ---------------------------------------------------------------- 滑動視窗層：K 為 f16（已旋轉），V 與機率為 bf16，環狀定址
// Q、K 都做過 RMS 正規化，分數必在 ±43.8 內，2^(分數·log2 e) 不會溢位，所以直接累加 Σp·V 與 Σp。分母用捨入成 bf16 之後的機率，權重總和才會剛好是 1。
__device__ __forceinline__ void attn16_item(const AttnArgs& a, const int t, const int h, const int sp, const int lane) {
  const int tid = lane & 3; const int64_t pos = a.L + a.depth[t], lo = max((int64_t)0, pos - a.window + 1), end = a.anc ? a.L + a.T : pos + 1;
  const int64_t bs = max((int64_t)0, a.L - a.window + 1) >> 6, nb0 = ((a.L + a.T + 63) >> 6) - bs, b0 = max(bs + nb0 * sp / a.splits, lo >> 6), b1 = min(bs + nb0 * (sp + 1) / a.splits, (end + 63) >> 6);
  uint32_t qa[8][4]; UR for (int i = 0; i < 4; i++) { uint32_t r[8]; ld256<0, 0>(r, a.qp + (size_t)(t * NKV + h) * QPB + i * 1024 + lane * 32); UR for (int j = 0; j < 4; j++) { qa[2 * i][j] = r[j]; qa[2 * i + 1][j] = r[4 + j]; } }
  float O[16][4], S[2] = {0, 0}; UR for (int i = 0; i < 64; i++) O[i >> 2][i & 3] = 0.f;
  constexpr float scale = 0.088388347648f * 1.4426950408889634f;  // 1/sqrt(128) * log2(e)
  auto pf = [&](int64_t b) { if (b < b1) { const uint8_t* p = kv_block(a.kv, b << 6, h) + threadIdx.x * 32; UR for (int i = 0; i < KVB16 / 8192; i++) prefetch_l1v(p + i * 8192); } }; for (int i = 0; i < AT_P16; i++) pf(b0 + i);  // 整個 CTA 分工，每個執行緒每塊 4 個扇區
  // 兩組緩衝輪流：做這一批（4 筆 1024B、16 個 mma）時先載入下一批，載入延遲就不會讓 tensor core 空等。每塊 8 批：K 4 批、V 4 批
  uint32_t x[2][4][8]; const uint8_t* B = kv_block(a.kv, b0 << 6, h) + lane * 32;
  auto lk = [&](int n, const uint8_t* P, int q, int hf) { UR for (int j = 0; j < 4; j++) ld256<0, 0>(x[n][j], P + (q * 4 + j) * 2048 + hf * 1024); }; auto lv = [&](int n, int r) { UR for (int j = 0; j < 4; j++) ld256<0, 0>(x[n][j], B + 16384 + (r * 4 + j) * 1024); };
  if (b0 < b1) lk(0, B, 0, 0);
  for (int64_t b = b0; b < b1; b++) {
    pf(b + AT_P16); const uint8_t* BN = kv_block(a.kv, (b + 1) << 6, h) + lane * 32; const int64_t base = b << 6; const bool full = base >= lo && base + 63 < (a.anc ? a.L : pos + 1), more = b + 1 < b1; uint32_t p[4][4];
    UR for (int q = 0; q < 2; q++) { float c[4][4]; UR for (int i = 0; i < 16; i++) c[i >> 2][i & 3] = 0.f;  // 每次 32 個 key
      lk(1, B, q, 1); UR for (int n = 0; n < 4; n++) UR for (int j = 0; j < 4; j++) mma_f16(c[j], qa[n][0], qa[n][1], qa[n][2], qa[n][3], x[0][j][2 * n], x[0][j][2 * n + 1]);
      if (q == 0) lk(0, B, 1, 0); else lv(0, 0); UR for (int n = 0; n < 4; n++) UR for (int j = 0; j < 4; j++) mma_f16(c[j], qa[4 + n][0], qa[4 + n][1], qa[4 + n][2], qa[4 + n][3], x[1][j][2 * n], x[1][j][2 * n + 1]);
      if (!full) UR for (int j = 0; j < 4; j++) UR for (int i = 0; i < 2; i++) if (!key_ok(a, t, base + q * 32 + j * 8 + 2 * tid + i, lo, pos)) c[j][i] = c[j][i + 2] = -INFINITY;
      UR for (int j = 0; j < 4; j++) { const uint32_t p0 = pack_bf16x2(ex2_a(c[j][0] * scale), ex2_a(c[j][1] * scale)), p1 = pack_bf16x2(ex2_a(c[j][2] * scale), ex2_a(c[j][3] * scale));
        S[0] += bf16_to_f32(p0 & 0xffff) + bf16_to_f32(p0 >> 16); S[1] += bf16_to_f32(p1 & 0xffff) + bf16_to_f32(p1 >> 16); p[q * 2 + (j >> 1)][(j & 1) * 2] = p0; p[q * 2 + (j >> 1)][(j & 1) * 2 + 1] = p1; }
    }
    UR for (int r = 0; r < 4; r++) { if (r < 3) lv((r + 1) & 1, r + 1); else if (more) lk(0, BN, 0, 0);
      UR for (int n = 0; n < 4; n++) UR for (int d = 0; d < 4; d++) mma_bf16(O[4 * r + d], p[n][0], p[n][1], p[n][2], p[n][3], x[r & 1][d][2 * n], x[r & 1][d][2 * n + 1]); }
    B = BN;
  }
  put_part(a, t, h, sp, lane, O, q_sum(S[0]), q_sum(S[1]), 1.f);
}
template <int WIN> __global__ __maxnreg__(232) void k_attn(__grid_constant__ const AttnArgs a) {
  for (int i = blockIdx.x; i < a.splits * 2 * a.ntg; i += gridDim.x) {  // 順序：分段 > head > token 組
    const int sp = i / (2 * a.ntg), h = (i / a.ntg) & 1, tg = i % a.ntg, t = tg * 8 + (threadIdx.x >> 5); if (t < a.T) { if constexpr (WIN) attn16_item(a, t, h, sp, threadIdx.x & 31); else attn8_item(a, t, h, sp, tg, threadIdx.x & 31); } }
}
// 合併各段、乘上 sigmoid(gate)、量化成 o_proj 的輸入。一個 CTA 一個 token；NU：一次送出幾段的載入
template <int NU> __global__ void k_attn_out(__grid_constant__ const AttnArgs a, const uint16_t* gate, uint8_t* A, float* ags, int MB) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16, hd = d0 / HD; float x[16], g[16], z = 0; EACH { x[i] = 0.f; g[i] = 1.f; } if (gate) ld16f(g, gate + (size_t)t * QD + d0);
  for (int s = 0; s < a.splits; s += NU) { uint32_t r[NU][8]; float w[NU];
    UR for (int j = 0; j < NU; j++) { const size_t row = (size_t)min(s + j, a.splits - 1) * a.pst + t; ld256<0, 0>(r[j], a.part + row * QD + d0); w[j] = a.sum[row * NH + hd]; }
    UR for (int j = 0; j < NU; j++) { const float u = s + j < a.splits ? w[j] : 0.f; z += u; UR for (int i = 0; i < 8; i++) { x[2 * i] += f16lo(r[j][i]) * u; x[2 * i + 1] += f16hi(r[j][i]) * u; } } }
  const float n = rcp_a(z); EACH x[i] *= n * g[i];
  const float mx = fmaxf(cta_reduce<8>(amax(x), sh, true), 1e-12f); put_a4<ND16>(A, t, d0, x, 2688.f * rcp_a(mx), MB, QD); if (threadIdx.x == 0) ags[t] = mx * (1.f / 2688.f);
}
// 分段數：讓工作盡量填滿整數輪的 188 個 SM；每個工作另有約 C0 塊的固定成本。有背景預抓器時全域層只跑一輪，KV 的消耗順序才可預測
int attn_splits(int64_t L, int T, int window, bool one_round) {
  static const char* e = getenv("ATTN_SPLITS"); if (e) return atoi(e);
  const int64_t tot = L + T, span = window ? std::min<int64_t>(tot, window + T) : tot, one = window ? std::min<int64_t>(tot, window + 8) : tot;  // span：所有 token 合起來的範圍；one：一個 token 組看得到的範圍
  const int per = 2 * ((T + 7) / 8), lim = std::min(MAXSPLIT, PROWS / std::max(PTS, T)); const double nb = (double)((span + 63) / 64), n1 = (double)((one + 63) / 64), C0 = window ? 0.8 : 1.6; double best = 1e30; int r = 1;
  if (one_round && per <= NSM) return (int)std::max(1., std::min({(double)(NSM / per), (double)lim, nb}));
  for (int n = 1; n <= lim; n++) { const double c = ((n * per + NSM - 1) / NSM) * (std::min(std::ceil(nb / n), n1) + C0) + n * 0.05; if (c < best * 0.995) { best = c; r = n; } } return r;
}
void op_attn(AttnArgs& a, cudaStream_t s) {
  const bool w16 = a.kv.kvb == KVB16; if (w16 != (a.window != 0) || w16 != (a.kv.blocks != 0)) DIE("注意力參數不一致");
  a.ntg = (a.T + 7) / 8; a.pst = std::max(PTS, a.T); a.splits = attn_splits(a.L, a.T, a.window, a.prog != nullptr); const int n = std::min(NSM, a.splits * 2 * a.ntg); if (a.splits * a.pst > PROWS) DIE("分段過多");
  if (w16) k_attn<1><<<n, 256, 0, s>>>(a); else k_attn<0><<<n, 256, 0, s>>>(a); CK(cudaGetLastError());
}
void op_attn_out(const AttnArgs& a, const uint16_t* gate, uint8_t* A, float* ags, int MB, cudaStream_t s) {
  if (a.splits == 1) k_attn_out<1><<<a.T, 256, 32, s>>>(a, gate, A, ags, MB); else if (a.splits <= 4) k_attn_out<4><<<a.T, 256, 32, s>>>(a, gate, A, ags, MB); else k_attn_out<8><<<a.T, 256, 32, s>>>(a, gate, A, ags, MB); CK(cudaGetLastError());
}
