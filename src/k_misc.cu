// 權重重排、embedding、正規化、量化、背景預抓
#include "ops.h"
#include "mma.h"
#include "kutil.h"

// raw: [rows][cols/2] 每 byte 低 nibble 為偶數行；rs: [rows][cols/16] E4M3；rowmap[輸出列 - s0*32] = raw 列號
__global__ void k_pack(const uint8_t* raw, const uint8_t* rs, const int* rowmap, int cols, uint8_t* W, Geo geo, int s0, int strips) {
  const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int lane = id & 31, k64 = cols / 64; const size_t u = id >> 5; if (u >= (size_t)strips * k64) return;
  const int s = u / k64, k = u % k64, g = lane >> 2, tid = lane & 3; uint8_t* B = W + geo.cell((s0 + s) / SG, k) + (s0 + s) % SG * BLK;
  for (int tile = 0; tile < 4; tile++) { const size_t row = rowmap[s * 32 + tile * 8 + g]; const uint8_t* R = raw + row * (cols / 2) + k * 32; *(uint32_t*)(B + lane * 32 + tile * 8) = *(const uint32_t*)(R + tid * 4); *(uint32_t*)(B + lane * 32 + tile * 8 + 4) = *(const uint32_t*)(R + 16 + tid * 4); }
  *(uint32_t*)(B + 1024 + lane * 4) = *(const uint32_t*)(rs + (size_t)rowmap[s * 32 + tid * 8 + g] * (cols / 16) + k * 4);
}

// ---- 每個 CTA 一個 token、每個 thread 16 維 ----
// embedding -> 正規化 -> h；接著做第一層的輸入 norm
__global__ void k_embed(const uint8_t* E, const uint8_t* ES, float wgs, const int* tok, uint16_t* h, const uint16_t* w, uint8_t* A, float* ags, int MB, const uint16_t* mm) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16, id = tok[t]; float x[16]; uint16_t* H = h + (size_t)t * DM + d0;
  if (id < 0) ld16f(x, mm + (size_t)(-id - 1) * DM + d0);  // 負值 = 影像特徵列號
  else { const float sc = ue4m3_to_f32(ES[(size_t)id * (DM / 16) + threadIdx.x]) * wgs; const uint2 P = *(const uint2*)(E + (size_t)id * (DM / 2) + threadIdx.x * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) { const uint32_t u = fp4x2_to_f16x2(((i < 4 ? P.x : P.y) >> (8 * (i & 3))) & 0xff); x[2 * i] = f16lo(u) * sc; x[2 * i + 1] = f16hi(u) * sc; }
    const float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + RMS_EPS); EACH x[i] *= n; }
  st16f(H, x); norm_digits(x, w, 1, A, ags, t, d0, MB, sh);
}
template <int NP> __global__ void k_norm_in(const uint16_t* h, const uint16_t* w, int center, uint8_t* A, float* ags, int MB) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16; float x[16]; ld16s<NP>(x, h + (size_t)t * DM + d0, (size_t)PTS * DM); norm_digits(x, w, center, A, ags, t, d0, MB, sh);
}
// f16 [T][K] -> 3 digit。K 太大時一個執行緒處理多組；來源可由 nx 段（每段 KX 維）串接，src 可挑選列
struct DigitSrc { const uint16_t* X[DL]; int nx, KX; const int* src; };
template <int NW> __global__ void k_digits(DigitSrc a, uint8_t* A, float* ags, int MB) {
  SH; const int t = blockIdx.x, K = a.nx * a.KX, row = a.src ? a.src[t] : t; float x[16], mx = 0;
  auto ld = [&](int d0) { ld16f(x, a.X[d0 / a.KX] + (size_t)row * a.KX + d0 % a.KX); };
  for (int d0 = threadIdx.x * 16; d0 < K; d0 += blockDim.x * 16) { ld(d0); mx = fmaxf(mx, amax(x)); }
  mx = fmaxf(cta_reduce<NW>(mx, sh, true), 1e-12f);
  for (int d0 = threadIdx.x * 16; d0 < K; d0 += blockDim.x * 16) { ld(d0); put_a4<ND16>(A, t, d0, x, 2688.f / mx, MB, K); } if (threadIdx.x == 0) ags[t] = mx / 2688.f;
}
// 注意力之後：h += norm(o)；再做 MLP 前 norm 並量化成 NVFP4（逐 token 動態 global scale，與 QAT 訓練配方相同）
template <int NP> __global__ void k_post_attn(const uint16_t* o, uint16_t* h, const uint16_t* wpost, const uint16_t* wpre, uint8_t* A4, float* ags, int MB) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16; float x[16], y[16], w1[16], w2[16]; uint16_t* H = h + (size_t)t * DM + d0; ld16s<NP>(x, o + (size_t)t * DM + d0, (size_t)PTS * DM); ld16f(y, H); ld16bf(w1, wpost + d0); ld16bf(w2, wpre + d0);
  float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + POST_EPS); EACH y[i] += x[i] * n * (1.f + w1[i]); st16f(H, y);
  n = rsqrtf(cta_reduce<13>(sq(y), sh, false) / DM + RMS_EPS); EACH y[i] *= n * (1.f + w2[i]);
  const float mx = fmaxf(cta_reduce<13>(amax(y), sh, true), 1e-12f); put_a4<1>(A4, t, d0, y, 2688.f / mx, MB, DM); if (threadIdx.x == 0) ags[t] = mx / 2688.f;
}
// MLP 之後：h += norm(o)；存下 drafter 要的特徵；再做下一層的輸入 norm
template <int NP> __global__ void k_post_ffn(const uint16_t* o, uint16_t* h, const uint16_t* wpost, const uint16_t* wnext, int center, uint8_t* A, float* ags, uint16_t* aux, int MB) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16; float x[16], y[16], w1[16]; uint16_t* H = h + (size_t)t * DM + d0; ld16s<NP>(x, o + (size_t)t * DM + d0, (size_t)PTS * DM); ld16f(y, H); ld16bf(w1, wpost + d0);
  const float n = rsqrtf(cta_reduce<13>(sq(x), sh, false) / DM + POST_EPS); EACH y[i] += x[i] * n * (1.f + w1[i]); st16f(H, y); if (aux) st16f(aux + (size_t)t * DM + d0, y);
  norm_digits(y, wnext, center, A, ags, t, d0, MB, sh);
}

// ============ 背景預抓 ============
// 每個 CTA 一個執行緒，輪流認領 8 KB 的塊，依固定速率送出：DRAM 的佇列滿了以後硬體會直接丟掉 prefetch，所以不能一口氣全送。
// 節奏用 globaltimer 計（連續執行時會撞到功耗上限、時脈浮動，用 clock 計速會跟著變慢）；等待時休眠，不空轉耗電。
// 它和計算用的 kernel 同時住在同一批 SM 上，暫存器必須壓在 48 個以內，否則計算 kernel 會排不進那些 SM。
#ifndef FEED_AHEAD
#define FEED_AHEAD (6ull << 20)  // 被消耗端追上時，跳到它前面多遠（計算 kernel 自己的載入已經涵蓋了這一段）
#endif
#ifndef FEED_U
#define FEED_U 4
#endif
#define UR _Pragma("unroll")
struct FeedArgs { int nseg; float ns; uint64_t v0, v1, window; const uint64_t* prog; FeedSeg seg[480]; };
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ __maxnreg__(48) void k_feed(__grid_constant__ const FeedArgs a) {
  if (threadIdx.x) return;
  const uint64_t step = (uint64_t)FCH * gridDim.x; uint64_t off = a.v0 + (uint64_t)FCH * blockIdx.x, cons = ld_rlx(a.prog), pc[FEED_U], nv = 0; UR for (int u = 0; u < FEED_U; u++) pc[u] = cons; int si = -1, nb = 0, n = 0; const uint8_t* p = nullptr; size_t hs = 0;
  const float per = a.ns * gridDim.x; uint64_t base = gtime(); float due = a.ns * blockIdx.x;
  // 每輪送出一次進度載入、FEED_U 輪後才取用（展開，不可寫成搬移：搬移會等載入完成）。平常不會等；L2 很忙、延遲拉長時就會自然放慢，
  // 把 DRAM 讓給計算 kernel 自己的載入。實測比完全不等待的做法快 4%
  for (;;) _Pragma("unroll") for (int u = 0; u < FEED_U; u++) { if (off >= a.v1) return; cons = pc[u];
    if (off >= cons + a.window) {  // 領先夠多了：等消耗端前進
      for (const uint64_t t0 = gtime();;) { nsleep(100); const uint64_t c = ld_rlx(a.prog); if (off < c + a.window) { cons = c; break; } if (c != cons) { cons = c; continue; } if (gtime() - t0 > 25000000) return; }  // 25 ms 沒有進展就放棄，絕不卡死
      if (gtime() - base > (uint64_t)due) { base = gtime(); due = 0; }
    }
    if (off < cons + FEED_AHEAD && cons > a.v0) { off += (cons + FEED_AHEAD - off + step - 1) / step * step; if (off >= a.v1) return; }
    while (off >= nv) { si++; const FeedSeg& s = a.seg[si]; p = s.p - (s.n ? 0 : s.v); hs = s.hs; nb = s.nb; n = s.n; nv = si + 1 < a.nseg ? a.seg[si + 1].v : ~0ull; }
    while (gtime() - base < (uint64_t)due) nsleep(40);
    due += per; if (due > 1e5f) { base += (uint64_t)due; due -= (float)(uint64_t)due; } if (gtime() - base > (uint64_t)due + 2000) { base = gtime(); due = 0; }  // 落後太多就不要補送
    const uint8_t* q = p + off;
    if (n < 0) { const uint32_t c = (uint32_t)((off - a.seg[si].v) / FCH); q = p + (size_t)(c / nb) * hs + (size_t)(c % nb) * FCH; }
    else if (n) { const uint32_t c = (uint32_t)((off - a.seg[si].v) / FCH), r = c % (4 * n), sp = r >> 2, b = (uint32_t)((uint64_t)nb * sp / n) + c / (4 * n); q = b < (uint32_t)((uint64_t)nb * (sp + 1) / n) ? p + (size_t)b * KVB8 + ((r >> 1) & 1) * hs + (r & 1) * FCH : nullptr; }
    if (q) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" : : "l"(q) : "memory");
    off += step; pc[u] = ld_rlx(a.prog);
#ifdef FEED_DBG
    if (blockIdx.x == 0) st_rlx((uint64_t*)a.prog + 16, off);
#endif
  }
}
FeedCfg g_feed;
void op_feed(const FeedSeg* seg, int nseg, uint64_t v0, uint64_t v1, const uint64_t* prog, uint64_t window, cudaStream_t s) {
  // 矩陣乘法要用掉幾乎整個 L1 當 shared memory；常駐的預抓器若用預設切分，那些 SM 就排不進計算 kernel（實測晚 20 us 才開始）
  static const bool carve = [] { CK(cudaFuncSetAttribute(k_feed, cudaFuncAttributePreferredSharedMemoryCarveout, 100)); return true; }(); (void)carve;
  static FeedArgs a; if (nseg > 480) DIE("預抓清單太長（%d）", nseg); a.nseg = nseg; a.ns = FCH / g_feed.gbs; a.v0 = v0; a.v1 = v1; a.window = window; a.prog = prog; for (int i = 0; i < nseg; i++) a.seg[i] = seg[i];
  k_feed<<<g_feed.ctas, 32, 0, s>>>(a); CK(cudaGetLastError());
}
#define PER_TOK <<<T, 416, 13 * 4, s>>>
#define BY_NP(N, call1, callN) do { if (np == 1) call1; else if (np == N) callN; else DIE("部分和份數不符：%d", np); CK(cudaGetLastError()); } while (0)
void op_pack(const uint8_t* raw, const uint8_t* rs, const int* map, int cols, uint8_t* W, const Geo& g, int s0, int strips, cudaStream_t s) { const size_t th = (size_t)strips * (cols / 64) * 32; k_pack<<<(unsigned)((th + 255) / 256), 256, 0, s>>>(raw, rs, map, cols, W, g, s0, strips); CK(cudaGetLastError()); }
void op_embed(const uint8_t* E, const uint8_t* ES, float g, const int* tok, uint16_t* h, const uint16_t* w, uint8_t* A, float* ags, int T, int MB, const uint16_t* mm, cudaStream_t s) { k_embed PER_TOK(E, ES, g, tok, h, w, A, ags, MB, mm); CK(cudaGetLastError()); }
void op_norm_in(const uint16_t* h, int np, const uint16_t* w, int center, uint8_t* A, float* ags, int T, int MB, cudaStream_t s) { BY_NP(NP_DN, k_norm_in<1> PER_TOK(h, w, center, A, ags, MB), k_norm_in<NP_DN> PER_TOK(h, w, center, A, ags, MB)); }
void op_digits(const uint16_t* x, int K, uint8_t* A, float* ags, int T, int MB, cudaStream_t s) { const DigitSrc a{{x}, 1, K, nullptr}; if (K == QD) k_digits<8><<<T, 256, 32, s>>>(a, A, ags, MB); else if (K == DM) k_digits<13><<<T, 416, 52, s>>>(a, A, ags, MB); else k_digits<20><<<T, 640, 80, s>>>(a, A, ags, MB); CK(cudaGetLastError()); }
void op_digits_cat(const uint16_t* const* X, int nx, int KX, const int* src, uint8_t* A, float* ags, int T, int MB, cudaStream_t s) { DigitSrc a{{}, nx, KX, src}; for (int i = 0; i < nx; i++) a.X[i] = X[i]; k_digits<20><<<T, 640, 80, s>>>(a, A, ags, MB); CK(cudaGetLastError()); }
void op_post_attn(const uint16_t* o, int np, uint16_t* h, const uint16_t* wp, const uint16_t* wn, uint8_t* A4, float* ags, int T, int MB, cudaStream_t s) { BY_NP(NP_O, k_post_attn<1> PER_TOK(o, h, wp, wn, A4, ags, MB), k_post_attn<NP_O> PER_TOK(o, h, wp, wn, A4, ags, MB)); }
void op_post_ffn(const uint16_t* o, int np, uint16_t* h, const uint16_t* wp, const uint16_t* wn, int center, uint8_t* A, float* ags, uint16_t* aux, int T, int MB, cudaStream_t s) { BY_NP(NP_DN, k_post_ffn<1> PER_TOK(o, h, wp, wn, center, A, ags, aux, MB), k_post_ffn<NP_DN> PER_TOK(o, h, wp, wn, center, A, ags, aux, MB)); }
