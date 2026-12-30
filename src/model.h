// 目標模型：權重載入與單次前向
#pragma once
#include "ops.h"
#include "safetensors.h"
#include <vector>
#include <algorithm>

// ---- 權重串流 ----
// 每一步要從 DRAM 讀的東西照使用順序排成一條無限長的串流，v 是其中的位置。預抓清單（plan）與實際執行（use）各走一遍，順序必須相同。
struct Stream {
  uint64_t v = 0, fed = 0; uint64_t* prog = nullptr;   // v：目前執行到哪；fed：預抓器已經負責到哪；prog：GPU 上的進度
  bool on = false; std::vector<FeedSeg> segs; uint64_t pv = 0;
  static uint64_t pad(size_t n) { return (n + FCH - 1) / FCH * FCH; }
  // 規劃
  void raw(const uint8_t* p, size_t n) { if (segs.empty() || segs.back().n || segs.back().p + (pv - segs.back().v) != p) segs.push_back({pv, p, 0, 0, 0}); pv += pad(n); }  // 與上一段相接就合併
  void mat(const Mat& m) { raw(m.w, m.g.bytes()); }
  void ring(const KVRef& k, int64_t lo, int64_t hi);   // 環狀 KV 的 [lo, hi) 所在的整塊
  void rows(const Mat& m, int g0);                     // 只用第 g0 組以後
  void kv(const KVRef& k, int64_t tokens, int splits);
  // 執行：回傳這個矩陣的起點並前進
  uint64_t use(size_t n) { const uint64_t r = v; v += pad(n); return r; }
  uint64_t use_rows(const Mat& m, int g0);
  static size_t ring_bytes(int64_t lo, int64_t hi, int heads) { return (size_t)(((hi + 63) >> 6) - (lo >> 6)) * heads * KVB16; }
  static size_t kv_bytes(int64_t tokens, int splits) { const int64_t nb = (tokens + 63) / 64; return (size_t)((nb + splits - 1) / splits) * 4 * splits * FCH; }
  uint64_t* p() const { return on ? prog : nullptr; }
  // 把接下來這個階段（now）要讀的東西交給預抓器，並往再下一個階段（more）多看一段，CPU 在忙時 DRAM 才不會閒著。
  // first/next：階段的代號；ahead：預抓器已經往前看到哪一種階段。猜錯時已經預抓的部分作廢，從新的位置開始
  int ahead = 0; uint64_t win = win_for(16);           // win：最多領先多少 bytes
  static uint64_t win_for(int T) { return (T <= 64 ? 105ull : 80ull) << 20; }  // L2 共 128 MB；token 多時要留位置給 activation 與部分和（實測值）
  template <class F, class G> void feed(int first, F now, int next, G more, cudaStream_t ps) {
    if (ahead != first || fed < v) v = fed = std::max(v, fed);
    on = true; segs.clear(); pv = v; now(); const uint64_t end = pv; more(); const uint64_t v1 = std::min(pv, end + win - (4 << 20)); segs.push_back({~0ull, nullptr, 0, 0, 0});
    size_t a = 0, z = 0; while (segs[a + 1].v <= fed) a++; while (segs[z].v < v1) z++; if (fed < v1) { op_feed(&segs[a], (int)(z - a), fed, v1, prog, win, ps); fed = v1; } ahead = next;
  }
  void off() { on = false; ahead = 0; }                // 這個階段不用預抓器
  // 接下來不會照預測走了（對話結束或切換）：把進度寫成預抓器負責範圍的終點，讓它馬上結束，否則它要等 25 ms 沒有進展才放棄，期間任何全裝置同步都會被卡住
  void stop(cudaStream_t s) { ahead = 0; if (fed <= v) return; v = fed; CK(cudaMemcpyAsync(prog, &fed, sizeof fed, cudaMemcpyHostToDevice, s)); }
};
struct Model {
  uint8_t* W = nullptr; size_t Wbytes = 0;             // 所有矩陣依前向使用順序相接；每層開頭是那一層要用的 norm（nreg）
  uint8_t* nreg[NL]; static constexpr size_t NREG = (5 * DM * 2 + FCH - 1) / FCH * FCH;
  Mat qkvg[NL], o[NL], gu[NL], dn[NL], head; int* head_ids = nullptr;  // head_ids[strip]：該 strip 第一個 token id
  uint16_t *nin[NL], *npa[NL], *npre[NL], *npost[NL], *nfinal; float ff_gs[NL];  // ff_gs：SwiGLU 輸出的固定 global scale
  uint8_t *E = nullptr, *ES = nullptr; float Egs = 0;
  void load(const std::string& dir, cudaStream_t s);
};
struct TextKV { KVRef layer[NL]; };
struct Fwd {                                            // 前向暫存區
  int Tmax = 0; uint16_t *h, *y, *gate, *oo, *part; uint8_t *A, *F, *qp; float *ags, *sum; float2* rope;
  uint16_t* aux[DL]; float *l0, *thr, *val, *lse; int* idx; HeadOut ho; Stream st; static constexpr int HT = 128, CAP = 8192;
  void init(int Tmax);
};
struct Batch { const int* tok; const int* depth; const uint32_t* anc; int T; int64_t L; const uint16_t* mm = nullptr; int64_t aux_off = -1; };  // aux_off>=0：把 drafter 特徵寫到 aux[i] 的第幾列
void plan_forward(const Model& m, Stream& st, const TextKV& kv, int64_t L, int T);  // 前向加 lm_head 要讀的東西
void plan_first(const Model& m, Stream& st);            // 前向最開頭的一段（比預抓視窗長）
// 執行一次前向（不含 lm_head）
void forward(const Model& m, Fwd& f, const TextKV& kv, const Batch& b, cudaStream_t s);
// 對前向結果的第 g 組（每組 fwd_mb(T) 個）token 計算 top-64，寫到 f.val/f.idx/f.lse（want_z 時 lse 才有意義）
void head(const Model& m, Fwd& f, int T, int g, bool want_z, cudaStream_t s);
void head_raw(const Model& m, Fwd& f, const uint8_t* A, const float* ags, int n, cudaStream_t s);  // drafter 用：不套輸出倍率與 softcap
void head_one(const Model& m, Fwd& f, cudaStream_t s);
int fwd_mb(int T);
// 建立並載入矩陣用的小工具
Mat new_mat(int rows, int cols, size_t& off, bool split);
MMArgs mm_args(const Mat& w, const uint8_t* A, const float* ags, int T, int MB, void* out, int ldo);
inline int parts(const Mat& m, int T) { return T <= PTS ? m.g.n : 1; }  // 輸出分成幾份部分和
