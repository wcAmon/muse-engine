// GPU 運算的啟動介面；各 kernel 分別編譯，可平行建置
#pragma once
#include "layout.h"

enum Epi { E_F16 = 0, E_SWIGLU = 1, E_F32 = 2, E_HEAD = 3, E_SWF16 = 4, E_GELU8 = 5 };  // E_SWF16：SwiGLU 但輸出 f16（drafter 用）；E_GELU8：加 bias、GELU、輸出 MXFP8（視覺用）
struct HeadOut { const int* ids; const float* thr; int* cnt; float* cv; int* ci; float* z; int cap; };  // 只收集超過門檻的候選
struct MMArgs {
  const uint8_t* W; const float* wgs; Geo g;                 // 權重
  const uint8_t* A; const float* ags; float agc; int T, MB;  // activation；ags 為 null 時用常數 agc
  void* out; int ldo; float ogs;                             // 輸出；ogs：E_SWIGLU 輸出 FP4 時的固定 global scale
  uint64_t* prog; uint64_t v;                                // 消耗到權重串流的哪裡（null：不回報）；這個矩陣的起點
  int g0, w0, w1;                                            // 從第幾組開始（drafter 只算 k、v 時略過 q）；第幾波到第幾波（只用在不切 K 的矩陣）
  HeadOut h; const float* bias;
};
// T<=128 為串流模式，沿 K 切開的矩陣會輸出 g.n 份部分和；更多則為批次模式，輸出完整的結果。回傳部分和的份數
int mm(const MMArgs& a, int ND, Epi e, cudaStream_t s);

struct AttnArgs {
  const uint8_t* qp; KVRef kv; int64_t L; int T; int window;  // window=0 表示全域
  const int* depth; const uint32_t* anc;                      // 節點深度與祖先位元遮罩(每節點 4 個 u32)；anc=null 表示一條鏈
  uint16_t* part; float* sum;                                 // 輸出：[段][pst 個 token][QD] 的加權平均（f16）與 [段][pst][NH] 的權重總和
  uint64_t* prog; uint64_t v;                                 // 同 MMArgs；只有全域層回報
  int splits, ntg, pst;                                       // 由 op_attn 決定
};
constexpr int TOPN = 64, MAXSPLIT = 32, PROWS = 4096;         // PROWS：part 緩衝區共有幾列
int attn_splits(int64_t L, int T, int window, bool one_round);

void op_rope(const int* depth, int64_t L, int T, float2* cs, cudaStream_t s);
// qkvg 的部分和 -> query（運算元排列）、KV cache、sigmoid(gate)
void op_qprep(const uint16_t* y, int np, const KVRef& kv, int64_t L, int T, const float2* rope, uint8_t* qp, uint16_t* gate, cudaStream_t s);
void op_attn(AttnArgs& a, cudaStream_t s);                    // 會填入 a.splits、a.ntg、a.pst
void op_attn_out(const AttnArgs& a, const uint16_t* gate, uint8_t* A, float* ags, int MB, cudaStream_t s);  // 相加、乘 gate、量化成 o_proj 的輸入
void op_pack(const uint8_t* raw, const uint8_t* rs, const int* map, int cols, uint8_t* W, const Geo& g, int s0, int strips, cudaStream_t s);  // 寫入第 [s0, s0+strips) 條
void op_embed(const uint8_t* E, const uint8_t* ES, float g, const int* tok, uint16_t* h, const uint16_t* w, uint8_t* A, float* ags, int T, int MB, const uint16_t* mm, cudaStream_t s);  // embedding -> h -> norm -> 3 digit
void op_norm_in(const uint16_t* h, int np, const uint16_t* w, int center, uint8_t* A, float* ags, int T, int MB, cudaStream_t s);  // h（np 份部分和）-> norm -> 3 digit
void op_digits(const uint16_t* x, int K, uint8_t* A, float* ags, int T, int MB, cudaStream_t s);                                   // f16 -> 3 digit
void op_digits_cat(const uint16_t* const* X, int nx, int KX, const int* src, uint8_t* A, float* ags, int T, int MB, cudaStream_t s);  // 多段來源串接、可挑列
void op_post_attn(const uint16_t* o, int np, uint16_t* h, const uint16_t* wp, const uint16_t* wn, uint8_t* A4, float* ags, int T, int MB, cudaStream_t s);
void op_post_ffn(const uint16_t* o, int np, uint16_t* h, const uint16_t* wp, const uint16_t* wn, int center, uint8_t* A, float* ags, uint16_t* aux, int T, int MB, cudaStream_t s);
void op_head_thr(const float* l0, int n0, const HeadOut& h, float* thr, int T, cudaStream_t s);
void op_head_final(const HeadOut& h, int T, float* val, int* idx, float* lse, bool cap, cudaStream_t s);

// ---- 背景預抓 ----
// 一步要讀的東西（權重、KV）依使用順序排成一條串流；預抓器沿著它走，領先消耗端最多 window bytes
constexpr int FCH = 8192;                                     // 一次預抓的大小；每一段的起點都對齊它
// n=0：連續的一段；n>0：全域層的 KV，nb 塊切成 n 段，依注意力 kernel 的消耗順序交錯；n<0：每隔 hs bytes 取 nb*FCH bytes
struct FeedSeg { uint64_t v; const uint8_t* p; size_t hs; int nb, n; };
void op_feed(const FeedSeg* seg, int nseg, uint64_t v0, uint64_t v1, const uint64_t* prog, uint64_t window, cudaStream_t s);
struct FeedCfg { int ctas = 94; float gbs = 1600.f; }; extern FeedCfg g_feed;  // 幾個 CTA、總速率（GB/s）
