// DFlash-2 drafter：看目標模型 5 層的 hidden state，一次猜接下來 15 個位置，每個位置 16 個候選
#pragma once
#include "model.h"
constexpr int CONV_G = DM / 16, CONV_ROWS = 4 * CONV_G, DQKV = QD + 2 * DKV * HD;  // 416 組；係數 [side 2][tap 2][416]；q|k|v = 6144
constexpr int NP_FC = k_splits(DM / 32, DL * DM / 64), NP_KP = k_splits(2 * CONV_ROWS / 32, DM / 64), NP_DQKV = k_splits(DQKV / 32, DM / 64), NP_HP = k_splits(2 * DRANK / 32, DM / 64);

struct Draft {
  uint8_t* W = nullptr; size_t Wbytes = 0; Mat fc, kp[DL][2], qkv[DL], o[DL], gu[DL], dn[DL], hp;  // 依使用順序；kp：conv 係數投影（bf16 拆成兩個 NVFP4 之和）
  uint16_t *hnorm, *nin[DL], *npost[DL], *nfinal, *base[DL][2], *wq[DL], *wk[DL], *pred, *succ;
  void load(const std::string& dir, cudaStream_t s);
};
struct DraftKV { KVRef layer[DL]; };
struct DraftFwd {
  int Tctx = 0; uint16_t *h, *xn, *coef, *y, *part, *ao, *oo, *ff, *hid; uint8_t *A, *qp; float *ags, *sum, *c1, *score; int* cand; float2* rope; int* depth;
  void init(int Tctx);  // Tctx：一次最多處理幾個 context token
};
struct DAttnArgs { const uint8_t* qp; KVRef kv; int64_t P, lo; int splits; uint16_t* part; float* sum; };

void plan_draft_ctx(const Draft& d, Stream& st); void plan_draft_block(const Model& m, const Draft& d, Stream& st);  // 兩者要讀的東西
// 把目標模型 aux 特徵的第 src[0..n) 列（src=null 表示 0..n-1）轉成 drafter 的 context KV，位置 P0 起
void draft_ctx(const Draft& d, DraftFwd& f, Fwd& t, const int* src, int n, int64_t P0, const DraftKV& kv, cudaStream_t s);
// anchor 在位置 P，context KV 的有效範圍為 [lo,P)；結果在 f.cand [15][16] 與 f.score [15][前一個 16][16]
void draft_block(const Model& m, const Draft& d, DraftFwd& f, Fwd& t, int anchor, int64_t P, int64_t lo, const DraftKV& kv, cudaStream_t s);

void op_quant2(const uint16_t* W, int rows, int cols, float gs, uint8_t* raw, uint8_t* rs, cudaStream_t s);
void op_d_start(const uint8_t* E, const uint8_t* ES, float g, int anchor, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags, cudaStream_t s);
void op_d_conv0(const uint16_t* xn, const uint16_t* base, const uint16_t* C, float* c1, uint8_t* A, float* ags, cudaStream_t s);  // 係數 C 為 NP_KP 份部分和；輸出側的係數存到 c1
void op_d_conv1(const uint16_t* o, const uint16_t* base, const float* c1, uint16_t* h, const uint16_t* w, uint16_t* xn, uint8_t* A, float* ags, cudaStream_t s);
void op_d_qprep(const uint16_t* y, int np, const KVRef& kv, int64_t P0, int T, const float2* rope, const uint16_t* wq, const uint16_t* wk, uint8_t* qp, cudaStream_t s);  // qp=null：只做 K、V
void op_d_attn(DAttnArgs& a, uint8_t* A, float* ags, cudaStream_t s);  // 注意力與輸出量化
void op_d_edges(const int* idx, const float* val, const uint16_t* hid, const uint16_t* pred, const uint16_t* succ, int anchor, float* score, int* cand, cudaStream_t s);
