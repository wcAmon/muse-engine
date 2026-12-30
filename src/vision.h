// 視覺編碼器：圖片 -> 每個 28x28 區塊一列特徵（語言模型的 embedding 維度，f16）
#pragma once
#include "vit.h"
#include "safetensors.h"

struct Vision {
  bool ok = false; size_t bytes = 0;
  uint8_t *qkv[VLAY], *wo[VLAY], *f2[VLAY]; Mat f1[VLAY]; float *bq[VLAY], *bo[VLAY], *b1[VLAY], *b2[VLAY], *n1w[VLAY], *n1b[VLAY], *n2w[VLAY], *n2b[VLAY], *prew, *preb, *postw, *postb;
  uint16_t *pe, *tab, *a1, *a2, *pj;
  void load(const std::string& dir, cudaStream_t s);
  // img：RGB，大小恰為 (gw*14) x (gh*14)；gh、gw 為偶數。輸出 [gh*gw/4][DM]。暫存區依圖片大小配置，用完由 release() 釋放
  void encode(const uint8_t* img, int gh, int gw, uint16_t* out, cudaStream_t s);
  void release();
  static size_t temp_bytes(int n);
  int mlp_chunk = 1024; void (*tap)(const char*, const uint16_t*, int, cudaStream_t) = nullptr;  // tap：測試用，取得中間結果
 private:
  int cap = 0; uint8_t *tmp = nullptr, *hbuf = nullptr;
};
