// 從 safetensors 讀 NVFP4 權重並在 GPU 上重排。GPU 直接讀 pinned 記憶體；兩組緩衝輪流，讀檔與重排重疊
#pragma once
#include "ops.h"
#include "safetensors.h"
struct Pinned { uint8_t* p = nullptr; size_t n = 0; explicit Pinned(size_t b) : n(b) { CK(cudaHostAlloc(&p, b, cudaHostAllocMapped)); } ~Pinned() { cudaFreeHost(p); } Pinned(const Pinned&) = delete; };
struct Packer {
  const SafeTensors& st; cudaStream_t s; Pinned raw0, sc0, raw1, sc1; Pinned *RW[2] = {&raw0, &raw1}, *SC[2] = {&sc0, &sc1}; int* maps[2]; cudaEvent_t ev[2]; bool used[2] = {false, false}; int cur = 0; size_t r = 0, c = 0; static constexpr int MAXROW = 2 * FF > HEAD_GW * SG * 32 ? 2 * FF : HEAD_GW * SG * 32;
  Packer(const SafeTensors& st, size_t bytes, cudaStream_t s) : st(st), s(s), raw0(bytes), sc0(bytes / 8), raw1(bytes), sc1(bytes / 8) { for (auto& m : maps) CK(cudaHostAlloc(&m, MAXROW * 4, cudaHostAllocMapped)); for (auto& e : ev) CK(cudaEventCreate(&e)); }
  ~Packer() { CK(cudaStreamSynchronize(s)); for (auto& m : maps) cudaFreeHost(m); for (auto& e : ev) cudaEventDestroy(e); }
  uint8_t* buf() { CK(cudaStreamSynchronize(s)); return raw0.p; } size_t cap() const { return raw0.n; }
  void begin() { cur ^= 1; if (used[cur]) CK(cudaEventSynchronize(ev[cur])); used[cur] = true; r = c = 0; }
  // 讀 [row0, row0+nrows) 列，接在目前緩衝後面
  void rd(const std::string& n, int rows, int cols, size_t row0, int nrows) { const Tensor &a = st.at(n + ".weight"), &b = st.at(n + ".weight_scale");
    if (a.dtype != "U8" || a.shape.size() != 2 || a.shape[0] != rows || a.shape[1] != cols / 2 || b.shape[1] != cols / 16) DIE("%s 形狀不符", n.c_str());
    const size_t rb = (size_t)nrows * cols / 2, sb = (size_t)nrows * cols / 16; if (r + rb > RW[cur]->n || c + sb > SC[cur]->n) DIE("暫存區不足"); SafeTensors::read(a, RW[cur]->p + r, row0 * cols / 2, rb); SafeTensors::read(b, SC[cur]->p + c, row0 * cols / 16, sb); r += rb; c += sb; }
  // 寫入 m 的第 [s0, s0+strips) 條；rowmap(i)：第 i 個輸出列（從 s0 起算）對應緩衝裡的哪一列
  template <class F> void pack_from(const uint8_t* raw, const uint8_t* rs, const Mat& m, int s0, int strips, F rowmap) {
    if (strips * 32 > MAXROW) DIE("列數過多"); for (int i = 0; i < strips * 32; i++) maps[cur][i] = rowmap(i); op_pack(raw, rs, maps[cur], m.g.K * 64, m.w, m.g, s0, strips, s); CK(cudaEventRecord(ev[cur], s)); }
  template <class F> void pack(const Mat& m, F rowmap) { pack_from(RW[cur]->p, SC[cur]->p, m, 0, m.g.strips, rowmap); }
};
