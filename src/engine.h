// 單人推論引擎：KV 儲存、prefill、推測解碼
#pragma once
#include "draft.h"
#include "spec.h"
#include "waiter.h"
#include <memory>

constexpr int64_t MAX_CTX = 1048576;
constexpr int MAX_CHUNK = 1792;                // prefill 一塊最多幾個 token
constexpr int RING_BLK = 256, DRING_BLK = 64;  // 滑動視窗層環長 16384 token；drafter 環長 4096 token
constexpr int64_t RING = RING_BLK * 64, DRING = DRING_BLK * 64;

// 可成長的 GPU 緩衝：先保留虛擬位址，用到才配置實體記憶體
struct VBuf {
  uint64_t va = 0; size_t cap = 0, used = 0; std::vector<uint64_t> h;
  void reserve(size_t n);
  bool grow(size_t n);  // 記憶體不足時回傳 false
  void shrink(size_t n);
  void release();
};
// 滑動視窗層與 drafter 在位置 pos 之前的一個視窗；用來回到環狀區已經蓋掉的位置，或讓別的對話共用同一段開頭
struct Snap {
  int64_t pos = 0, dlo = 0; int kind = 0; uint8_t* mem = nullptr;  // kind：0 系統提示結尾、1 使用者訊息結尾、2 請求的 prompt 結尾
  static size_t bytes();
  ~Snap();
};
using SnapP = std::shared_ptr<Snap>;

// 一段對話的 KV
struct Slot {
  VBuf g[NL / 4 * NKV]; uint8_t *ring = nullptr, *dring = nullptr; TextKV kv; DraftKV dkv;
  std::vector<int> toks; Ngram ng;                // KV 內已處理的 token；ng 可能另含尚未處理的最後一個
  int64_t swa_lo = 0, swa_hi = 0;                 // 環狀區有效的最低位置、寫過的最高位置
  int64_t dhi = 0, dlo = 0, dn = 0;               // drafter context：寫過的最高位置、有效範圍 [dlo, dn)
  std::vector<SnapP> snaps; int64_t prompt_end = 0; uint64_t tick = 0; bool busy = false;

  Slot(); ~Slot(); Slot(const Slot&) = delete;
  static std::unique_ptr<Slot> make();            // 記憶體不足時回傳 null
  int64_t n() const { return (int64_t)toks.size(); }
  bool reserve_tokens(int64_t n);
  size_t bytes() const;                           // 不含快照
  bool can_rewind(int64_t c) const { return c == n() || std::max<int64_t>(0, c - SWA) >= std::max(swa_lo, swa_hi - RING); }
  int64_t draft_lo(int64_t c) const { return dn < c ? c : std::min(c, std::max(dlo, dhi - DRING)); }  // 回退到 c 之後，drafter context 從哪裡開始有效
  void rewind(int64_t c);
  SnapP snapshot(int64_t pos, int kind, cudaStream_t s) const;  // [pos-SWA, pos) 必須還在環內
  void restore(const SnapP& p, cudaStream_t s);                 // 回到快照的位置（本對話內）
  bool fork_from(const Slot& src, int64_t c, const SnapP& p, cudaStream_t s);  // 複製 src 的前 c 個 token；p 非空時滑動視窗取自快照
  void add_snap(SnapP p);
  bool has_snap(int64_t pos) const { for (auto& p : snaps) if (p->pos == pos) return true; return false; }
  void reset();                                                 // 清空內容，留著環狀區重用
 private:
  Slot(uint8_t* r, uint8_t* d);
  void win_copy(uint8_t* mem, int64_t pos, bool save, cudaStream_t s) const;
};

struct StepStat { int nodes = 0, accepted = 0, rep = 0; double t_draft = 0, t_cpu = 0, t_fwd = 0, t_post = 0; int row[128]; };  // row[i]：第 i 個輸出對應的 h_val 列

struct Engine {
  Model m; Draft d; Fwd f; DraftFwd df; cudaStream_t s, ps;
  int chunk = MAX_CHUNK; bool prefetch = true, use_draft = true;
  float tau = 1.5f; int max_nodes = 128, min_rep = 6, skip_rep = 32;
  // pinned，GPU 直接讀寫
  int *h_tok, *h_depth, *h_src, *h_idx, *h_cand; uint32_t* h_anc; float *h_val, *h_lse, *h_score;
  // 前向輸入的裝置端副本：kernel 反覆讀 pinned 記憶體會拖慢
  int *d_tok, *d_depth; uint32_t* d_anc;
  // 前向時間的估計（毫秒；節點數每 16 個一級），隨 context 長度變。這張卡全程受 300 W 功耗上限限制，所以是連續執行時的實測值；用固定函數而不是即時計時，貪婪輸出才可重現
  float cost[8]; void set_cost(int64_t L) { static const float a[8] = {10.15f, 10.97f, 11.88f, 12.66f, 13.77f, 14.52f, 16.03f, 17.28f}, g[8] = {1.5f, 2.27f, 3.21f, 4.2f, 4.95f, 6.1f, 7.3f, 8.37f}; for (int i = 0; i < 8; i++) cost[i] = a[i] + g[i] * L / 1e5f; }
  bool fixed_nodes = false;                         // 測試用：不看成本，一律用滿 max_nodes 個節點
  TreeBuilder tb; Tree tree; StepStat st; Waiter wt;  // wt 的種類：0–7 解碼前向（依節點數）、8 drafter、9–16 prefill（依塊長）

  void load(const std::string& target, const std::string& draft);
  // 還剩 n 個 token 時，下一塊處理幾個（依實測的每塊耗時）：129–256 個拆成兩塊走串流模式，比一次批次快 9–24%；1,792 個一塊比 896 個一塊每 token 快 5–6%，
  // 但 897–1,024 個時先做 896 個較快。share：還有別的請求在進行，塊小一點，它們才不會停頓太久
  int next_chunk(int64_t n, bool share = false) const {
    const int c = share ? std::min(chunk, 896) : chunk; if (n > PTS && n <= 2 * PTS) return PTS; return (int)std::min<int64_t>(n > 896 && n <= 1024 ? std::min(c, 896) : c, n);
  }
  // 接上 T 個 token（T 由 next_chunk 決定）。ctx：是否替 drafter 算 context；之後還有 DRING 個以上的 token 時不必算，反正會離開它的環。last：順便算出這塊最後一個 token 的 top-64（h_val/h_idx/h_lse 第 0 列）。
  // 影像 token 以負值表示；它的特徵在 mm 的第 i 列（i 為塊內位置）
  void prefill_chunk(Slot& sl, const int* t, int T, bool last, const uint16_t* mm = nullptr, bool ctx = true);
  void prefill(Slot& sl, const int* t, int64_t n);
  // 以 last（尚未處理的 token）為根做一步推測解碼；輸出新 token（至少一個），最後一個尚未處理。lse：需要 log-softmax 的分母
  int step(Slot& sl, int last, const Sampling& sp, Penalty* pen, int* out, int max_out, Constraint* con = nullptr, bool lse = false);
  void run(const TextKV& kv, const Batch& b);
 private:
  enum Phase { P_CTX = 1, P_BLOCK, P_FWD };             // 每一步的三個階段，見 Stream::feed
};

size_t mem_available();
// 多段對話的快取：新請求找最長的共同前綴接著算
struct SlotStore {
  Engine& e; std::vector<std::unique_ptr<Slot>> slots; int max_slots = 8; size_t max_bytes = 16ull << 30, min_free = 2ull << 30; uint64_t clock = 0;
  std::vector<std::unique_ptr<Slot>> spare;                  // 備用（最多兩個）：釋放或配置環狀區約要 30 ms，所以淘汰的 slot 清空後留著輪替
  explicit SlotStore(Engine& en) : e(en) {}
  void warm() { if (spare.empty() && mem_available() > min_free + (2ull << 30)) if (auto x = Slot::make()) spare.push_back(std::move(x)); }
  Slot* acquire(const std::vector<int>& t, int64_t& reuse);  // 回傳內容恰為 t[0..reuse) 的 slot（reuse < t.size()），標記使用中；記憶體不足時為 null
  void release(Slot* s) { s->busy = false; s->tick = ++clock; }
  bool make_room(size_t kv, const Slot* keep, bool fresh);   // 騰出 kv bytes（fresh：另加一段新對話的環狀區），必要時丟掉 keep 以外最久沒用的對話
  size_t bytes() const;
};
void op_kv_move(const TextKV& kv, int64_t L, const int* src, int n, cudaStream_t s);  // 樹節點 L+src[i] 的 KV 搬到 L+i
