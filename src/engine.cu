#include "waiter.h"
#include "engine.h"
#include "prof.h"
#include <cuda.h>

#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) DIE("%s -> %d", #x, (int)e_); } while (0)

// ---------------------------------------------------------------- 記憶體
constexpr size_t VG = 2ull << 20;
size_t mem_available() { size_t f = 0, t = 0; CK(cudaMemGetInfo(&f, &t)); return f; }
void VBuf::reserve(size_t n) { cap = (n + VG - 1) / VG * VG; CUdeviceptr p; CU(cuMemAddressReserve(&p, cap, 0, 0, 0)); va = p; }
bool VBuf::grow(size_t n) {
  n = (n + VG - 1) / VG * VG;
  if (n > cap) return false;
  while (used < n) {
    CUmemAllocationProp p{}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    CUmemGenericAllocationHandle hd; if (cuMemCreate(&hd, VG, &p, 0) != CUDA_SUCCESS) return false;
    CU(cuMemMap(va + used, VG, 0, hd, 0)); CUmemAccessDesc a{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}; CU(cuMemSetAccess(va + used, VG, &a, 1));
    h.push_back(hd); used += VG;
  }
  return true;
}
void VBuf::shrink(size_t n) { n = (n + VG - 1) / VG * VG; while (used > n) { used -= VG; CU(cuMemUnmap(va + used, VG)); CU(cuMemRelease(h.back())); h.pop_back(); } }
void VBuf::release() { if (!va) return; shrink(0); CU(cuMemAddressFree(va, cap)); va = 0; }

// ---------------------------------------------------------------- 對話的 KV
constexpr int NRL = NL - NL / 4, WBLK = SWA / 64 + 1;                                                                // 滑動視窗層數；一個視窗最多跨幾塊
constexpr size_t GTOK = KVB8, RTOK = (size_t)NKV * KVBS, DTOK = (size_t)DKV * KVB16;                   // 每 64 個 token 的 bytes（GTOK 為單一 head）
constexpr size_t RINGB = NRL * RING_BLK * RTOK, DRINGB = DL * DRING_BLK * DTOK;
size_t Snap::bytes() { return NRL * WBLK * RTOK + DL * WBLK * DTOK; }
// 快照緩衝重複使用（只有工作執行緒會碰）：配置一次約 10 ms，複製只要 1–2 ms
static std::vector<uint8_t*> snap_pool;
static uint8_t* snap_alloc() { if (!snap_pool.empty()) { uint8_t* p = snap_pool.back(); snap_pool.pop_back(); return p; } uint8_t* p = nullptr; return cudaMalloc(&p, Snap::bytes()) == cudaSuccess ? p : nullptr; }
Snap::~Snap() { if (!mem) return; if (snap_pool.size() < 3) snap_pool.push_back(mem); else cudaFree(mem); }

std::unique_ptr<Slot> Slot::make() { uint8_t *a = nullptr, *b = nullptr; if (cudaMalloc(&a, RINGB) != cudaSuccess) return nullptr; if (cudaMalloc(&b, DRINGB) != cudaSuccess) { cudaFree(a); return nullptr; } return std::unique_ptr<Slot>(new Slot(a, b)); }
static uint8_t* must_alloc(size_t n) { uint8_t* p; CK(cudaMalloc(&p, n)); return p; }
Slot::Slot() : Slot(must_alloc(RINGB), must_alloc(DRINGB)) {}
Slot::Slot(uint8_t* r, uint8_t* d) : ring(r), dring(d) {
  int gi = 0, ri = 0;
  for (int l = 0; l < NL; l++) {
    if (is_global(l)) { for (int h = 0; h < NKV; h++) g[gi + h].reserve((size_t)(MAX_CTX / 64 + 2) * GTOK); kv.layer[l] = kv_linear8((uint8_t*)g[gi].va, g[gi + 1].va - g[gi].va); gi += NKV; }
    else kv.layer[l] = kv_ring_swa(ring + (size_t)ri++ * RING_BLK * RTOK, RING_BLK);
  }
  for (int l = 0; l < DL; l++) dkv.layer[l] = kv_ring(dring + (size_t)l * DRING_BLK * DTOK, DRING_BLK, DKV);
}
Slot::~Slot() { cudaFree(ring); cudaFree(dring); for (auto& x : g) x.release(); }
bool Slot::reserve_tokens(int64_t n) { const size_t b = (size_t)((n + 63) / 64) * GTOK; for (auto& x : g) if (x.used < b && !x.grow(b)) return false; return true; }
size_t Slot::bytes() const { size_t b = RINGB + DRINGB; for (auto& x : g) b += x.used; return b; }
void Slot::reset() { toks.clear(); ng.clear(); snaps.clear(); swa_lo = swa_hi = dhi = dlo = dn = prompt_end = 0; busy = false; for (auto& x : g) x.shrink(0); }
void Slot::rewind(int64_t c) {
  if (c > n() || !can_rewind(c)) DIE("無法回退到 %ld", (long)c);
  toks.resize(c); ng.truncate(c); while (!snaps.empty() && snaps.back()->pos > c) snaps.pop_back();
  dlo = draft_lo(c); dn = c; if (dlo == c) dhi = c;  // c 之前已經沒有有效的 drafter context：寫過的最高位置也要重新算起，否則之後 dlo 會跑到 dn 後面
}
// 在環狀區與連續緩衝之間搬移位置 [pos-SWA, pos) 所在的整塊
void Slot::win_copy(uint8_t* mem, int64_t pos, bool save, cudaStream_t s) const {
  const int64_t b0 = std::max<int64_t>(0, pos - SWA) >> 6, b1 = (pos + 63) >> 6;
  auto one = [&](uint8_t* r, int R, size_t bb, uint8_t* m) {
    for (int64_t b = b0; b < b1;) { const int64_t i = b % R, k = std::min(b1 - b, R - i); uint8_t *x = r + i * bb, *y = m + (b - b0) * bb; CK(cudaMemcpyAsync(save ? y : x, save ? x : y, k * bb, cudaMemcpyDeviceToDevice, s)); b += k; }
  };
  for (int i = 0; i < NRL * NKV; i++) one(ring + (size_t)i * RING_BLK * KVBS, RING_BLK, KVBS, mem + (size_t)i * WBLK * KVBS);  // 每個 head 各自一圈
  for (int i = 0; i < DL; i++) one(dring + i * DRING_BLK * DTOK, DRING_BLK, DTOK, mem + NRL * WBLK * RTOK + i * WBLK * DTOK);
}
SnapP Slot::snapshot(int64_t pos, int kind, cudaStream_t s) const {
  if (pos > n() || std::max<int64_t>(0, pos - SWA) < std::max(swa_lo, swa_hi - RING)) return nullptr;
  auto p = std::make_shared<Snap>(); if (!(p->mem = snap_alloc())) return nullptr;
  p->pos = pos; p->kind = kind; const int64_t lo = std::max(std::max(dlo, dhi - DRING), std::max<int64_t>(0, pos - SWA)); p->dlo = dn >= pos && lo < pos ? lo : pos;
  win_copy(p->mem, pos, true, s); return p;
}
void Slot::restore(const SnapP& p, cudaStream_t s) {
  win_copy(p->mem, p->pos, false, s); toks.resize(p->pos); ng.truncate(p->pos); while (!snaps.empty() && snaps.back()->pos > p->pos) snaps.pop_back();
  swa_lo = std::max<int64_t>(0, p->pos - SWA); swa_hi = dn = dhi = p->pos; dlo = p->dlo;
}
bool Slot::fork_from(const Slot& src, int64_t c, const SnapP& p0, cudaStream_t s) {
  if (!reserve_tokens(c + 1024)) return false;
  const SnapP p = p0 ? p0 : src.snapshot(c, 2, s); if (!p) return false;
  const size_t b = (size_t)((c + 63) / 64) * GTOK; for (int i = 0; i < NL / 4 * NKV; i++) CK(cudaMemcpyAsync((void*)g[i].va, (void*)src.g[i].va, b, cudaMemcpyDeviceToDevice, s));
  toks.assign(src.toks.begin(), src.toks.begin() + c); ng.clear(); for (int x : toks) ng.push(x);
  snaps.clear(); for (auto& q : src.snaps) if (q->pos <= c) snaps.push_back(q);
  restore(p, s); CK(cudaStreamSynchronize(s)); return true;  // 等複製完成才能放掉暫時的快照
}
// 每種快照只留最近幾份
void Slot::add_snap(SnapP p) {
  if (!p) return; const int keep[3] = {1, 3, 2}; const int k = p->kind;
  for (auto& q : snaps) if (q->pos == p->pos) { q->kind = std::min(q->kind, k); return; }
  int c = 1; for (auto& q : snaps) c += q->kind == k; if (c > keep[k]) for (size_t i = 0; i < snaps.size(); i++) if (snaps[i]->kind == k) { snaps.erase(snaps.begin() + i); break; }
  size_t i = 0; while (i < snaps.size() && snaps[i]->pos < p->pos) i++; snaps.insert(snaps.begin() + i, std::move(p));
}

// ---------------------------------------------------------------- 快取管理
size_t SlotStore::bytes() const {
  size_t b = 0; std::vector<const Snap*> seen; for (auto& x : spare) b += x->bytes();
  for (auto& x : slots) { b += x->bytes(); for (auto& p : x->snaps) if (std::find(seen.begin(), seen.end(), p.get()) == seen.end()) { seen.push_back(p.get()); b += Snap::bytes(); } }
  return b;
}
bool SlotStore::make_room(size_t kv, const Slot* keep, bool fresh) {
  for (;;) {
    const size_t need = kv + (fresh && spare.empty() ? RINGB + DRINGB : 0); const bool few = !fresh || (int)slots.size() < max_slots;
    if (few && bytes() + need <= max_bytes && mem_available() >= min_free + need) return true;
    if (few && spare.size() > (size_t)fresh) { spare.pop_back(); continue; }  // 記憶體不夠：先放掉用不到的備用
    int v = -1; for (size_t i = 0; i < slots.size(); i++) if (!slots[i]->busy && slots[i].get() != keep && (v < 0 || slots[i]->tick < slots[v]->tick)) v = (int)i;
    if (v < 0) return (few || !keep || keep->busy) && mem_available() >= min_free / 2 + need;
    e.f.st.stop(e.s); CK(cudaDeviceSynchronize()); if (spare.size() < 2) { slots[v]->reset(); spare.push_back(std::move(slots[v])); } slots.erase(slots.begin() + v);
  }
}
Slot* SlotStore::acquire(const std::vector<int>& t, int64_t& reuse) {
  Slot* b = nullptr; int64_t bc = 0; SnapP bp; const int64_t lim = (int64_t)t.size() - 1;
  for (auto& x : slots) {
    int64_t l = 0; const int64_t m = std::min(lim, x->n()); while (l < m && x->toks[l] == t[l]) l++;
    int64_t c = x->can_rewind(l) ? l : 0; SnapP p;  // 回退太遠時 drafter 的環已經蓋掉這裡的 context（少了 256 個以上）；附近有快照就改用快照（最多重算 128 個 token），推測才不會變差
    const int64_t dl = x->draft_lo(l); const bool poor = dl > std::max<int64_t>(0, l - SWA) + 256;
    for (auto& q : x->snaps) if (q->pos <= l && (q->pos > c || (poor && q->pos + 128 >= l && q->dlo < dl))) c = q->pos, p = q;
    if (c > bc || (b && c == bc && !x->busy && (b->busy || x->n() < b->n()))) b = x.get(), bc = c, bp = p;  // 一樣長時選丟掉最少的
  }
  reuse = bc;
  // 分歧點在上次 prompt 之後（重新產生、或歷史裡的推理被拿掉）或丟掉的很少：直接在原對話上回退；否則分叉，保留原來那一支
  auto take = [&] { if (bp) b->restore(bp, e.s); else b->rewind(bc); b->busy = true; b->tick = ++clock; return b; };
  if (b && !b->busy && (bc >= b->prompt_end - 8 || b->n() - bc <= 512)) return take();
  const size_t kv = (size_t)((t.size() + 4096) / 64) * GTOK * (NL / 4 * NKV); std::unique_ptr<Slot> x;
  if (make_room(kv, b, true)) { if (spare.empty()) x = Slot::make(); else { x = std::move(spare.back()); spare.pop_back(); } }
  if (!x) {  // 記憶體不夠另開一份：用掉來源那段對話（丟掉分歧點之後的部分），總比拒絕請求好
    if (!b || b->busy) return nullptr;
    size_t have = 0; for (auto& g : b->g) have += g.used; return kv <= have || mem_available() >= min_free / 2 + kv - have ? take() : nullptr;
  }
  x->busy = true; x->tick = ++clock; if (b && !x->fork_from(*b, bc, bp, e.s)) reuse = 0;
  slots.push_back(std::move(x)); return slots.back().get();
}

// ---------------------------------------------------------------- 引擎
void Engine::load(const std::string& target, const std::string& draft) {
  cuda_setup(); CK(cudaStreamCreate(&s)); CK(cudaStreamCreate(&ps)); m.load(target, s); if (use_draft) d.load(draft, s); f.init(MAX_CHUNK); if (use_draft) df.init(MAX_CHUNK);
  auto pin = [](auto& p, size_t n) { CK(cudaHostAlloc(&p, n, cudaHostAllocMapped)); };
  pin(h_tok, MAX_CHUNK * 4); pin(h_depth, MAX_CHUNK * 4); pin(h_src, 128 * 4); pin(h_anc, 128 * 16); pin(h_val, 128 * TOPN * 4); pin(h_idx, 128 * TOPN * 4); pin(h_lse, 128 * 4); pin(h_score, 15 * 256 * 4); pin(h_cand, 15 * 16 * 4);
  CK(cudaMalloc(&d_tok, MAX_CHUNK * 4 * 2 + 128 * 16)); d_depth = d_tok + MAX_CHUNK; d_anc = (uint32_t*)(d_tok + 2 * MAX_CHUNK);
}
void Engine::run(const TextKV& kv, const Batch& b0) {
  Batch b = b0; CK(cudaMemcpyAsync(d_tok, h_tok, b.T * 4, cudaMemcpyDefault, s)); CK(cudaMemcpyAsync(d_depth, h_depth, b.T * 4, cudaMemcpyDefault, s)); if (b.anc) CK(cudaMemcpyAsync(d_anc, h_anc, b.T * 16, cudaMemcpyDefault, s));
  b.tok = d_tok; b.depth = d_depth; if (b.anc) b.anc = d_anc;
  Stream& st = f.st; st.win = Stream::win_for(b.T); if (!prefetch || b.T > PTS) st.off();  // 大量 token 時由各 kernel 自己預抓
  else st.feed(P_FWD, [&] { plan_forward(m, st, kv, b.L, b.T); }, use_draft ? P_CTX : P_FWD, [&] { if (use_draft) plan_draft_ctx(d, st); else plan_first(m, st); }, ps);
  forward(m, f, kv, b, s);
}
void Engine::prefill_chunk(Slot& sl, const int* t, int T, bool last, const uint16_t* mm, bool ctx) {
  if (T > MAX_CHUNK) DIE("塊太長：%d", T); ctx &= use_draft; const int64_t L = sl.n(); sl.ng.truncate(L); CK(cudaStreamSynchronize(s)); const double tw = now_ms();
  for (int j = 0; j < T; j++) h_tok[j] = t[j] < 0 ? -1 - j : t[j], h_depth[j] = j;
  run(sl.kv, Batch{h_tok, h_depth, nullptr, T, L, mm, ctx ? 0 : -1}); sl.toks.insert(sl.toks.end(), t, t + T); sl.swa_hi = std::max(sl.swa_hi, L + T);
  if (last) {
    op_norm_in(f.h + (size_t)(T - 1) * DM, 1, m.nfinal, 0, f.A, f.ags, 1, 32, s); head_one(m, f, s);
    CK(cudaMemcpyAsync(h_val, f.val, TOPN * 4, cudaMemcpyDefault, s)); CK(cudaMemcpyAsync(h_idx, f.idx, TOPN * 4, cudaMemcpyDefault, s)); CK(cudaMemcpyAsync(h_lse, f.lse, 4, cudaMemcpyDefault, s));
  }
  if (ctx) { f.st.off(); if (sl.dn != L) sl.dlo = sl.dhi = L; draft_ctx(d, df, f, nullptr, T, L, sl.dkv, s); sl.dn = L + T; sl.dhi = std::max(sl.dhi, sl.dn); sl.dlo = std::max(sl.dlo, sl.dhi - DRING); }
  wt.wait(s, 9 + (T - 1) / 128, tw);
}
void Engine::prefill(Slot& sl, const int* t, int64_t n) { if (!sl.reserve_tokens(sl.n() + n + 1024)) DIE("KV 記憶體不足"); for (int64_t i = 0; i < n;) { const int T = next_chunk(n - i); prefill_chunk(sl, t + i, T, i + T == n, nullptr, n - i - T < DRING); i += T; } }

int Engine::step(Slot& sl, int last, const Sampling& sp, Penalty* pen, int* out, int max_out, Constraint* con, bool lse) {
  const int64_t L = sl.n(); const double t0 = now_ms(); st = {}; max_out = std::min(max_out, 128);
  // 重複片段：在整段對話裡找目前結尾出現過的地方
  for (int64_t i = sl.ng.t.size(); i < L; i++) sl.ng.push(sl.toks[i]);
  if ((int64_t)sl.ng.t.size() == L) sl.ng.push(last);
  const bool spec = use_draft && max_out > 1; int rep[128], nrep = 0, rj = 0; const int rl = spec ? sl.ng.find(rj) : 0;
  if (rl >= min_rep) { nrep = std::min(127, max_out); sl.ng.take(rj, nrep, rep); for (int i = 0; i < nrep; i++) if (rep[i] < 0 || rep[i] == TOK_EOT || rep[i] == TOK_EOS) { nrep = rep[i] < 0 ? i : i + 1; break; } }
  st.rep = rl;
  // drafter
  const bool dr = spec && sl.dn == L && !(rl >= skip_rep && nrep > 15);
  if (dr) {
    f.st.win = Stream::win_for(DBLOCK); if (prefetch) f.st.feed(P_BLOCK, [&] { plan_draft_block(m, d, f.st); }, P_FWD, [&] { plan_first(m, f.st); }, ps); else f.st.off();
    draft_block(m, d, df, f, last, L, sl.dlo, sl.dkv, s); sl.dhi = std::max(sl.dhi, L + DBLOCK); sl.dlo = std::max(sl.dlo, sl.dhi - DRING);
    CK(cudaMemcpyAsync(h_score, df.score, 15 * 256 * 4, cudaMemcpyDefault, s)); CK(cudaMemcpyAsync(h_cand, df.cand, 15 * 16 * 4, cudaMemcpyDefault, s)); wt.wait(s, 8, t0);
  }
  const double t1 = now_ms(); st.t_draft = t1 - t0;
  // 候選樹
  tree.nd.clear(); set_cost(L); if (dr || nrep) tb.build(tree, last, dr ? h_cand : nullptr, h_score, L, sp, tau, max_nodes, fixed_nodes ? nullptr : cost, dr ? 1.8f : 0.1f, rep, nrep, rl); else tree.add(last, -1, 1.f);
  const int T = tree.nd.size(); memset(h_anc, 0, T * 16);
  for (int i = 0; i < T; i++) { const Node& x = tree.nd[i]; h_tok[i] = x.tok; h_depth[i] = x.depth; if (x.parent >= 0) memcpy(h_anc + i * 4, h_anc + x.parent * 4, 16); h_anc[i * 4 + (i >> 5)] |= 1u << (i & 31); }
  const double t2 = now_ms(); st.t_cpu = t2 - t1;
  // 驗證
  const double tg = now_ms();
  run(sl.kv, Batch{h_tok, h_depth, T > 1 ? h_anc : nullptr, T, L, nullptr, use_draft ? 0 : -1}); head(m, f, T, 0, lse, s); sl.swa_hi = std::max(sl.swa_hi, L + T);
  CK(cudaMemcpyAsync(h_val, f.val, T * TOPN * 4, cudaMemcpyDefault, s)); CK(cudaMemcpyAsync(h_idx, f.idx, T * TOPN * 4, cudaMemcpyDefault, s)); if (lse) CK(cudaMemcpyAsync(h_lse, f.lse, T * 4, cudaMemcpyDefault, s)); wt.wait(s, (T - 1) / 16, tg);
  const double t3 = now_ms(); st.t_fwd = t3 - tg;
  // 沿著樹往下走，直到目標模型選的 token 不在樹裡
  int path[128], np = 0, no = 0, cur = 0;
  for (;;) {
    path[np++] = cur; const int tok = pick(h_val + cur * TOPN, h_idx + cur * TOPN, TOPN, L + tree.nd[cur].depth + 1, sp, pen, con); if (con) con->accept(tok); if (pen) pen->add(tok); st.row[no] = cur; out[no++] = tok;
    if (no >= max_out || tok == TOK_EOT || tok == TOK_EOS) break;
    const int c = tree.find(cur, tok); if (c < 0) break; cur = c;
  }
  st.nodes = T; st.accepted = np - 1; bool mv = false; for (int i = 0; i < np; i++) { h_src[i] = path[i]; mv |= path[i] != i; sl.toks.push_back(tree.nd[path[i]].tok); }
  if (mv) op_kv_move(sl.kv, L, h_src, np, s);
  if (use_draft && sl.dn == L) {
    if (prefetch) f.st.feed(P_CTX, [&] { plan_draft_ctx(d, f.st); }, P_BLOCK, [&] { plan_draft_block(m, d, f.st); }, ps); else f.st.off();
    draft_ctx(d, df, f, h_src, np, L, sl.dkv, s); sl.dn = L + np; sl.dhi = std::max(sl.dhi, sl.dn); sl.dlo = std::max(sl.dlo, sl.dhi - DRING); }
  st.t_post = now_ms() - t3; return no;
}
