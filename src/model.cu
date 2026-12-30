#include "model.h"
#include "prof.h"
#include "packer.h"
#include <vector>
#include <cstring>

Prof g_prof;
void prof_print() { std::map<std::string, std::pair<double, int>> a; double tot = 0; for (size_t i = 1; i < g_prof.ev.size(); i++) { float ms; CK(cudaEventElapsedTime(&ms, g_prof.ev[i - 1].second, g_prof.ev[i].second)); auto& x = a[g_prof.ev[i].first]; x.first += ms; x.second++; tot += ms; }
  if (const char* w = getenv("PROFSEQ")) { int n = 0; for (size_t i = 1; i < g_prof.ev.size() && n < 120; i++) if (!strcmp(g_prof.ev[i].first, w)) { float ms; CK(cudaEventElapsedTime(&ms, g_prof.ev[i - 1].second, g_prof.ev[i].second)); printf("%.0f ", ms * 1000); n++; } printf("\n"); }
  for (auto& [k, v] : a) printf("  %-12s %8.3f ms  %5.1f%%  %4d 次，每次 %.1f us\n", k.c_str(), v.first, 100 * v.first / tot, v.second, 1000 * v.first / v.second); printf("  合計 %.3f ms\n", tot); }

// ---------------------------------------------------------------- 權重串流
void Stream::rows(const Mat& m, int g0) { const Geo& g = m.g; const int c = (int)(pad((size_t)(g.G - g0) * CELL) / FCH); segs.push_back({pv, m.w + (size_t)g0 * CELL, (size_t)g.G * CELL, c, -1}); pv += (size_t)c * FCH * g.K; }
uint64_t Stream::use_rows(const Mat& m, int g0) { const uint64_t r = v; v += pad((size_t)(m.g.G - g0) * CELL) * m.g.K; return r; }
void Stream::ring(const KVRef& k, int64_t lo, int64_t hi) { for (int h = 0; h < k.heads; h++) for (int64_t b = lo >> 6, e = (hi + 63) >> 6; b < e;) { const int64_t i = b & (k.blocks - 1), n = std::min<int64_t>(e - b, k.blocks - i); raw(k.base + h * k.hs + i * k.bs, (size_t)n * k.bs); b += n; } }
void Stream::kv(const KVRef& k, int64_t tokens, int splits) { segs.push_back({pv, k.base, k.hs, (int)((tokens + 63) / 64), splits}); pv += kv_bytes(tokens, splits); }

Mat new_mat(int rows, int cols, size_t& off, bool split) { Mat m; m.g = make_geo(rows / 32, cols / 64, split ? k_splits(rows / 32, cols / 64) : 1); m.v = off; off += Stream::pad(m.g.bytes()); return m; }
MMArgs mm_args(const Mat& w, const uint8_t* A, const float* ags, int T, int MB, void* out, int ldo) { MMArgs a{}; a.W = w.w; a.wgs = w.wgs; a.g = w.g; a.A = A; a.ags = ags; a.T = T; a.MB = MB; a.out = out; a.ldo = ldo; a.w1 = w.g.waves(); return a; }

void Model::load(const std::string& dir, cudaStream_t s) {
  const double t0 = now_ms(); SafeTensors st(dir); const std::string P = "model.language_model.";
  // 1. 依使用順序配置
  size_t off = 0; for (int l = 0; l < NL; l++) { nreg[l] = (uint8_t*)off; off += NREG; qkvg[l] = new_mat(QKVG, DM, off, true); o[l] = new_mat(DM, QD, off, true); gu[l] = new_mat(2 * FF, DM, off, true); dn[l] = new_mat(DM, FF, off, true); }
  head = new_mat(VOCAB, DM, off, true); Wbytes = off; CK(cudaMalloc(&W, Wbytes));
  if (qkvg[0].g.n != NP_QKVG || o[0].g.n != NP_O || dn[0].g.n != NP_DN || gu[0].g.n != 1 || gu[0].g.waves() != 1 || head.g.gw != HEAD_GW) DIE("矩陣切法與編譯期常數不符");
  // 2. 每條 strip 的 global scale
  size_t ns = 0; auto each = [&](auto f) { for (int l = 0; l < NL; l++) { f(qkvg[l]); f(o[l]); f(gu[l]); f(dn[l]); } f(head); }; each([&](Mat& m) { m.w = W + m.v; ns += m.g.strips * 2; });
  float* gs; CK(cudaMalloc(&gs, ns * 4 + 64)); std::vector<float> hg(ns); size_t gp = 0; auto setg = [&](Mat& m, auto f) { m.wgs = gs + gp; for (int i = 0; i < m.g.strips * 2; i++) hg[gp++] = f(i / 2, i & 1); };
  // 3. 讀檔、重排
  Packer pk(st, (size_t)2 * FF * DM / 2, s); auto begin = [&] { pk.begin(); }; auto rd = [&](const std::string& n, int rows, int cols, size_t row0, int nrows) { pk.rd(n, rows, cols, row0, nrows); };
  auto id = [](int i) { return i; };
  for (int l = 0; l < NL; l++) {
    const std::string A = P + "layers." + std::to_string(l) + ".self_attn.", M = P + "layers." + std::to_string(l) + ".mlp."; auto g = [&](const std::string& n) { return st.scalar(n + ".weight_scale_2"); };
    begin(); rd(A + "q_proj", QD, DM, 0, QD); rd(A + "k_proj", KD, DM, 0, KD); rd(A + "v_proj", KD, DM, 0, KD); rd(A + "gate_proj", QD, DM, 0, QD); pk.pack(qkvg[l], id);
    { const float q[4] = {g(A + "q_proj"), g(A + "k_proj"), g(A + "v_proj"), g(A + "gate_proj")}; setg(qkvg[l], [&](int x, int) { int row = x * 32; return row < QD ? q[0] : row < QD + KD ? q[1] : row < QD + 2 * KD ? q[2] : q[3]; }); }
    begin(); rd(A + "o_proj", DM, QD, 0, DM); pk.pack(o[l], id); { const float x = g(A + "o_proj"); setg(o[l], [&](int, int) { return x; }); }
    begin(); rd(M + "gate_proj", FF, DM, 0, FF); rd(M + "up_proj", FF, DM, 0, FF); pk.pack(gu[l], [](int i) { return (i & 16 ? FF : 0) + (i >> 5) * 16 + (i & 15); }); { const float a = g(M + "gate_proj"), b = g(M + "up_proj"); setg(gu[l], [&](int, int h) { return h ? b : a; }); }
    begin(); rd(M + "down_proj", DM, FF, 0, DM); pk.pack(dn[l], id); { const float x = g(M + "down_proj"); setg(dn[l], [&](int, int) { return x; }); }
    ff_gs[l] = 2.f * st.scalar(M + "down_proj.input_scale");  // 比校準上限多留一倍；實測區塊下溢的能量比例 < 1e-5
  }
  { // lm_head：strip 依 id mod 17 重新排序，讓第一波成為整個詞表的均勻抽樣
    const int hs = head.g.strips; std::vector<int> ord; for (int k = 0; k < 17; k++) for (int i = k; i < hs; i += 17) ord.push_back(i); std::vector<int> ids(hs); for (int i = 0; i < hs; i++) ids[i] = ord[i] * 32; CK(cudaMalloc(&head_ids, hs * 4)); CK(cudaMemcpy(head_ids, ids.data(), hs * 4, cudaMemcpyHostToDevice));
    const Tensor &a = st.at("lm_head.weight"), &b = st.at("lm_head.weight_scale"); const float x = st.scalar("lm_head.weight_scale_2"); setg(head, [&](int, int) { return x; }); Pinned full(a.bytes), fs(b.bytes); SafeTensors::read(a, full.p, 0, a.bytes); SafeTensors::read(b, fs.p, 0, b.bytes);
    const int hw = HEAD_GW * SG; for (int s0 = 0; s0 < hs; s0 += hw) { begin(); pk.pack_from(full.p, fs.p, head, s0, std::min(hw, hs - s0), [&](int i) { return ids[s0 + i / 32] + (i & 31); }); } CK(cudaStreamSynchronize(s)); }
  CK(cudaMemcpy(gs, hg.data(), ns * 4, cudaMemcpyHostToDevice)); uint8_t* rp = pk.buf(); const size_t rn = pk.cap();
  { const Tensor &a = st.at(P + "embed_tokens.weight"), &b = st.at(P + "embed_tokens.weight_scale"); CK(cudaMalloc(&E, a.bytes)); CK(cudaMalloc(&ES, b.bytes)); Egs = st.scalar(P + "embed_tokens.weight_scale_2");
    for (size_t i = 0; i < a.bytes; i += rn) { size_t n = std::min(rn, a.bytes - i); SafeTensors::read(a, rp, i, n); CK(cudaMemcpy(E + i, rp, n, cudaMemcpyHostToDevice)); } SafeTensors::read(b, rp, 0, b.bytes); CK(cudaMemcpy(ES, rp, b.bytes, cudaMemcpyHostToDevice)); }
  // 第 l 層的 nreg：這一層的三個 norm、下一層的輸入 norm（最後一層為最終 norm）；第 0 層另加自己的輸入 norm
  for (int l = 0; l < NL; l++) { nreg[l] += (size_t)W; int k = 0; auto nx = [&](const std::string& n) { auto& x = st.at(n); if (x.dtype != "BF16" || x.bytes != DM * 2) DIE("%s 不是 bf16 norm", n.c_str()); SafeTensors::read(x, rp, 0, x.bytes); uint16_t* d = (uint16_t*)nreg[l] + (size_t)k++ * DM; CK(cudaMemcpy(d, rp, x.bytes, cudaMemcpyHostToDevice)); return d; };
    const std::string L = P + "layers." + std::to_string(l) + ".", X = P + "layers." + std::to_string(l + 1) + "."; npa[l] = nx(L + "post_attention_layernorm.weight"); npre[l] = nx(L + "pre_feedforward_layernorm.weight"); npost[l] = nx(L + "post_feedforward_layernorm.weight");
    if (l + 1 < NL) nin[l + 1] = nx(X + "input_layernorm.weight"); else nfinal = nx(P + "norm.weight"); if (!l) nin[0] = nx(L + "input_layernorm.weight"); }
  fprintf(stderr, "[model] 目標模型載入完成：%.2f GB，%.1f 秒\n", Wbytes / 1e9, (now_ms() - t0) / 1e3);
}

void Fwd::init(int T) {
  Tmax = T; const size_t t = (T + 127) / 128 * 128; auto al = [](auto& p, size_t n) { CK(cudaMalloc(&p, (n + 4095) & ~4095ull)); }; auto rows = [&](int np) { return std::max((size_t)np * PTS, t); };
  al(h, t * DM * 2); al(y, rows(NP_QKVG) * QKVG * 2); al(gate, t * QD * 2); al(oo, rows(std::max(NP_O, NP_DN)) * DM * 2); al(part, (size_t)PROWS * QD * 2); al(sum, (size_t)PROWS * NH * 4); al(qp, t * NKV * QPB);
  al(A, std::max(a4_bytes(t, 32, DM, ND16), a4_bytes(t, 32, QD, ND16))); al(F, a4_bytes(t, 32, FF, 1)); al(ags, t * 4); al(rope, t * 64 * 8);
  for (int i = 0; i < DL; i++) al(aux[i], t * DM * 2); al(l0, (size_t)HT * HEAD_GW * SG * 32 * 4); al(thr, HT * 4); al(val, HT * TOPN * 4); al(idx, HT * TOPN * 4); al(lse, HT * 4);
  ho = HeadOut{nullptr, thr, nullptr, nullptr, nullptr, nullptr, CAP}; al(ho.cnt, HT * 4); al(ho.cv, (size_t)HT * CAP * 4); al(ho.ci, (size_t)HT * CAP * 4); al(ho.z, HT * 4); al(st.prog, 256); CK(cudaMemset(st.prog, 0, 256));
}
static int64_t swa_lo(int64_t L) { return std::max<int64_t>(0, L - SWA + 1); }
int fwd_mb(int T) { return T <= 32 ? 32 : T <= 64 ? 64 : T <= 96 ? 96 : 128; }

void plan_forward(const Model& m, Stream& st, const TextKV& kv, int64_t L, int T) {
  for (int l = 0; l < NL; l++) { st.raw(m.nreg[l], Model::NREG); st.mat(m.qkvg[l]); if (is_global(l)) st.kv(kv.layer[l], L + T, attn_splits(L, T, 0, true)); else st.ring(kv.layer[l], swa_lo(L), L + T); st.mat(m.o[l]); st.mat(m.gu[l]); st.mat(m.dn[l]); } st.mat(m.head);
}
void plan_first(const Model& m, Stream& st) { st.raw(m.nreg[0], Model::NREG); st.mat(m.qkvg[0]); st.mat(m.o[0]); st.mat(m.gu[0]); }
void forward(const Model& m, Fwd& f, const TextKV& kv, const Batch& b, cudaStream_t s) {
  const int T = b.T, MB = fwd_mb(T); if (T > f.Tmax) DIE("T 超過暫存區"); Stream& st = f.st;
  auto args = [&](const Mat& w, const uint8_t* A, const float* ags, float agc, void* out, int ldo, float ogs) { MMArgs a = mm_args(w, A, ags, T, MB, out, ldo); a.agc = agc; a.ogs = ogs; a.prog = st.p(); a.v = st.use(w.g.bytes()); return a; };
  PROF("start"); op_rope(b.depth, b.L, T, f.rope, s); op_embed(m.E, m.ES, m.Egs, b.tok, f.h, m.nin[0], f.A, f.ags, T, MB, b.mm, s); PROF("embed");
  for (int l = 0; l < NL; l++) {
    const bool g = is_global(l), last = l == NL - 1; st.use(Model::NREG); int np = mm(args(m.qkvg[l], f.A, f.ags, 0, f.y, QKVG, 0), ND16, E_F16, s); PROF("qkvg");
    op_qprep(f.y, np, kv.layer[l], b.L, T, f.rope, f.qp, f.gate, s); PROF("qprep");
    AttnArgs a{f.qp, kv.layer[l], b.L, T, g ? 0 : SWA, b.depth, b.anc, f.part, f.sum, g ? st.p() : nullptr, st.v, 0, 0, 0}; op_attn(a, s); st.use(g ? Stream::kv_bytes(b.L + T, a.splits) : Stream::ring_bytes(swa_lo(b.L), b.L + T, NKV)); PROF(g ? "attn_global" : "attn_swa");
    op_attn_out(a, f.gate, f.A, f.ags, MB, s); PROF("attn_out"); np = mm(args(m.o[l], f.A, f.ags, 0, f.oo, DM, 0), ND16, E_F16, s); PROF("o_proj");
    op_post_attn(f.oo, np, f.h, m.npa[l], m.npre[l], f.A, f.ags, T, MB, s); PROF("post_attn");
    mm(args(m.gu[l], f.A, f.ags, 0, f.F, FF, 1.f / m.ff_gs[l]), 1, E_SWIGLU, s); PROF("gate_up"); np = mm(args(m.dn[l], f.F, nullptr, m.ff_gs[l], f.oo, DM, 0), 1, E_F16, s); PROF("down");
    uint16_t* aux = nullptr; if (b.aux_off >= 0) for (int i = 0; i < DL; i++) if (AUX_LAYER[i] == l) aux = f.aux[i] + (size_t)b.aux_off * DM;
    op_post_ffn(f.oo, np, f.h, m.npost[l], last ? m.nfinal : m.nin[l + 1], last ? 0 : 1, f.A, f.ags, aux, T, MB, s); PROF("post_ffn");
  }
}
// 對一組（最多 128 個）已量化的 hidden 計算 top-64，結果在 f.val/f.idx/f.lse；cap=false 時不套輸出倍率與 softcap（drafter 用）
static void head_run(const Model& m, Fwd& f, const uint8_t* A, const float* ags, int n, int MB, bool want_z, bool cap, cudaStream_t s) {
  const Mat& w = m.head; HeadOut h = f.ho; h.ids = m.head_ids; if (!want_z) h.z = nullptr; constexpr int n0 = HEAD_GW * SG * 32;  // 第一波是整個詞表的均勻抽樣
  MMArgs a = mm_args(w, A, ags, n, MB, f.l0, n0); a.prog = f.st.p(); a.v = f.st.use(w.g.bytes()); a.w1 = 1; mm(a, ND16, E_F32, s); PROF("head_first"); op_head_thr(f.l0, n0, h, f.thr, n, s); PROF("head_thr");
  a.w0 = 1; a.w1 = w.g.waves(); a.out = nullptr; a.h = h; mm(a, ND16, E_HEAD, s); PROF("head_rest"); op_head_final(h, n, f.val, f.idx, f.lse, cap, s); PROF("head_final");
}
void head(const Model& m, Fwd& f, int T, int g, bool want_z, cudaStream_t s) { const int MB = fwd_mb(T); head_run(m, f, f.A + (size_t)g * (DM / 64) * ND16 * (MB / 32) * BLK, f.ags + g * MB, std::min(MB, T - g * MB), MB, want_z, true, s); }
// 只算 f.A 第 0 列（prefill 的最後一個 token）
void head_one(const Model& m, Fwd& f, cudaStream_t s) { head_run(m, f, f.A, f.ags, 1, 32, true, true, s); }
void head_raw(const Model& m, Fwd& f, const uint8_t* A, const float* ags, int n, cudaStream_t s) { head_run(m, f, A, ags, n, fwd_mb(n), false, false, s); }
#define MTS(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
#define DECL(n) void mm_mt##n(const MMArgs&, int, Epi, cudaStream_t);
MTS(DECL)
// 每 16 個 token 一級，各自一份 kernel。activation 的排列由 MB 決定（每個 digit 有 MB/32 塊，每塊 32 個 token）；同一塊只用前半也可以，但塊數必須相符
int mm(const MMArgs& a, int ND, Epi e, cudaStream_t s) {
  static void (*const fn[8])(const MMArgs&, int, Epi, cudaStream_t) = {mm_mt1, mm_mt2, mm_mt3, mm_mt4, mm_mt5, mm_mt6, mm_mt7, mm_mt8};
  fn[std::min(8, std::max((a.T + 15) / 16, a.MB / 16 - 1)) - 1](a, ND, e, s); return a.T <= PTS ? a.g.n : 1;
}
