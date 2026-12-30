#include "draft.h"
#include "packer.h"
#include "prof.h"
#include <vector>
#include <cmath>

void Draft::load(const std::string& dir, cudaStream_t s) {
  const double t0 = now_ms(); SafeTensors st(dir); size_t off = 0; auto mk = [&](Mat& m, int rows, int cols) { m = new_mat(rows, cols, off, true); };
  mk(fc, DM, DL * DM); for (int l = 0; l < DL; l++) { mk(kp[l][0], 2 * CONV_ROWS, DM); mk(qkv[l], DQKV, DM); mk(o[l], DM, QD); mk(kp[l][1], 2 * CONV_ROWS, DM); mk(gu[l], 2 * FF, DM); mk(dn[l], DM, FF); } mk(hp, 2 * DRANK, DM); Wbytes = off; CK(cudaMalloc(&W, Wbytes));
  std::vector<Mat*> all{&fc}; for (int l = 0; l < DL; l++) for (Mat* m : {&kp[l][0], &qkv[l], &o[l], &kp[l][1], &gu[l], &dn[l]}) all.push_back(m); all.push_back(&hp);
  size_t ns = 0; for (Mat* m : all) { m->w = W + m->v; ns += m->g.strips * 2; } float* gs; CK(cudaMalloc(&gs, ns * 4 + 64)); std::vector<float> hg(ns); size_t gp = 0; auto setg = [&](Mat& m, auto f) { m.wgs = gs + gp; for (int i = 0; i < m.g.strips * 2; i++) hg[gp++] = f(i / 2, i & 1); };
  Packer pk(st, (size_t)2 * FF * DM / 2, s); auto g = [&](const std::string& n) { return st.scalar(n + ".weight_scale_2"); }; auto id = [](int i) { return i; };
  uint8_t *qr, *qs; uint16_t* qw; CK(cudaMalloc(&qw, (size_t)CONV_ROWS * DM * 2)); CK(cudaMalloc(&qr, (size_t)2 * CONV_ROWS * DM / 2)); CK(cudaMalloc(&qs, (size_t)2 * CONV_ROWS * DM / 16));
  auto quant = [&](Mat& m, const std::string& n, int rows) { const Tensor& x = st.at(n); if (x.dtype != "BF16" || x.shape[0] != rows || x.shape[1] != DM) DIE("%s 形狀不符", n.c_str()); pk.begin(); uint8_t* b = pk.RW[pk.cur]->p; SafeTensors::read(x, b, 0, x.bytes); const uint16_t* w = (const uint16_t*)b; int mx = 0; for (size_t i = 0; i < x.bytes / 2; i++) mx = std::max(mx, w[i] & 0x7fff);
    const uint32_t u = (uint32_t)mx << 16; float a; memcpy(&a, &u, 4); const float sc = a / (6.f * 440.f); op_quant2(w, rows, DM, sc, qr, qs, s); pk.pack_from(qr, qs, m, 0, m.g.strips, id); setg(m, [&](int, int) { return sc; }); };
  pk.begin(); pk.rd("fc", DM, DL * DM, 0, DM); pk.pack(fc, id); { const float x = g("fc"); setg(fc, [&](int, int) { return x; }); }
  for (int l = 0; l < DL; l++) { const std::string L = "layers." + std::to_string(l) + ".", A = L + "self_attn.", M = L + "mlp.";
    quant(kp[l][0], L + "attention_conv.kernel_projection.weight", CONV_ROWS);
    pk.begin(); pk.rd(A + "q_proj", QD, DM, 0, QD); pk.rd(A + "k_proj", DKV * HD, DM, 0, DKV * HD); pk.rd(A + "v_proj", DKV * HD, DM, 0, DKV * HD); pk.pack(qkv[l], id); { const float q[3] = {g(A + "q_proj"), g(A + "k_proj"), g(A + "v_proj")}; setg(qkv[l], [&](int x, int) { const int r = x * 32; return r < QD ? q[0] : r < QD + DKV * HD ? q[1] : q[2]; }); }
    pk.begin(); pk.rd(A + "o_proj", DM, QD, 0, DM); pk.pack(o[l], id); { const float x = g(A + "o_proj"); setg(o[l], [&](int, int) { return x; }); }
    quant(kp[l][1], L + "mlp_conv.kernel_projection.weight", CONV_ROWS);
    pk.begin(); pk.rd(M + "gate_proj", FF, DM, 0, FF); pk.rd(M + "up_proj", FF, DM, 0, FF); pk.pack(gu[l], [](int i) { return (i & 16 ? FF : 0) + (i >> 5) * 16 + (i & 15); }); { const float a = g(M + "gate_proj"), b = g(M + "up_proj"); setg(gu[l], [&](int, int h) { return h ? b : a; }); }
    pk.begin(); pk.rd(M + "down_proj", DM, FF, 0, DM); pk.pack(dn[l], id); { const float x = g(M + "down_proj"); setg(dn[l], [&](int, int) { return x; }); } }
  quant(hp, "candidate_selector.hidden_projection.weight", DRANK); CK(cudaMemcpy(gs, hg.data(), ns * 4, cudaMemcpyHostToDevice)); uint8_t* rp = pk.buf();
  { std::vector<std::pair<uint16_t**, std::string>> v{{&hnorm, "hidden_norm.weight"}, {&nfinal, "norm.weight"}}; for (int l = 0; l < DL; l++) { const std::string L = "layers." + std::to_string(l) + "."; v.push_back({&nin[l], L + "input_layernorm.weight"}); v.push_back({&npost[l], L + "post_attention_layernorm.weight"}); v.push_back({&wq[l], L + "self_attn.q_norm.weight"}); v.push_back({&wk[l], L + "self_attn.k_norm.weight"}); v.push_back({&base[l][0], L + "attention_conv.base_kernel"}); v.push_back({&base[l][1], L + "mlp_conv.base_kernel"}); }
    size_t n = 0; for (auto& [p, k] : v) n += (st.at(k).bytes + 63) & ~63ull; uint8_t* N; CK(cudaMalloc(&N, n)); size_t o_ = 0; for (auto& [p, k] : v) { if (st.at(k).dtype != "BF16") DIE("%s 不是 bf16", k.c_str()); st.read(k, rp + o_); *p = (uint16_t*)(N + o_); o_ += (st.at(k).bytes + 63) & ~63ull; } CK(cudaMemcpy(N, rp, n, cudaMemcpyHostToDevice)); }
  for (auto& [p, k] : std::vector<std::pair<uint16_t**, std::string>>{{&pred, "candidate_selector.predecessor_codebook"}, {&succ, "candidate_selector.successor_codebook"}}) { const Tensor& x = st.at(k); if (x.bytes != (size_t)VOCAB * DRANK * 2 || x.bytes > pk.cap()) DIE("codebook 大小不符"); CK(cudaMalloc(p, x.bytes)); SafeTensors::read(x, rp, 0, x.bytes); CK(cudaMemcpy(*p, rp, x.bytes, cudaMemcpyHostToDevice)); }
  CK(cudaStreamSynchronize(s)); cudaFree(qw); cudaFree(qr); cudaFree(qs); fprintf(stderr, "[draft] drafter 載入完成：%.2f GB，%.1f 秒\n", Wbytes / 1e9, (now_ms() - t0) / 1e3);
}
void DraftFwd::init(int T) {
  Tctx = T; const size_t t = std::max(128, (T + 127) / 128 * 128); auto al = [](auto& p, size_t n) { CK(cudaMalloc(&p, (n + 4095) & ~4095ull)); }; auto rows = [&](int np) { return std::max((size_t)np * PTS, t); };
  al(h, rows(NP_FC) * DM * 2); al(xn, (size_t)DBLOCK * DM * 2); al(coef, (size_t)NP_KP * PTS * 2 * CONV_ROWS * 2); al(y, rows(NP_DQKV) * DQKV * 2); al(oo, (size_t)std::max(NP_O, NP_DN) * PTS * DM * 2); al(ff, (size_t)DBLOCK * FF * 2); al(hid, (size_t)NP_HP * PTS * 2 * DRANK * 2);
  al(part, (size_t)MAXSPLIT * DBLOCK * QD * 2); al(sum, (size_t)MAXSPLIT * DBLOCK * NH * 4); al(c1, (size_t)DBLOCK * 2 * CONV_G * 4); al(qp, (size_t)DBLOCK / 4 * DKV * QPB);
  al(A, std::max(a4_bytes(t, 32, DL * DM, ND16), a4_bytes(32, 32, FF, ND16))); al(ags, t * 4); al(score, 15 * 256 * 4); al(cand, 15 * 16 * 4); al(rope, t * 64 * 8);
  al(depth, t * 4); std::vector<int> d(t); for (size_t i = 0; i < t; i++) d[i] = i; CK(cudaMemcpy(depth, d.data(), t * 4, cudaMemcpyHostToDevice));
}
void plan_draft_ctx(const Draft& d, Stream& st) { st.mat(d.fc); for (int l = 0; l < DL; l++) st.rows(d.qkv[l], QD / 32 / SG); }
void plan_draft_block(const Model& m, const Draft& d, Stream& st) { for (int l = 0; l < DL; l++) for (const Mat* w : {&d.kp[l][0], &d.qkv[l], &d.o[l], &d.kp[l][1], &d.gu[l], &d.dn[l]}) st.mat(*w); st.mat(d.hp); st.mat(m.head); }
void draft_ctx(const Draft& d, DraftFwd& f, Fwd& t, const int* src, int n, int64_t P0, const DraftKV& kv, cudaStream_t s) {
  if (n > f.Tctx) DIE("context 過長"); const int MB = fwd_mb(n); Stream& st = t.st; op_digits_cat(t.aux, DL, DM, src, f.A, f.ags, n, MB, s);
  { MMArgs a = mm_args(d.fc, f.A, f.ags, n, MB, f.h, DM); a.prog = st.p(); a.v = st.use(d.fc.g.bytes()); const int np = mm(a, ND16, E_F16, s); op_norm_in(f.h, np, d.hnorm, 0, f.A, f.ags, n, MB, s); } op_rope(f.depth, P0, n, f.rope, s); PROF("d_fc");
  for (int l = 0; l < DL; l++) { MMArgs a = mm_args(d.qkv[l], f.A, f.ags, n, MB, f.y, DQKV); a.g0 = QD / 32 / SG; a.v = st.use_rows(d.qkv[l], a.g0); const int np = mm(a, ND16, E_F16, s); op_d_qprep(f.y, np, kv.layer[l], P0, n, f.rope, d.wq[l], d.wk[l], nullptr, s); } PROF("d_ctx_kv");
}
void draft_block(const Model& m, const Draft& d, DraftFwd& f, Fwd& t, int anchor, int64_t P, int64_t lo, const DraftKV& kv, cudaStream_t s) {
  constexpr int T = DBLOCK; Stream& st = t.st; auto go = [&](const Mat& w, void* out, int ldo, Epi e = E_F16) { MMArgs a = mm_args(w, f.A, f.ags, T, 32, out, ldo); a.prog = st.p(); a.v = st.use(w.g.bytes()); return mm(a, ND16, e, s); };
  op_rope(f.depth, P, T, f.rope, s); op_d_start(m.E, m.ES, m.Egs, anchor, f.h, d.nin[0], f.xn, f.A, f.ags, s); PROF("d_start");
  for (int l = 0; l < DL; l++) {
    go(d.kp[l][0], f.coef, 2 * CONV_ROWS); PROF("d_kp"); op_d_conv0(f.xn, d.base[l][0], f.coef, f.c1, f.A, f.ags, s); PROF("d_conv");
    const int np = go(d.qkv[l], f.y, DQKV); PROF("d_qkv"); op_d_qprep(f.y, np, kv.layer[l], P, T, f.rope, d.wq[l], d.wk[l], f.qp, s); PROF("d_qprep"); { DAttnArgs a{f.qp, kv.layer[l], P, std::max(lo, P + DBLOCK - SWA), 0, f.part, f.sum}; op_d_attn(a, f.A, f.ags, s); } PROF("d_attn");
    go(d.o[l], f.oo, DM); PROF("d_o"); op_d_conv1(f.oo, d.base[l][0], f.c1, f.h, d.npost[l], f.xn, f.A, f.ags, s); PROF("d_conv");
    go(d.kp[l][1], f.coef, 2 * CONV_ROWS); PROF("d_kp"); op_d_conv0(f.xn, d.base[l][1], f.coef, f.c1, f.A, f.ags, s); PROF("d_conv");
    go(d.gu[l], f.ff, FF, E_SWF16); PROF("d_gate_up"); op_digits(f.ff, FF, f.A, f.ags, T, 32, s); PROF("d_digits"); go(d.dn[l], f.oo, DM); PROF("d_down");
    op_d_conv1(f.oo, d.base[l][1], f.c1, f.h, l + 1 < DL ? d.nin[l + 1] : d.nfinal, f.xn, f.A, f.ags, s); PROF("d_conv");
  }
  go(d.hp, f.hid, 2 * DRANK); PROF("d_sel"); head_raw(m, t, f.A, f.ags, T, s); PROF("d_head"); op_d_edges(t.idx, t.val, f.hid, d.pred, d.succ, anchor, f.score, f.cand, s); PROF("d_sel");
}
