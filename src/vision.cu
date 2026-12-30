#include "vision.h"
#include "waiter.h"
#include "packer.h"
#include "prof.h"
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

static int qkv_row(int r) {  // 重排後第 r 列對應的原始列（q、k、v 依序相接）
  const int st = r >> 5, sec = st / 48, h = st % 48 / 3, s = st % 3, n = (r & 31) >> 3, c = r & 7; return sec * VD + h * VHD + (sec < 2 ? s * 16 + (n & 1) * 8 + c + (n >> 1) * 48 : s * 32 + (r & 31));
}
void Vision::load(const std::string& dir, cudaStream_t s) {
  const double t0 = now_ms(); SafeTensors st(dir); const std::string P = "model.vision_tower."; if (!st.has(P + "ln_pre.weight")) return;
  auto al = [&](auto& p, size_t n) { n = (n + 4095) & ~4095ull; CK(cudaMalloc(&p, n)); bytes += n; }; uint8_t* W8; const size_t S1 = (size_t)VD / 32 * (VD / 128) * VBLK, S2 = (size_t)VD / 32 * (VFF / 128) * VBLK, SF = make_geo(VFF / 32, VD / 64, 1).bytes(); al(W8, VLAY * (S1 * 4 + S2 + SF));
  struct Vec { float** p; std::string n; int len; }; std::vector<Vec> vs; std::vector<float> hv; std::vector<size_t> off; float* V;
  Packer pk(st, 16 << 20, s); auto check = [&](const std::string& n, const char* dt, std::vector<int64_t> sh) -> const Tensor& { const Tensor& t = st.at(n); if (t.dtype != dt || t.shape != sh) DIE("%s 格式不符", n.c_str()); return t; };
  auto rd8 = [&](const std::string& n, int rows, int cols) { const Tensor &w = check(n + ".weight", "F8_E4M3", {rows, cols}), &c = check(n + ".weight_scale_inv", "U8", {rows, cols / 32}); SafeTensors::read(w, pk.RW[pk.cur]->p + pk.r, 0, w.bytes); SafeTensors::read(c, pk.SC[pk.cur]->p + pk.c, 0, c.bytes); pk.r += w.bytes; pk.c += c.bytes; };
  auto pack8 = [&](uint8_t* dst, int rows, int cols, auto f) { int* m = pk.maps[pk.cur]; for (int i = 0; i < rows; i++) m[i] = f(i); op_vpack8(pk.RW[pk.cur]->p, pk.SC[pk.cur]->p, m, cols, dst, rows / 32, s); CK(cudaEventRecord(pk.ev[pk.cur], s)); };
  auto id = [](int i) { return i; }; std::vector<uint16_t> tmpv; auto addv = [&](float*& p, const std::string& n, int len) { const Tensor& t = check(n, "BF16", {len}); tmpv.resize(len); SafeTensors::read(t, tmpv.data(), 0, t.bytes); off.push_back(hv.size()); vs.push_back({&p, n, len}); for (uint16_t x : tmpv) { const uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); hv.push_back(f); } };
  std::vector<float> gs(VLAY); float* dgs; al(dgs, (size_t)VLAY * (VFF / 32) * 2 * 4); std::vector<float> hgs;
  for (int l = 0; l < VLAY; l++) { const std::string L = P + "layers." + std::to_string(l) + ".", A = L + "attn."; uint8_t* w = W8 + l * (S1 * 4 + S2 + SF); qkv[l] = w; wo[l] = w + 3 * S1; f1[l] = Mat{w + 4 * S1, dgs + l * (VFF / 32) * 2, make_geo(VFF / 32, VD / 64, 1), 0}; f2[l] = w + 4 * S1 + SF;
    pk.begin(); for (const char* n : {"q_proj", "k_proj", "v_proj"}) rd8(A + n, VD, VD); pack8(qkv[l], 3 * VD, VD, qkv_row);
    pk.begin(); rd8(A + "proj", VD, VD); pack8(wo[l], VD, VD, id);
    pk.begin(); pk.rd(L + "mlp.fc1", VFF, VD, 0, VFF); pk.pack(f1[l], id); hgs.insert(hgs.end(), (VFF / 32) * 2, st.scalar(L + "mlp.fc1.weight_scale_2"));
    pk.begin(); rd8(L + "mlp.fc2", VD, VFF); pack8(f2[l], VD, VFF, id);
    float* skip[3]; const size_t q0 = hv.size(); addv(bq[l], A + "q_proj.bias", VD); addv(skip[0], A + "k_proj.bias", VD); addv(skip[1], A + "v_proj.bias", VD); { std::vector<float> t(hv.begin() + q0, hv.end()); for (int i = 0; i < 3 * VD; i++) hv[q0 + i] = t[qkv_row(i)]; } vs[vs.size() - 1].p = vs[vs.size() - 2].p = nullptr;
    addv(bo[l], A + "proj.bias", VD); addv(b1[l], L + "mlp.fc1.bias", VFF); addv(b2[l], L + "mlp.fc2.bias", VD); addv(n1w[l], L + "norm1.weight", VD); addv(n1b[l], L + "norm1.bias", VD); addv(n2w[l], L + "norm2.weight", VD); addv(n2b[l], L + "norm2.bias", VD); }
  addv(prew, P + "ln_pre.weight", VD); addv(preb, P + "ln_pre.bias", VD); addv(postw, P + "ln_post.weight", VD); addv(postb, P + "ln_post.bias", VD);
  al(V, hv.size() * 4); CK(cudaMemcpy(V, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice)); for (size_t i = 0; i < vs.size(); i++) if (vs[i].p) *vs[i].p = V + off[i]; CK(cudaMemcpy(dgs, hgs.data(), hgs.size() * 4, cudaMemcpyHostToDevice));
  auto mat16 = [&](uint16_t*& p, const std::string& n, int rows, int cols, int K, int fold) { const Tensor& t = check(n, "BF16", {rows, cols}); al(p, (size_t)rows * K * 2); const int step = 512; for (int r = 0; r < rows; r += step) { const int m = std::min(step, rows - r); pk.begin(); SafeTensors::read(t, pk.RW[pk.cur]->p, (size_t)r * cols * 2, (size_t)m * cols * 2); op_vpack16((const uint16_t*)pk.RW[pk.cur]->p, m, cols, K, fold, p + (size_t)r * K, s); CK(cudaEventRecord(pk.ev[pk.cur], s)); } };
  mat16(pe, P + "patch_embedder.patch_embedding.weight", VD, 2 * VPX, VPK, 1); mat16(a1, "model.vision_adapter.fc1.weight", VA2, VA1, VA1, 0); mat16(a2, "model.vision_adapter.fc2.weight", VA2, VA2, VA2, 0); mat16(pj, "model.vision_projection.weight", DM, VA2, VA2, 0);
  { const Tensor& t = check(P + "patch_embedder.position_embedding_table.weight", "BF16", {1024, VD}); al(tab, t.bytes); uint8_t* b = pk.buf(); SafeTensors::read(t, b, 0, t.bytes); CK(cudaMemcpy(tab, b, t.bytes, cudaMemcpyHostToDevice)); }
  CK(cudaStreamSynchronize(s)); ok = true; fprintf(stderr, "[vision] 視覺編碼器載入完成：%.2f GB，%.1f 秒\n", bytes / 1e9, (now_ms() - t0) / 1e3);
}

namespace { struct Plan { size_t x, o, q, a, b, ff, ags, rope, m1, m2, m3, pos, dst, idx, wt, it, total; };
Plan plan(int N, int chunk) {
  Plan p; const int M = (N + VMB - 1) / VMB * VMB, C = std::min(M, chunk), Tk = (N / 4 + VMB - 1) / VMB * VMB; size_t t = 0; auto a = [&](size_t n) { const size_t r = t; t += (n + 255) & ~255ull; return r; };
  p.x = a((size_t)M * VD * 2); p.o = a((size_t)M * VD * 2); p.b = a(std::max(a8_bytes(C, VD), a4_bytes(C, VMB, VD, 2))); p.q = a((size_t)M * 3 * VD * 2); p.a = a(std::max(a8_bytes(M, VD), a16_bytes(M, VPK))); p.ff = a(a8_bytes(C, VFF)); p.ags = a((size_t)M * 4); p.rope = a((size_t)M * 48 * 8);
  p.m1 = a(a16_bytes(Tk, VA1)); p.m2 = a(a16_bytes(Tk, VA2)); p.m3 = a((size_t)Tk * DM * 2); p.pos = a((size_t)M * 4); p.dst = a((size_t)M * 4); p.idx = a((size_t)M * 16); p.wt = a((size_t)M * 16); p.it = a((size_t)(M / 32 + 512) * 2 * 16); p.total = t; return p;
} }
size_t Vision::temp_bytes(int n) { return plan(n, 1024).total; }
void Vision::release() { if (tmp) cudaFree(tmp); if (hbuf) cudaFreeHost(hbuf); tmp = hbuf = nullptr; cap = 0; }

void Vision::encode(const uint8_t* img, int gh, int gw, uint16_t* out, cudaStream_t s) {
  const int N = gh * gw, Np = (N + 31) & ~31, Tk = N / 4; if (!ok || (gh & 1) || (gw & 1) || N < 4) DIE("影像格數不合法"); mlp_chunk = std::max(VMB, mlp_chunk / VMB * VMB); const Plan p = plan(N, mlp_chunk);
  if (N > cap) { CK(cudaStreamSynchronize(s)); release(); CK(cudaMalloc(&tmp, p.total)); CK(cudaHostAlloc(&hbuf, p.total - p.pos, 0)); cap = N; } else CK(cudaStreamSynchronize(s));
  uint8_t *D = tmp, *H = hbuf - p.pos; int *pos = (int*)(H + p.pos), *dst = (int*)(H + p.dst); int4 *idx = (int4*)(H + p.idx), *it = (int4*)(H + p.it); float4* wt = (float4*)(H + p.wt);
  // 位置表雙線性內插：超出邊界的取樣點權重為 0
  struct Ax { int a, b; float wa, wb; }; auto axis = [](int G) { std::vector<Ax> v(G); for (int i = 0; i < G; i++) { const float g = (i + 0.5f) * (32.f / G) - 0.5f; const int f = (int)floorf(g); const float r = g - f; v[i] = {std::clamp(f, 0, 31), std::clamp(f + 1, 0, 31), f >= 0 && f < 32 ? 1 - r : 0.f, f + 1 >= 0 && f + 1 < 32 ? r : 0.f}; } return v; };
  const auto ay = axis(gh), ax = axis(gw); std::vector<int4> wi, fi; int n = 0;
  for (int wy = 0; wy < gh; wy += 32) for (int wx = 0; wx < gw; wx += 32) { const int n0 = n; if (n0 & 31) DIE("視窗未對齊");
    for (int y = wy; y < std::min(gh, wy + 32); y++) for (int x = wx; x < std::min(gw, wx + 32); x++, n++) { pos[n] = y << 16 | x; dst[n] = ((y >> 1) * (gw >> 1) + (x >> 1)) * 4 + (y & 1) * 2 + (x & 1); const Ax &a = ay[y], &b = ax[x]; idx[n] = make_int4(a.a * 32 + b.a, a.a * 32 + b.b, a.b * 32 + b.a, a.b * 32 + b.b); wt[n] = make_float4(a.wa * b.wa, a.wa * b.wb, a.wb * b.wa, a.wb * b.wb); }
    for (int q = n0 / 32; q < (n + 31) / 32; q += 8) wi.push_back(make_int4(q, std::min(8, (n + 31) / 32 - q), n0 / 16, (n + 15) / 16)); }
  for (int q = 0; q < Np / 32; q += 8) fi.push_back(make_int4(q, std::min(8, Np / 32 - q), 0, (N + 15) / 16));
  if (wi.size() + fi.size() > (size_t)(N / 32 + 512) * 2) DIE("視窗過多"); std::copy(wi.begin(), wi.end(), it); std::copy(fi.begin(), fi.end(), it + wi.size()); CK(cudaMemcpyAsync(D + p.pos, H + p.pos, p.total - p.pos, cudaMemcpyHostToDevice, s));
  uint16_t *x = (uint16_t*)(D + p.x), *o = (uint16_t*)(D + p.o), *q = (uint16_t*)(D + p.q); uint8_t *A = D + p.a, *F = D + p.ff; float* ags = (float*)(D + p.ags); float2* rope = (float2*)(D + p.rope); const int* dp = (const int*)(D + p.pos); const int4* di = (const int4*)(D + p.it);
  const VAttn aw{q, di, (int)wi.size(), N, Np, A}, af{q, di + wi.size(), (int)fi.size(), N, Np, A}; PROF("");
  op_vrope(dp, N, rope, s); op_vpatchify(img, gw * 14, dp, N, A, s); op_vmm16(pe, VD / 32, VPK, A, N, o, VD, 1.f, false, s); op_vpre(o, tab, (const int4*)(D + p.idx), (const float4*)(D + p.wt), prew, preb, x, N, s); if (tap) tap("pre", x, N, s); PROF("v_pre");
  // 除了注意力，其餘運算都逐 token 獨立：每次只做一小塊，中間結果就一直留在 L2，不必來回 DRAM
  uint8_t *m1 = D + p.m1, *m2 = D + p.m2, *B = D + p.b; const int C = mlp_chunk;
  auto in = [&](int l, int t, int m, const uint16_t* r) { op_vnorm8(r, x + (size_t)t * VD, n1w[l], n1b[l], B, m, s); PROF("v_norm1"); const VQkv vq{q, rope, N, Np, t}; op_vmm8(qkv[l], bq[l], 3 * VD / 32, VD, B, m, nullptr, 0, &vq, s); PROF("v_qkv"); };
  for (int t = 0; t < N; t += C) in(0, t, std::min(C, N - t), nullptr);
  for (int l = 0; l < VLAY; l++) {
    op_vattn(v_full(l) ? af : aw, s); PROF(v_full(l) ? "v_attn_full" : "v_attn_win");
    for (int t = 0; t < N; t += C) { const int m = std::min(C, N - t);
      op_vmm8(wo[l], bo[l], VD / 32, VD, A + a8_blk(t, 0, VD), m, o, VD, nullptr, s); PROF("v_proj"); op_vnorm4(o, x + (size_t)t * VD, n2w[l], n2b[l], B, ags, m, s); PROF("v_norm2");
      op_vfc1(f1[l], b1[l], B, ags, m, F, s); PROF("v_fc1"); op_vmm8(f2[l], b2[l], VD / 32, VFF, F, m, o, VD, nullptr, s); PROF("v_fc2");
      if (l + 1 < VLAY) in(l + 1, t, m, o); else op_vnorm16(o, x + (size_t)t * VD, postw, postb, (const int*)(D + p.dst) + t, m1, m, s); }
    if (tap) tap(("l" + std::to_string(l)).c_str(), x, N, s);
  }
  op_vmm16(a1, VA2 / 32, VA1, m1, Tk, m2, VA2, 1.f, true, s); op_vmm16(a2, VA2 / 32, VA2, m2, Tk, m1, VA2, 1.f, true, s); uint16_t* m3 = (uint16_t*)(D + p.m3); op_vmm16(pj, DM / 32, VA2, m1, Tk, m3, DM, VXS, false, s); op_vrms(m3, out, Tk, s); PROF("v_adapter");
}
