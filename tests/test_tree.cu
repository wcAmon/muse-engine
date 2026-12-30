// 樹狀前向的正確性：以真實文字為主鏈，插入隨機兄弟節點並打亂順序，比較主鏈 NLL 與一般前向
#include "../src/engine.h"
#include <fstream>
#include <random>
int main(int argc, char** argv) {
  std::ifstream in(argv[1]); std::vector<int> t; int x; while (in >> x) t.push_back(x); const int64_t A = atoi(argv[2]), B = std::min<int64_t>(atoi(argv[3]), t.size() - 1); const int NN = argc > 4 ? atoi(argv[4]) : 64, CH = argc > 5 ? atoi(argv[5]) : 16; const bool pf = argc > 6; Engine e; e.use_draft = false; e.load("models/muse-glimmer-1.5-30b-nvfp4-uncensored", "");
  Slot a, b; if (A > 0) { e.prefill(a, t.data(), A); e.prefill(b, t.data(), A); }
  // 一般前向
  std::vector<double> la(B - A), lb(B - A), lc(B - A); Slot c; if (A > 0) e.prefill(c, t.data(), A); auto nll = [&](int row, int tok) { const int* I = e.h_idx + row * TOPN; const float* V = e.h_val + row * TOPN; for (int j = 0; j < 64; j++) if (I[j] == tok) return (double)(e.h_lse[row] - V[j]); return 1e9; };
  auto plain = [&](Slot& sl, std::vector<double>& out, int C) { sl.reserve_tokens(B + 1024); for (int64_t L = A; L < B; L += C) { const int T = std::min<int64_t>(C, B - L); for (int i = 0; i < T; i++) e.h_tok[i] = t[L + i], e.h_depth[i] = i; e.f.st.off(); forward(e.m, e.f, sl.kv, Batch{e.h_tok, e.h_depth, nullptr, T, L}, e.s); head(e.m, e.f, T, 0, true, e.s); CK(cudaMemcpyAsync(e.h_val, e.f.val, T * 256, cudaMemcpyDefault, e.s)); CK(cudaMemcpyAsync(e.h_idx, e.f.idx, T * 256, cudaMemcpyDefault, e.s)); CK(cudaMemcpyAsync(e.h_lse, e.f.lse, T * 4, cudaMemcpyDefault, e.s)); CK(cudaStreamSynchronize(e.s)); for (int i = 0; i < T; i++) out[L + i - A] = nll(i, t[L + i + 1]); } };
  plain(a, la, 128); plain(c, lc, 37);  // 第二次用不同的塊長，得到雜訊基準
  // 樹狀前向：主鏈 CH 個 + 隨機分支；pf：經由 Engine::run 走預抓與裝置端輸入副本的路徑
  std::mt19937 r(1); b.reserve_tokens(B + 1024); int64_t L = A; int steps = 0; while (L < B) { const int C = std::min<int64_t>(CH, B - L); Tree tr; tr.add(t[L], -1, 1.f); std::vector<int> path{0}; int cur = 0;
    while ((int)tr.nd.size() < NN || (int)path.size() < C) { const bool main = (int)path.size() < C && ((int)tr.nd.size() + C - (int)path.size() >= NN || r() % 4 == 0); if (main) { cur = tr.add(t[L + path.size()], cur, 1.f); path.push_back(cur); } else tr.add(t[r() % t.size()], r() % tr.nd.size(), 1.f); }
    const int T = tr.nd.size(); memset(e.h_anc, 0, T * 16); for (int i = 0; i < T; i++) { e.h_tok[i] = tr.nd[i].tok; e.h_depth[i] = tr.nd[i].depth; if (i) memcpy(e.h_anc + i * 4, e.h_anc + tr.nd[i].parent * 4, 16); e.h_anc[i * 4 + (i >> 5)] |= 1u << (i & 31); }
    if (pf) e.run(b.kv, Batch{e.h_tok, e.h_depth, e.h_anc, T, L}); else forward(e.m, e.f, b.kv, Batch{e.h_tok, e.h_depth, e.h_anc, T, L}, e.s); head(e.m, e.f, T, 0, true, e.s); CK(cudaMemcpyAsync(e.h_val, e.f.val, T * 256, cudaMemcpyDefault, e.s)); CK(cudaMemcpyAsync(e.h_idx, e.f.idx, T * 256, cudaMemcpyDefault, e.s)); CK(cudaMemcpyAsync(e.h_lse, e.f.lse, T * 4, cudaMemcpyDefault, e.s)); CK(cudaStreamSynchronize(e.s));
    for (int i = 0; i < C; i++) { lb[L + i - A] = nll(path[i], t[L + i + 1]); e.h_src[i] = path[i]; } op_kv_move(b.kv, L, e.h_src, C, e.s); CK(cudaStreamSynchronize(e.s)); L += C; steps++; }
  auto dist = [&](const char* nm, const std::vector<double>& u, const std::vector<double>& v) { int h[6] = {}; double mx = 0; for (size_t i = 0; i < u.size(); i++) { if (u[i] > 1e8 || v[i] > 1e8) continue; const double d = fabs(u[i] - v[i]); mx = std::max(mx, d); h[d > 4 ? 5 : d > 2 ? 4 : d > 1 ? 3 : d > .5 ? 2 : d > .1 ? 1 : 0]++; } printf("  %s |差| 分布：<=0.1 %d、<=0.5 %d、<=1 %d、<=2 %d、<=4 %d、>4 %d；最大 %.2f\n", nm, h[0], h[1], h[2], h[3], h[4], h[5], mx); };
  dist("樹狀 vs 一般        ", la, lb); dist("一般 vs 一般（換塊長）", la, lc);
  double sa = 0, sb = 0, dd = 0; int n = 0, ma = 0, mb = 0; for (size_t i = 0; i < la.size(); i++) { ma += la[i] > 1e8; mb += lb[i] > 1e8; if (la[i] > 1e8 || lb[i] > 1e8) continue; sa += la[i]; sb += lb[i]; dd += fabs(la[i] - lb[i]); n++; }
  printf("[%ld,%ld) %d 步，樹 %d 節點、主鏈 %d：一般 NLL %.4f，樹狀 NLL %.4f，平均 |差| %.4f（%d 個；不在 top-64：%d / %d）\n", (long)A, (long)B, steps, NN, CH, sa / n, sb / n, dd / n, n, ma, mb);
}
