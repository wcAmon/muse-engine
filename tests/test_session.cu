// 對話管理的正確性與耗時：快照、分叉、回退之後接著算，結果要與從頭算逐位元相同；另測長 context 的速度
#include "../src/engine.h"
#include <fstream>
struct Top { std::vector<float> v; std::vector<int> i; };
static Top top(Engine& e) { return {{e.h_val, e.h_val + TOPN}, {e.h_idx, e.h_idx + TOPN}}; }
static void cmp(const char* nm, const Top& a, const Top& b) { int same = 0; float d = 0; for (int i = 0; i < TOPN; i++) { same += a.i[i] == b.i[i]; d = std::max(d, fabsf(a.v[i] - b.v[i])); } printf("  %-28s top-64 相同 %d/64，最大差 %g\n", nm, same, d); }
int main(int argc, char** argv) {
  std::ifstream in(argv[1]); std::vector<int> t; int x; while (in >> x) t.push_back(x); const int N = t.size(), LONG = argc > 2 ? atoi(argv[2]) : 0; Engine e; const std::string M = "models/"; e.load(M + "muse-glimmer-1.5-30b-nvfp4-uncensored", M + "muse-glimmer-1.5-30b-nvfp4-assistant");
  auto tm = [&](const char* nm, auto f) { CK(cudaDeviceSynchronize()); const double a = now_ms(); f(); CK(cudaDeviceSynchronize()); printf("  %-28s %.2f ms\n", nm, now_ms() - a); };
  const std::vector<int> q(t.begin() + 10000, t.begin() + 11000); Sampling sp; sp.temperature = 0;
  if (!LONG) {
    std::unique_ptr<Slot> A, F, G; tm("建立 slot", [&] { A = std::make_unique<Slot>(); }); tm("prefill 3000", [&] { e.prefill(*A, t.data(), 3000); });
    tm("快照", [&] { A->add_snap(A->snapshot(3000, 0, e.s)); }); tm("快照（第二次）", [&] { A->add_snap(A->snapshot(2990, 2, e.s)); }); tm("prefill 到結尾", [&] { e.prefill(*A, t.data() + 3000, N - 3000); });
    printf("  可回退到 3000？%d；到 %d？%d\n", A->can_rewind(3000), N - 5000, A->can_rewind(N - 5000));
    F = std::make_unique<Slot>(); tm("分叉（快照，3000）", [&] { F->fork_from(*A, 3000, A->snaps.back(), e.s); }); e.prefill(*F, q.data(), q.size()); const Top f = top(e);
    G = std::make_unique<Slot>(); e.prefill(*G, t.data(), 3000); e.prefill(*G, q.data(), q.size()); cmp("分叉 vs 從頭", f, top(e));
    int o1[128], o2[128]; const int k1 = e.step(*F, f.i[0], sp, nullptr, o1, 128), n1 = e.st.nodes, k2 = e.step(*G, f.i[0], sp, nullptr, o2, 128); printf("  接著解碼一步：%d / %d 個 token（%d / %d 節點），相同 %d\n", k1, k2, n1, e.st.nodes, k1 == k2 && !memcmp(o1, o2, k1 * 4)); F.reset();
    F = std::make_unique<Slot>(); tm("分叉（環，結尾）", [&] { F->fork_from(*A, N - 5000, nullptr, e.s); }); e.prefill(*F, q.data(), q.size()); const Top r2 = top(e);
    tm("原地回退 5000", [&] { A->rewind(N - 5000); }); e.prefill(*A, q.data(), q.size()); const Top r1 = top(e); cmp("回退 vs 分叉", r1, r2);
    { int o[128], last = r1.i[0], tot = 0, acc = 0; for (int i = 0; i < 20; i++) { const int k = e.step(*A, last, sp, nullptr, o, 128); last = o[k - 1]; tot += k; acc += e.st.accepted; } printf("  回退後接著解碼：20 步 %d 個 token，接受 %d 個，drafter context [%ld, %ld)，%s\n", tot, acc, (long)A->dlo, (long)A->dn, A->dlo < A->dn && A->dn == A->n() ? "正常" : "★錯誤"); }  // 超過 drafter 環的長度
    G->rewind(0); G = std::make_unique<Slot>(); e.prefill(*G, t.data(), 3000); e.prefill(*G, t.data() + 3000, N - 8000); e.prefill(*G, q.data(), q.size()); cmp("回退 vs 從頭", r1, top(e));
    A->restore(A->snaps.front(), e.s); e.prefill(*A, q.data(), q.size()); const Top a2 = top(e); G = std::make_unique<Slot>(); e.prefill(*G, t.data(), 2990); e.prefill(*G, q.data(), q.size()); cmp("還原快照 vs 從頭", a2, top(e)); printf("  slot %.0f MB，快照 %.0f MB\n", A->bytes() / 1e6, Snap::bytes() / 1e6); return 0;
  }
  // 長 context：重複文字接到 LONG 個 token，中途量 prefill 與解碼速度
  Slot S; std::vector<int> g; while ((int)g.size() < LONG) g.insert(g.end(), t.begin() + (g.empty() ? 0 : 1), t.end()); g.resize(LONG); int64_t p = 0; for (int64_t mark : {2048, 10000, 30000, 60000, 100000, 150000, 250000}) { mark = std::min<int64_t>(mark, LONG); if (mark <= p) break; const double a = now_ms(); e.prefill(S, g.data() + p, mark - p); const double dt = now_ms() - a;
    const double b = now_ms(); const int64_t keep = S.n(); e.prefill(S, t.data() + 10000, 1024); const double inc = now_ms() - b; int last = e.h_idx[0], out[128], tot = 0, st = 0; double fw = 0; int nd = 0; const double c = now_ms(); while (tot < 200) { const int k = e.step(S, last, sp, nullptr, out, 128); tot += k; last = out[k - 1]; st++; fw += e.st.t_fwd; nd += e.st.nodes; } const double dc = now_ms() - c;
    printf("  %6ld：prefill %.0f tok/s（這一段）；增量 1024 個 %.0f ms；解碼 %.1f tok/s，每步 %.2f 個、%.0f 節點、前向 %.1f ms；slot %.0f MB\n", (long)mark, (mark - p) / dt * 1000, inc, tot / dc * 1000, (double)tot / st, (double)nd / st, fw / st, S.bytes() / 1e6); S.rewind(keep); p = mark; }
}
