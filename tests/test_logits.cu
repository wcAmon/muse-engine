// 與 vLLM 的 prompt_logprobs 對照（實際 token 的平均 NLL），並檢查不同 chunk 大小之間是否一致
#include "../src/model.h"
#include <vector>
#include <cmath>
struct Ref { std::string fn; std::vector<int> t; std::vector<std::vector<std::pair<int, float>>> p; };
int main(int argc, char** argv) {
  cuda_setup(); cudaStream_t s; CK(cudaStreamCreate(&s)); Model m; m.load(getenv("MUSE_MODEL") ? getenv("MUSE_MODEL") : "models/muse-glimmer-1.5-30b-nvfp4-uncensored", s);
  std::vector<int> cfgs; std::vector<Ref> refs; for (int i = 1; i < argc; i++) { if (isdigit(argv[i][0])) { cfgs.push_back(atoi(argv[i])); continue; } Ref r; r.fn = argv[i]; r.fn = r.fn.substr(r.fn.rfind('/') + 1); FILE* fp = fopen(argv[i], "r"); if (!fp) DIE("開不了 %s", argv[i]); int N; if (fscanf(fp, "%d", &N) != 1) return 1; r.t.resize(N); r.p.resize(N); for (auto& x : r.t) if (fscanf(fp, "%d", &x) != 1) return 1; for (int k = 1; k < N; k++) { int n; if (fscanf(fp, "%d", &n) != 1) return 1; r.p[k].resize(n); for (auto& e : r.p[k]) if (fscanf(fp, "%d %f", &e.first, &e.second) != 2) return 1; } fclose(fp); refs.push_back(r); }
  if (cfgs.empty()) cfgs = {64, 512};
  FILE* dump = getenv("DUMP") ? fopen(getenv("DUMP"), "w") : nullptr;  // 每個位置一行：檔名、塊長、位置、token、本引擎的 logprob、vLLM 的 logprob
  constexpr int CM = 1024; Fwd f; f.init(CM); constexpr int CAP = 4096; TextKV kv; uint8_t* buf; const size_t per = (size_t)CAP / 64 * NKV * KVBS; CK(cudaMalloc(&buf, per * NL)); CK(cudaMemset(buf, 0, per * NL)); for (int l = 0; l < NL; l++) kv.layer[l] = is_global(l) ? kv_linear8(buf + per * l, per / 2) : kv_ring_swa(buf + per * l, CAP / 64);
  int *tok, *depth; CK(cudaMalloc(&tok, CM * 4)); CK(cudaMalloc(&depth, CM * 4)); std::vector<int> d(CM); for (int i = 0; i < CM; i++) d[i] = i; CK(cudaMemcpy(depth, d.data(), CM * 4, cudaMemcpyHostToDevice));
  for (auto& r : refs) { const int N = r.t.size(); std::vector<int> bid; std::vector<float> bv; printf("%s（%d token）\n", r.fn.c_str(), N);
    for (size_t ci = 0; ci < cfgs.size(); ci++) { const int C = cfgs[ci]; std::vector<int> id(N * 64); std::vector<float> v(N * 64), z(N); double ms = 0;
      for (int L = 0; L < N; L += C) { const int T = std::min(C, N - L), MB = fwd_mb(T); CK(cudaMemcpy(tok, r.t.data() + L, T * 4, cudaMemcpyHostToDevice)); const double t0 = now_ms(); forward(m, f, kv, Batch{tok, depth, nullptr, T, L}, s); CK(cudaStreamSynchronize(s)); ms += now_ms() - t0;
        for (int g = 0; g * MB < T; g++) { const int n = std::min(MB, T - g * MB), o = L + g * MB; head(m, f, T, g, true, s); CK(cudaMemcpyAsync(v.data() + o * 64, f.val, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(id.data() + o * 64, f.idx, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(z.data() + o, f.lse, n * 4, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); } }
      double nll = 0, rn = 0, dv = 0, ds = 0; int c0 = 0, miss = 0, top1 = 0, cn = 0, self1 = 0, ovf = 0;
      for (int i = 1; i < N; i++) { const int q = i - 1; const int* I = &id[q * 64]; const float* V = &v[q * 64]; if (std::isinf(z[q])) ovf++; if (i >= N / 2) { bool ok = false; for (int j = 0; j < 64; j++) if (I[j] == r.t[i]) { for (auto& e : r.p[i]) if (e.first == r.t[i]) { nll -= V[j] - z[q]; rn -= e.second; c0++; ok = true; break; } } miss += !ok; }
        int bi = 0; for (size_t j = 1; j < r.p[i].size(); j++) if (r.p[i][j].second > r.p[i][bi].second) bi = j; top1 += I[0] == r.p[i][bi].first; for (int j = 0; j < 64; j++) if (I[j] == r.p[i][bi].first) { dv += fabs(V[j] - z[q] - r.p[i][bi].second); cn++; }
        if (ci) { self1 += I[0] == bid[q * 64]; for (int j = 0; j < 64; j++) if (I[j] == bid[q * 64]) ds += fabs(V[j] - z[q] - bv[q * 64]); } }
      if (dump) { for (int i = 1; i < N; i++) { float lp = NAN, rl = NAN; for (int j = 0; j < 64; j++) if (id[(i - 1) * 64 + j] == r.t[i]) lp = v[(i - 1) * 64 + j] - z[i - 1]; for (auto& e : r.p[i]) if (e.first == r.t[i]) rl = e.second; fprintf(dump, "%s %d %d %d %.5f %.5f\n", r.fn.c_str(), C, i, r.t[i], lp, rl); } }
      if (!ci) { bid = id; bv = v; for (int i = 0; i < N; i++) for (int j = 0; j < 64; j++) bv[i * 64 + j] -= z[i]; }
      printf("  C=%4d：NLL %.4f（同位置 vLLM %.4f，%d 個；不在 top-64 %d；溢出 %d），與 vLLM top-1 一致 %.2f%%、|Δlogp| %.4f；與第一組一致 %.2f%%、|Δlogp| %.4f；前向 %.0f ms = %.0f tok/s\n", C, nll / c0, rn / c0, c0, miss, ovf, 100.0 * top1 / (N - 1), dv / cn, ci ? 100.0 * self1 / (N - 1) : 100.0, ds / (N - 1), ms, N / ms * 1000); fflush(stdout); }
    // KV 量化飽和（超出 E4M3 範圍）的個數
    { std::vector<uint8_t> hb(per * NL); CK(cudaMemcpy(hb.data(), buf, hb.size(), cudaMemcpyDeviceToHost)); size_t sk[2] = {}, sv[2] = {}, n[2] = {}; const int nb = std::min(N, CAP) / 64; for (int l = 0; l < NL; l++) for (int h = 0; h < NKV; h++) for (int b = 0; b < nb; b++) { if (!is_global(l) && KVBS != KVB8) continue; const uint8_t* p = &hb[per * l + per / 2 * h + (size_t)b * KVB8]; const int g = is_global(l); n[g] += KVB8 / 2; for (int i = 0; i < KVB8 / 2; i++) sk[g] += (p[i] & 0x7f) >= 0x7e, sv[g] += (p[KVB8 / 2 + i] & 0x7f) >= 0x7e; }
      if (n[0]) printf("  飽和：滑動視窗層 K %zu、V %zu；全域層 K %zu、V %zu（各 %zu / %zu 個值）\n", sk[0], sv[0], sk[1], sv[1], n[0], n[1]); }
  }
}
