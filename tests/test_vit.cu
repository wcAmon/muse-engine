// 與 PyTorch f32 對照（ref.py 的輸出）比較中間層與最後特徵。用法：test_vit <模型目錄> <對照目錄> <名稱...>
#include "../src/vision.h"
#include "../src/prof.h"
#include <vector>
#include <cmath>
static std::string g_dir, g_name;
static std::vector<float> rdf(const std::string& p) { FILE* f = fopen(p.c_str(), "rb"); if (!f) return {}; fseek(f, 0, SEEK_END); std::vector<float> v(ftell(f) / 4); fseek(f, 0, SEEK_SET); if (fread(v.data(), 4, v.size(), f) != v.size()) DIE("讀檔失敗"); fclose(f); return v; }
static void cmp(const char* n, const uint16_t* d, int rows, int dim, float k) {
  const auto r = rdf(g_dir + "/" + g_name + "." + n); if (r.empty()) return; if (r.size() != (size_t)rows * dim) DIE("%s 大小不符", n); std::vector<uint16_t> h((size_t)rows * dim); CK(cudaMemcpy(h.data(), d, h.size() * 2, cudaMemcpyDeviceToHost));
  double m = 0, mn = 2; int bad = 0; for (int i = 0; i < rows; i++) { double a = 0, b = 0, c = 0; for (int j = 0; j < dim; j++) { const double x = __half2float(__ushort_as_half(h[(size_t)i * dim + j])) * k, y = r[(size_t)i * dim + j]; a += x * y; b += x * x; c += y * y; } const double q = a / sqrt(b * c); if (!(q == q)) bad++; m += q; mn = std::min(mn, q); }
  printf("  %-5s 餘弦相似度 平均 %.5f 最低 %.5f%s\n", n, m / rows, mn, bad ? " NaN!" : "");
}
static void tap(const char* n, const uint16_t* x, int N, cudaStream_t s) { CK(cudaStreamSynchronize(s)); cmp(n, x, N, VD, 16.f); }
int main(int ac, char** av) {
  cuda_setup(); cudaStream_t s; CK(cudaStreamCreate(&s)); Vision v; v.load(av[1], s); if (getenv("CHUNK")) v.mlp_chunk = atoi(getenv("CHUNK")); g_dir = av[2];
  for (int i = 3; i < ac; i++) { g_name = av[i]; auto pv = rdf(g_dir + "/" + g_name + ".pv"); const int gh = ((int*)pv.data())[0], gw = ((int*)pv.data())[1], W = gw * 14, H = gh * 14; std::vector<uint8_t> im((size_t)W * H * 3);
    for (int p = 0; p < gh * gw; p++) for (int c = 0; c < 3; c++) for (int y = 0; y < 14; y++) for (int x = 0; x < 14; x++) im[((size_t)(p / gw * 14 + y) * W + p % gw * 14 + x) * 3 + c] = (uint8_t)lrintf((pv[2 + (size_t)p * 1176 + c * 196 + y * 14 + x] + 1) * 127.5f);
    uint8_t* d; uint16_t* o; CK(cudaMalloc(&d, im.size())); CK(cudaMalloc(&o, (size_t)gh * gw / 4 * DM * 2)); CK(cudaMemcpy(d, im.data(), im.size(), cudaMemcpyHostToDevice)); printf("%s：%dx%d patch，暫存 %.0f MB\n", av[i], gh, gw, Vision::temp_bytes(gh * gw) / 1e6);
    v.tap = tap; v.encode(d, gh, gw, o, s); CK(cudaStreamSynchronize(s)); cmp("feat", o, gh * gw / 4, DM, 1.f); v.tap = nullptr; double best = 1e9; for (int k = 0; k < 4; k++) { const double t = now_ms(); v.encode(d, gh, gw, o, s); CK(cudaStreamSynchronize(s)); best = std::min(best, now_ms() - t); } printf("  編碼 %.1f ms（%d token）\n", best, gh * gw / 4);
    if (getenv("PROF")) { prof_enable(true); prof_reset(); v.encode(d, gh, gw, o, s); CK(cudaStreamSynchronize(s)); prof_print(); prof_enable(false); } cudaFree(d); cudaFree(o); }
}
