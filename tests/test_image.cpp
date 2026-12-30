// 圖片解碼與縮放的測試：test_image <圖片目錄> <標準答案目錄>。<名稱>.rgb = int32 寬、高 + RGB；<名稱>.pv = int32 gh、gw + float32 [gh*gw][1176]
#include <chrono>
#include <cstdio>
#include <array>
#include <memory>
#include <dirent.h>
#include "../src/image.h"
static std::vector<uint8_t> rd(const std::string& p) { std::vector<uint8_t> v; if (FILE* f = fopen(p.c_str(), "rb")) { uint8_t b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + n); fclose(f); } return v; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
  std::vector<std::string> names; DIR* d = opendir(v[1]); while (auto* e = readdir(d)) if (e->d_name[0] != '.') names.push_back(e->d_name); closedir(d); std::sort(names.begin(), names.end()); int badn = 0, n = 0;
  for (auto& s : names) { const auto in = rd(std::string(v[1]) + "/" + s), ref = rd(std::string(v[2]) + "/" + s + ".rgb"), pv = rd(std::string(v[2]) + "/" + s + ".pv"); if (ref.empty()) continue; n++;
    try { const double t0 = now(); const auto m = img::decode(in.data(), in.size()); const double t1 = now(); int W, H; memcpy(&W, ref.data(), 4); memcpy(&H, ref.data() + 4, 4); size_t df = 0; int mx = 0; if (W == m.w && H == m.h) for (size_t i = 0; i < m.px.size(); i++) { const int e = abs(m.px[i] - ref[8 + i]); df += e > 0; mx = std::max(mx, e); }
      int gw, gh; img::smart_size(m.w, m.h, gw, gh); const double t2 = now(); const auto r = img::resize(m, gw * 28, gh * 28); const double t3 = now(); int rh = 0, rw = 0; size_t pd = 0; double pm = 0;
      if (!pv.empty()) { memcpy(&rh, pv.data(), 4); memcpy(&rw, pv.data() + 4, 4); if (rh == gh * 2 && rw == gw * 2) { const float* f = (const float*)(pv.data() + 8); for (int p = 0; p < rh * rw; p++) { const int py = p / rw * 14, px = p % rw * 14; for (int ch = 0; ch < 3; ch++) for (int y = 0; y < 14; y++) for (int x = 0; x < 14; x++) { const float a = r[((size_t)(py + y) * gw * 28 + px + x) * 3 + ch] / 127.5f - 1, b = f[(size_t)p * 1176 + ch * 196 + y * 14 + x]; const double e = fabs(a - b); if (e > 1e-3) pd++; pm = std::max(pm, e); } } } }
      const bool ok = W == m.w && H == m.h && !df, okp = rh == gh * 2 && rw == gw * 2 && !pd; badn += !ok || !okp; printf("%-14s %5dx%-5d %s 不同 %zu（最大差 %d） | 縮放 %dx%d %s 不同 %zu（最大差 %.4f） | 解碼 %.1f ms 縮放 %.1f ms\n", s.c_str(), m.w, m.h, ok ? "相同" : "★不同", df, mx, gw, gh, okp ? "相同" : "★不同", pd, pm, t1 - t0, t3 - t2); }
    catch (img::ImgErr& e) { badn++; printf("%-14s ★錯誤 %s\n", s.c_str(), e.m.c_str()); } }
  printf("%d 張，%d 張有差異\n", n, badn); return badn > 0;
}
