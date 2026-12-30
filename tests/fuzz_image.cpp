// 圖片解碼的模糊測試：fuzz_image <圖片目錄> <秒數> <種子>。以 -fsanitize=address,undefined 編譯。只允許成功或丟出 ImgErr
#include <chrono>
#include <cstdio>
#include <array>
#include <memory>
#include <random>
#include <dirent.h>
#include "../src/image.h"
static std::vector<uint8_t> rd(const std::string& p) { std::vector<uint8_t> v; if (FILE* f = fopen(p.c_str(), "rb")) { uint8_t b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + n); fclose(f); } return v; }
int main(int c, char** v) {
  std::vector<std::vector<uint8_t>> f; std::vector<std::string> nm; DIR* d = opendir(v[1]); while (auto* e = readdir(d)) if (e->d_name[0] != '.') { auto x = rd(std::string(v[1]) + "/" + e->d_name); if (x.size() < 200000) f.push_back(x), nm.push_back(e->d_name); } closedir(d);
  std::mt19937_64 r(atoi(v[3])); const auto t0 = std::chrono::steady_clock::now(); long n = 0, ok = 0; double worst = 0; std::string wn; const std::string dump = std::string("build/fuzz_") + v[3];  // 出錯時留下重現檔
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < atof(v[2])) { const size_t k = r() % f.size(); auto x = f[k]; const int m = r() % 8;
    if (m == 0) x.resize(r() % x.size()); else if (m == 1) { const auto& y = f[r() % f.size()]; const size_t a = r() % x.size(), b = r() % y.size(); x.resize(a); x.insert(x.end(), y.begin() + b, y.end()); } else if (m == 2) { const size_t a = r() % x.size(), l = std::min<size_t>(x.size() - a, r() % 64); x.erase(x.begin() + a, x.begin() + a + l); }
    const int e = m == 0 ? r() % 2 : 1 + r() % (r() % 4 ? 4 : 40); const size_t lim = r() % 3 ? std::min<size_t>(x.size(), 700) : x.size(); for (int i = 0; i < e && !x.empty(); i++) { const size_t p = r() % std::max<size_t>(1, std::min(lim, x.size())); static const uint8_t sp[] = {0, 1, 0x7f, 0x80, 0xff, 0xfe}; x[p] = r() % 3 ? (uint8_t)r() : sp[r() % 6]; }
    if (FILE* o = fopen(dump.c_str(), "wb")) { fwrite(x.data(), 1, x.size(), o); fclose(o); }
    const auto a = std::chrono::steady_clock::now(); try { std::vector<uint8_t> tight(x.begin(), x.end()); tight.shrink_to_fit(); const auto im = img::decode(tight.data(), tight.size()); int gw, gh; img::smart_size(im.w, im.h, gw, gh); if ((int64_t)im.w * im.h < 4000000) img::resize(im, gw * 28, gh * 28); ok++; } catch (img::ImgErr&) {} n++;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); if (ms > worst) worst = ms, wn = nm[k]; }
  printf("種子 %s：%ld 次，成功 %ld，最慢 %.0f ms（%s）\n", v[3], n, ok, worst, wn.c_str()); remove(dump.c_str());
}
