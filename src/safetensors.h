// safetensors 讀取：只解析標頭，資料用多執行緒 pread 直接讀進 pinned 記憶體
#pragma once
#include "json.h"
#include "common.h"
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <algorithm>

struct Tensor { int fd = -1; size_t off = 0, bytes = 0; std::string dtype; std::vector<int64_t> shape; };
struct SafeTensors {
  std::unordered_map<std::string, Tensor> t; std::vector<int> fds;
  explicit SafeTensors(const std::string& dir) {
    std::vector<std::string> fs; if (DIR* d = opendir(dir.c_str())) { while (auto* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") fs.push_back(dir + "/" + n); } closedir(d); }
    if (fs.empty()) DIE("找不到 safetensors：%s", dir.c_str()); std::sort(fs.begin(), fs.end());
    for (auto& f : fs) { int fd = open(f.c_str(), O_RDONLY); if (fd < 0) DIE("無法開啟 %s", f.c_str()); fds.push_back(fd); uint64_t n = 0; struct stat st; fstat(fd, &st);
      if (pread(fd, &n, 8, 0) != 8 || n > (1u << 28) || n + 8 > (uint64_t)st.st_size) DIE("標頭損壞 %s", f.c_str()); std::string h(n, 0); if (pread(fd, &h[0], n, 8) != (ssize_t)n) DIE("標頭讀取失敗 %s", f.c_str());
      Json j = Json::parse(h); for (auto& [k, v] : j.o) { if (k == "__metadata__") continue; Tensor x; x.fd = fd; x.dtype = v["dtype"].str(); for (auto& s : v["shape"].a) x.shape.push_back(s.i64()); size_t a = v["data_offsets"][(size_t)0].i64(), b = v["data_offsets"][(size_t)1].i64(); x.off = 8 + n + a; x.bytes = b - a; if (x.off + x.bytes > (size_t)st.st_size) DIE("tensor 超出檔案範圍：%s", k.c_str()); t[k] = x; } }
  }
  ~SafeTensors() { for (int f : fds) close(f); }
  const Tensor& at(const std::string& k) const { auto i = t.find(k); if (i == t.end()) DIE("缺少 tensor %s", k.c_str()); return i->second; }
  bool has(const std::string& k) const { return t.count(k) > 0; }
  // 讀 [off, off+n) 到 dst（多執行緒）
  static void read(const Tensor& x, void* dst, size_t off, size_t n) {
    if (off + n > x.bytes) DIE("讀取範圍超出 tensor"); constexpr size_t C = 8 << 20; const int nt = (int)std::min<size_t>(12, (n + C - 1) / C); std::vector<std::thread> th; std::atomic<size_t> next{0};
    auto work = [&] { for (;;) { size_t o = next.fetch_add(C); if (o >= n) return; size_t m = std::min(C, n - o), d = 0; while (d < m) { ssize_t r = pread(x.fd, (char*)dst + o + d, m - d, x.off + off + o + d); if (r <= 0) DIE("讀檔失敗"); d += r; } } };
    if (nt <= 1) work(); else { for (int i = 0; i < nt; i++) th.emplace_back(work); for (auto& t : th) t.join(); }
  }
  void read(const std::string& k, void* dst) const { auto& x = at(k); read(x, dst, 0, x.bytes); }
  float scalar(const std::string& k) const { auto& x = at(k); if (x.dtype != "F32" || x.bytes != 4) DIE("%s 不是 F32 純量", k.c_str()); float f; if (pread(x.fd, &f, 4, x.off) != 4) DIE("讀檔失敗"); return f; }
};
