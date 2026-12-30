// 圖片輸入。連線執行緒：data URL -> 解碼、縮放；工作執行緒：視覺編碼（只在 prefill 真的走到那張圖時）與特徵快取
#pragma once
#include "chat.h"
#include "image.h"
#include "vision.h"
#include <map>
#include <mutex>


// 一張圖。內容相同的圖共用同一個 id；prompt 裡以 -id 代表它的每一格，前綴快取才分得出是不是同一張圖
struct ImageRef {
  int id = 0, gw = 0, gh = 0;                   // gw、gh：28 px 的格數，每格一個 token
  int n() const { return gw * gh; }
  uint16_t* feat = nullptr; uint64_t tick = 0;  // 只有工作執行緒使用
};
struct ImageSpan { std::shared_ptr<ImageRef> ref; int64_t at = 0; std::string url; std::vector<uint8_t> rgb; };  // at：在 prompt 的起點；rgb：縮放後的像素（沒看過的圖才有）

inline std::vector<uint8_t> data_url(const std::string& u) {
  if (u.compare(0, 5, "data:")) throw ChatError("圖片只接受 data: URL（base64）；這個引擎不會對外連線抓圖");
  const size_t c = u.find(','); if (c == std::string::npos || c < 7 || u.compare(c - 7, 7, ";base64")) throw ChatError("圖片的 data URL 必須是 base64 編碼");
  static const auto T = [] { std::array<int8_t, 256> t; t.fill(-1); const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; i++) t[(uint8_t)a[i]] = i; t['-'] = 62; t['_'] = 63; return t; }();
  std::vector<uint8_t> o; o.reserve((u.size() - c) / 4 * 3 + 3); uint32_t v = 0; int n = 0;
  for (size_t i = c + 1; i < u.size(); i++) { const char x = u[i]; if (x == '=' || x == '\n' || x == '\r') continue; const int d = T[(uint8_t)x]; if (d < 0) throw ChatError("圖片的 base64 內容不正確"); v = v << 6 | d; if (++n == 4) { o.push_back(v >> 16); o.push_back(v >> 8); o.push_back(v); n = 0; v = 0; } }
  if (n == 1) throw ChatError("圖片的 base64 內容不正確"); if (n == 2) o.push_back(v >> 4); if (n == 3) o.push_back(v >> 10), o.push_back(v >> 2); return o;
}
// 解碼並縮放成 (gw*28) x (gh*28) 的 RGB
inline std::vector<uint8_t> load_image(const std::string& url, int& gw, int& gh) {
  try { const auto f = data_url(url); const img::Image m = img::decode(f.data(), f.size()); img::smart_size(m.w, m.h, gw, gh); return img::resize(m, gw * 28, gh * 28); }
  catch (const img::ImgErr& e) { throw ChatError("無法讀取圖片：" + e.m); } catch (const std::bad_alloc&) { throw ChatError("無法讀取圖片：記憶體不足"); }
}

struct ImageTable {
  using Key = std::array<uint64_t, 2>; std::mutex mu; std::map<Key, std::shared_ptr<ImageRef>> m; int next = 0;
  static Key hash(const std::string& s) {
    auto mum = [](uint64_t a, uint64_t b) { const unsigned __int128 r = (unsigned __int128)a * b; return (uint64_t)r ^ (uint64_t)(r >> 64); };
    uint64_t a = 0x9e3779b97f4a7c15ull ^ s.size(), b = 0xc2b2ae3d27d4eb4full + s.size(); size_t i = 0; const char* p = s.data();
    auto mix = [&](uint64_t x, uint64_t y) { a = mum(a ^ x ^ 0xa0761d6478bd642full, y ^ 0xe7037ed1a0b428dbull); b = mum(b ^ y ^ 0x8ebc6af09c88c6e3ull, x ^ 0x589965cc75374cc3ull) + a; };
    for (; i + 16 <= s.size(); i += 16) { uint64_t x, y; memcpy(&x, p + i, 8); memcpy(&y, p + i + 8, 8); mix(x, y); }
    uint64_t t[2] = {}; memcpy(t, p + i, s.size() - i); mix(t[0], t[1]); mix(b, a); return {a, b};
  }
  std::shared_ptr<ImageRef> find(const Key& k) { std::lock_guard<std::mutex> g(mu); auto i = m.find(k); return i == m.end() ? nullptr : i->second; }
  std::shared_ptr<ImageRef> add(const Key& k, int gw, int gh) { std::lock_guard<std::mutex> g(mu); if (m.size() > 100000) m.clear(); auto& r = m[k]; if (!r) { r = std::make_shared<ImageRef>(); r->id = ++next; r->gw = gw; r->gh = gh; } return r; }
  // 把 url 從請求本文搬走（之後用不到），沒看過的圖平行解碼
  std::vector<ImageSpan> load(const std::vector<const std::string*>& urls) {
    std::vector<ImageSpan> v(urls.size()); std::vector<Key> k(urls.size()); std::vector<size_t> todo; std::string err; std::mutex em;
    for (size_t i = 0; i < v.size(); i++) { v[i].url = *urls[i]; k[i] = hash(v[i].url); if (!(v[i].ref = find(k[i]))) todo.push_back(i); }
    std::atomic<size_t> nx{0}; auto run = [&] { for (size_t q; (q = nx++) < todo.size();) { const size_t i = todo[q]; try { int w, h; v[i].rgb = load_image(v[i].url, w, h); v[i].ref = add(k[i], w, h); } catch (const ChatError& e) { std::lock_guard<std::mutex> g(em); err = "第 " + std::to_string(i + 1) + " 張圖：" + e.what(); } } };
    std::vector<std::thread> t; for (size_t i = 1; i < std::min<size_t>(6, todo.size()); i++) t.emplace_back(run); run(); for (auto& x : t) x.join(); if (!err.empty()) throw ChatError(err); return v;
  }
  // 每個 <|patch|> 展開成 <|image_start|> + n 格 + <|image_end|>
  static void expand(std::vector<int>& p, std::vector<ImageSpan>& im) {
    if (im.empty()) return; std::vector<int> o; size_t n = p.size(), q = 0; for (auto& s : im) n += s.ref->n() + 1; o.reserve(n);
    for (int t : p) { if (t != TOK_PATCH) { o.push_back(t); continue; } if (q >= im.size()) throw ChatError("圖片數量不符"); ImageSpan& s = im[q++]; o.push_back(TOK_IMG_START); s.at = o.size(); o.insert(o.end(), s.ref->n(), -s.ref->id); o.push_back(TOK_IMG_END); }
    if (q != im.size()) throw ChatError("圖片數量不符"); p.swap(o);
  }
};

// 特徵快取（只有工作執行緒使用）
struct Features {
  Vision v; size_t cap = 512ull << 20, used = 0; uint64_t clock = 0; std::vector<std::shared_ptr<ImageRef>> have; uint8_t* pix = nullptr; uint16_t* rows = nullptr;
  static size_t fbytes(const ImageRef& r) { return (size_t)r.n() * DM * 2; }
  void drop(size_t i) { cudaFree(have[i]->feat); have[i]->feat = nullptr; used -= fbytes(*have[i]); have.erase(have.begin() + i); }
  // 確保這張圖的特徵在 GPU 上；失敗時回傳原因
  std::string ensure(ImageSpan& s, size_t min_free, cudaStream_t st) {
    ImageRef& r = *s.ref; r.tick = ++clock; if (r.feat) return ""; CK(cudaStreamSynchronize(st));
    if (s.rgb.empty()) { try { int w, h; s.rgb = load_image(s.url, w, h); } catch (const ChatError& e) { return e.what(); } }
    const size_t b = fbytes(r); while (!have.empty() && used + b > cap) { size_t o = 0; for (size_t i = 1; i < have.size(); i++) if (have[i]->tick < have[o]->tick) o = i; drop(o); }
    if (mem_available() < b + Vision::temp_bytes(r.n() * 4) + min_free) return "記憶體不足，無法處理圖片";
    if (!pix && cudaMalloc(&pix, 4096ull * 28 * 28 * 3) != cudaSuccess) { pix = nullptr; return "記憶體不足，無法處理圖片"; } if (cudaMalloc(&r.feat, b) != cudaSuccess) { r.feat = nullptr; return "記憶體不足，無法處理圖片"; }
    CK(cudaMemcpy(pix, s.rgb.data(), s.rgb.size(), cudaMemcpyHostToDevice)); v.encode(pix, r.gh * 2, r.gw * 2, r.feat, st); CK(cudaStreamSynchronize(st)); if (r.n() > 1600) v.release();  // 大圖的暫存區用完就還
    std::vector<uint8_t>().swap(s.rgb); used += b; have.push_back(s.ref); return "";
  }
};
