// 圖片解碼與前處理（純 C++，不依賴任何函式庫）：PNG、JPEG、GIF、WebP -> RGB，EXIF 轉向，透明部分合成到白底，LANCZOS 縮放到 28 的倍數。
// 輸入來自網路，一律當成不可信：所有讀取都檢查邊界，尺寸有上限；格式錯誤丟出 ImgErr。
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
#include <thread>
#include <array>
#include <memory>
#include "webp_tab.h"

namespace img {
struct ImgErr { std::string m; };
[[noreturn]] inline void bad(const char* m) { throw ImgErr{m}; }
struct Image { int w = 0, h = 0, ch = 3; std::vector<uint8_t> px; int orient = 1; };  // ch：3=RGB，4=RGBA
constexpr int64_t MAX_PIXELS = 100000000;
inline void check_size(int64_t w, int64_t h) { if (w <= 0 || h <= 0 || w > 65535 || h > 65535 || w * h > MAX_PIXELS) bad("圖片尺寸不合理"); }
inline uint8_t clip8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
inline uint8_t mul255(int a, int b) { const int t = a * b + 128; return (uint8_t)(((t >> 8) + t) >> 8); }
struct Span { const uint8_t* p; size_t n; uint8_t at(size_t i) const { if (i >= n) bad("圖片資料不完整"); return p[i]; } uint32_t be16(size_t i) const { return at(i) << 8 | at(i + 1); } uint32_t be32(size_t i) const { return be16(i) << 16 | be16(i + 2); } uint32_t le16(size_t i) const { return at(i) | at(i + 1) << 8; } uint32_t le24(size_t i) const { return le16(i) | (uint32_t)at(i + 2) << 16; } uint32_t le32(size_t i) const { return le16(i) | le16(i + 2) << 16; }
  Span sub(size_t o, size_t l) const { if (o > n || l > n - o) bad("圖片資料不完整"); return {p + o, l}; } };
// 依列平行處理：f(起, 迄)
template <class F> inline void par_rows(int n, int64_t work, F f) {
  const int nt = work < 400000 ? 1 : std::min<int>({8, n, (int)std::max(1u, std::thread::hardware_concurrency())}); if (nt <= 1) { f(0, n); return; }
  std::vector<std::thread> t; for (int i = 1; i < nt; i++) t.emplace_back([=] { f((int)((int64_t)n * i / nt), (int)((int64_t)n * (i + 1) / nt)); }); f(0, n / nt); for (auto& x : t) x.join();
}
// EXIF（TIFF 結構）的轉向標籤
inline int exif_orient(Span s) {
  try { if (s.n >= 6 && !memcmp(s.p, "Exif\0\0", 6)) s = s.sub(6, s.n - 6); const bool le = s.at(0) == 'I'; auto r16 = [&](size_t i) { return le ? s.le16(i) : s.be16(i); }; auto r32 = [&](size_t i) { return le ? s.le32(i) : s.be32(i); }; if (r16(2) != 42) return 1;
    const size_t o = r32(4); const int k = r16(o); for (int i = 0; i < k; i++) { const size_t e = o + 2 + 12 * (size_t)i; if (r16(e) == 0x0112) { const int v = r16(e + 8); return v >= 1 && v <= 8 ? v : 1; } } } catch (ImgErr&) {}
  return 1;
}

// ---------------------------------------------------------------- DEFLATE
struct Huff {  // 兩層查表。項目：低 8 位元為長度，高位為符號；第一層長度欄 >= 0x80 表示指向子表（低 4 位元為子表位元數）
  static constexpr int R = 10; std::vector<uint32_t> t;
  bool build(const uint8_t* len, int n) {
    int cnt[16] = {}, nx[16]; for (int i = 0; i < n; i++) cnt[len[i]]++; cnt[0] = 0; int code = 0; for (int l = 1; l < 16; l++) { code = (code + cnt[l - 1]) << 1; nx[l] = code; if (code + cnt[l] > 1 << l) return false; }
    t.assign(1 << R, 0); uint8_t mx[1 << R] = {}; auto rev = [](int c, int l) { int r = 0; while (l--) r = r << 1 | (c & 1), c >>= 1; return r; }; int nc[16]; memcpy(nc, nx, sizeof nc);
    for (int i = 0; i < n; i++) if (len[i] > R) { const int r = rev(nc[len[i]]++, len[i]) & ((1 << R) - 1); mx[r] = std::max<int>(mx[r], len[i] - R); }
    for (int i = 0; i < 1 << R; i++) if (mx[i]) { t[i] = (uint32_t)t.size() << 8 | 0x80 | mx[i]; t.resize(t.size() + (1 << mx[i]), 0); }
    for (int i = 0; i < n; i++) if (const int l = len[i]) { const int r = rev(nx[l]++, l); if (l <= R) for (int k = r; k < 1 << R; k += 1 << l) t[k] = i << 8 | l; else { const uint32_t e = t[r & ((1 << R) - 1)]; for (int k = r >> R; k < 1 << (e & 15); k += 1 << (l - R)) t[(e >> 8) + k] = i << 8 | l; } }
    return true;
  }
};
struct Inflate {
  const uint8_t *p, *e; uint64_t b = 0; int n = 0, pad = 0;
  void fill() { if (e - p >= 8) { uint64_t v; memcpy(&v, p, 8); b |= v << n; p += (63 - n) >> 3; n |= 56; } else while (n <= 56) { if (p < e) b |= (uint64_t)*p++ << n; else if (++pad > 16) bad("壓縮資料不完整"); n += 8; } }
  uint32_t get(int k) { fill(); const uint32_t v = b & ((1ull << k) - 1); b >>= k; n -= k; return v; }
  int sym(const Huff& h) { uint32_t e = h.t[b & ((1 << Huff::R) - 1)]; if (e & 0x80) e = h.t[(e >> 8) + ((b >> Huff::R) & ((1 << (e & 15)) - 1))]; const int l = e & 0x7f; if (!l) bad("壓縮資料錯誤"); b >>= l; n -= l; return e >> 8; }
  // 解 zlib 串流，最多輸出 cap bytes，回傳實際長度
  static size_t zlib(Span s, uint8_t* out, size_t cap) {
    if ((s.at(0) & 15) != 8 || s.be16(0) % 31 || (s.at(1) & 32)) bad("zlib 標頭錯誤"); Inflate z{s.p + 2, s.p + s.n}; size_t o = 0; Huff L, D; bool last = false;
    static const uint16_t lb[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258}, db[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t lx[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0}, dx[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    while (!last && o < cap) { last = z.get(1); const int ty = z.get(2);
      if (ty == 0) { const int k = z.n & 7; z.b >>= k; z.n -= k; uint32_t l = z.get(16); const uint32_t c = z.get(16); if ((l ^ c) != 0xffff) bad("壓縮資料錯誤"); while (l && z.n >= 8 && o < cap) { out[o++] = z.b & 255; z.b >>= 8; z.n -= 8; l--; } if (z.n < 8) z.b = 0, z.n = 0; l = std::min<size_t>(l, cap - o); if ((size_t)(z.e - z.p) < l) bad("壓縮資料不完整"); memcpy(out + o, z.p, l); z.p += l; o += l; continue; }
      uint8_t len[320] = {};
      if (ty == 1) { for (int i = 0; i < 288; i++) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8; L.build(len, 288); for (int i = 0; i < 30; i++) len[i] = 5; D.build(len, 30); }
      else if (ty == 2) { const int nl = z.get(5) + 257, nd = z.get(5) + 1, nc = z.get(4) + 4; static const uint8_t od[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}; for (int i = 0; i < nc; i++) len[od[i]] = z.get(3); Huff C; if (!C.build(len, 19)) bad("壓縮資料錯誤"); memset(len, 0, sizeof len);
        for (int i = 0; i < nl + nd;) { z.fill(); const int s2 = z.sym(C); if (s2 < 16) { len[i++] = s2; continue; } if (s2 == 16 && !i) bad("壓縮資料錯誤"); const int v = s2 == 16 ? len[i - 1] : 0; int r = s2 == 16 ? 3 + z.get(2) : s2 == 17 ? 3 + z.get(3) : 11 + z.get(7); if (i + r > nl + nd) bad("壓縮資料錯誤"); while (r--) len[i++] = v; }
        if (nl > 286 || !L.build(len, nl) || !D.build(len + nl, nd)) bad("壓縮資料錯誤"); }
      else bad("壓縮資料錯誤");
      while (o < cap) { z.fill(); int c = z.sym(L); if (c < 256) { out[o++] = c; if (o < cap && z.n >= 30) { c = z.sym(L); if (c < 256) { out[o++] = c; continue; } } else continue; } if (c == 256) break; c -= 257; if (c >= 29) bad("壓縮資料錯誤");
        size_t l = lb[c] + z.get(lx[c]); z.fill(); const int d = z.sym(D); if (d >= 30) bad("壓縮資料錯誤"); const size_t ds = db[d] + z.get(dx[d]); if (ds > o) bad("壓縮資料錯誤"); l = std::min(l, cap - o); uint8_t *q = out + o; const uint8_t* s3 = q - ds; if (ds >= l) memcpy(q, s3, l); else for (size_t i = 0; i < l; i++) q[i] = s3[i]; o += l; } }
    return o;
  }
};

// ---------------------------------------------------------------- PNG
inline void png_unfilter(uint8_t* raw, int rows, size_t stride, int bpp) {  // raw：每列 1 byte 濾波器 + stride bytes
  std::vector<uint8_t> zero(stride, 0); const uint8_t* up = zero.data();
  for (int y = 0; y < rows; y++) { uint8_t* r = raw + y * (stride + 1); const int f = *r++; const size_t b = std::min<size_t>(bpp, stride);
    switch (f) { case 0: break; case 1: for (size_t i = bpp; i < stride; i++) r[i] += r[i - bpp]; break; case 2: for (size_t i = 0; i < stride; i++) r[i] += up[i]; break;
      case 3: for (size_t i = 0; i < b; i++) r[i] += up[i] >> 1; for (size_t i = bpp; i < stride; i++) r[i] += (r[i - bpp] + up[i]) >> 1; break;
      case 4: for (size_t i = 0; i < b; i++) r[i] += up[i]; for (size_t i = bpp; i < stride; i++) { const int a = r[i - bpp], u = up[i], c = up[i - bpp], pa = abs(u - c), pb = abs(a - c), pc = abs(a + u - 2 * c); r[i] += pa <= pb && pa <= pc ? a : pb <= pc ? u : c; } break;
      default: bad("PNG 濾波器錯誤"); }
    up = r; }
}
inline Image png(Span s) {
  int w = 0, h = 0, bd = 0, ct = 0, il = 0, orient = 1; std::vector<uint8_t> z, pal, tr; bool end = false;
  for (size_t o = 8; !end && o + 8 <= s.n;) { const size_t l = s.be32(o); const Span d = s.sub(o + 8, l); const char* t = (const char*)s.p + o + 4; o += 12 + l;
    if (!memcmp(t, "IHDR", 4)) { w = d.be32(0); h = d.be32(4); bd = d.at(8); ct = d.at(9); il = d.at(12); check_size(w, h); if (d.at(10) || d.at(11) || il > 1) bad("PNG 標頭錯誤"); }
    else if (!memcmp(t, "PLTE", 4)) pal.assign(d.p, d.p + d.n); else if (!memcmp(t, "tRNS", 4)) tr.assign(d.p, d.p + d.n); else if (!memcmp(t, "IDAT", 4)) z.insert(z.end(), d.p, d.p + d.n); else if (!memcmp(t, "eXIf", 4)) orient = exif_orient(d); else if (!memcmp(t, "IEND", 4)) end = true; }
  const int nc = ct == 0 ? 1 : ct == 2 ? 3 : ct == 3 ? 1 : ct == 4 ? 2 : ct == 6 ? 4 : 0; const bool okbd = ct == 0 ? bd == 1 || bd == 2 || bd == 4 || bd == 8 || bd == 16 : ct == 3 ? bd == 1 || bd == 2 || bd == 4 || bd == 8 : bd == 8 || bd == 16; if (!w || !nc || !okbd) bad("PNG 標頭錯誤"); if (ct == 3 && pal.size() < 3) bad("PNG 缺少調色盤");
  const int bits = nc * bd, bpp = std::max(1, bits / 8); struct Pass { int x0, y0, dx, dy; }; static const Pass ad[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}}, one = {0, 0, 1, 1};
  size_t tot = 0; auto dims = [&](const Pass& p, int& pw, int& ph) { pw = (w - p.x0 + p.dx - 1) / p.dx; ph = (h - p.y0 + p.dy - 1) / p.dy; if (pw <= 0 || ph <= 0) pw = ph = 0; }; for (int i = 0; i < (il ? 7 : 1); i++) { int pw, ph; dims(il ? ad[i] : one, pw, ph); tot += ph * (((size_t)pw * bits + 7) / 8 + 1); }
  std::vector<uint8_t> raw(tot); if (Inflate::zlib({z.data(), z.size()}, raw.data(), tot) < tot) bad("PNG 資料不完整");
  const bool alpha = ct == 4 || ct == 6 || !tr.empty(); Image m; m.w = w; m.h = h; m.ch = alpha ? 4 : 3; m.orient = orient; m.px.resize((size_t)w * h * m.ch); uint8_t P[256][4]; for (int i = 0; i < 256; i++) { for (int c = 0; c < 3; c++) P[i][c] = (size_t)i * 3 + c < pal.size() ? pal[i * 3 + c] : 0; P[i][3] = (size_t)i < tr.size() ? tr[i] : 255; }
  auto t16 = [&](int i) { return (size_t)i * 2 + 1 < tr.size() ? tr[i * 2] << 8 | tr[i * 2 + 1] : -1; }; const int k0 = ct == 0 || ct == 2 ? t16(0) : -1, k1 = ct == 2 ? t16(1) : -1, k2 = ct == 2 ? t16(2) : -1; uint8_t* q = raw.data(); const int A = m.ch, mul = ct == 0 && bd < 8 ? 255 / ((1 << bd) - 1) : 1;
  for (int i = 0; i < (il ? 7 : 1); i++) { const Pass& p = il ? ad[i] : one; int pw, ph; dims(p, pw, ph); if (!pw) continue; const size_t st = ((size_t)pw * bits + 7) / 8; png_unfilter(q, ph, st, bpp);
    for (int y = 0; y < ph; y++) { const uint8_t* r = q + y * (st + 1) + 1; uint8_t* o = m.px.data() + ((size_t)(p.y0 + y * p.dy) * w + p.x0) * A; const int step = p.dx * A;
      if (ct == 2 && bd == 8 && !alpha && p.dx == 1) { memcpy(o, r, st); continue; } if (ct == 6 && bd == 8 && p.dx == 1) { memcpy(o, r, st); continue; }
      for (int x = 0; x < pw; x++, o += step) { const uint8_t* u = r + (size_t)x * bits / 8;
        if (ct == 0 || ct == 3) { const int v = bd == 16 ? u[0] << 8 | u[1] : bd == 8 ? *u : (*u >> (8 - bd - (x * bd & 7))) & ((1 << bd) - 1); if (ct == 3) memcpy(o, P[v], A); else { o[0] = o[1] = o[2] = bd == 16 ? v >> 8 : v * mul; if (A == 4) o[3] = v == k0 ? 0 : 255; } }
        else if (ct == 4) { o[0] = o[1] = o[2] = u[0]; o[3] = u[bd / 8]; } else { const int B = bd / 8; o[0] = u[0]; o[1] = u[B]; o[2] = u[2 * B]; if (A == 4) { if (ct == 6) o[3] = u[3 * B]; else { auto v = [&](int c) { return bd == 16 ? u[c * 2] << 8 | u[c * 2 + 1] : u[c]; }; o[3] = v(0) == k0 && v(1) == k1 && v(2) == k2 ? 0 : 255; } } } } }
    q += ph * (st + 1); }
  return m;
}

// ---------------------------------------------------------------- JPEG（baseline 與 progressive，結果與 libjpeg-turbo 逐像素相同）
struct Jpeg {
  struct Comp { int id = 0, h = 1, v = 1, tq = 0, bw = 0, bh = 0, cw = 0, chh = 0, td = 0, ta = 0, dc = 0; std::vector<int16_t> co; std::vector<uint8_t> px; int stride = 0; };  // bw/bh：配置的區塊數（補到整個 MCU）；cw/chh：實際取樣數
  struct HT { uint16_t look[512]; int32_t maxc[18]; int32_t off[17]; uint8_t val[256]; bool ok = false; };
  Span s; uint16_t q[4][64] = {}; HT dc[4], ac[4]; std::vector<Comp> c; int w = 0, h = 0, hm = 1, vm = 1, rst = 0, adobe = -1, orient = 1; bool jfif = false, prog = false, got = false; size_t pos = 0; uint64_t bb = 0; int bn = 0, eobrun = 0; bool mark = false; int over = 0;
  static constexpr uint8_t ZZ[80] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};
  void fill() { while (bn <= 48) { int v = 0; if (!mark) { if (pos >= s.n) mark = true; else { v = s.p[pos]; if (v == 0xff) { const int x = pos + 1 < s.n ? s.p[pos + 1] : 0xd9; if (x == 0) pos += 2; else { mark = true; v = 0; } } else pos++; } } if (mark && ++over > 4096) bad("JPEG 資料不完整"); bb = bb << 8 | v; bn += 8; } }
  int bits(int n) { if (!n) return 0; if (bn < n) fill(); bn -= n; return (int)(bb >> bn) & ((1 << n) - 1); }
  static int ext(int v, int n) { return n && v < 1 << (n - 1) ? v - (1 << n) + 1 : v; }
  int huff(const HT& t) { if (bn < 16) fill(); const int k = (int)(bb >> (bn - 16)) & 0xffff; const int e = t.look[k >> 7]; if (e) { bn -= e >> 8; return e & 255; } int l = 10; while (l <= 16 && (k >> (16 - l)) > t.maxc[l]) l++; if (l > 16) bad("JPEG Huffman 碼錯誤"); bn -= l; return t.val[(t.off[l] + (k >> (16 - l))) & 255]; }
  void dht(Span d) { size_t o = 0; while (o < d.n) { const int x = d.at(o); if ((x & 15) > 3 || x >> 4 > 1) bad("JPEG Huffman 表錯誤"); HT& t = (x >> 4 ? ac : dc)[x & 15]; int n = 0, code = 0; uint8_t cn[17]; for (int i = 1; i <= 16; i++) n += cn[i] = d.at(o + i); if (n > 256) bad("JPEG Huffman 表錯誤"); memset(t.val, 0, 256); for (int i = 0; i < n; i++) t.val[i] = d.at(o + 17 + i); o += 17 + n; memset(t.look, 0, sizeof t.look); int k = 0;
      for (int l = 1; l <= 16; l++) { t.off[l] = k - code; if (code + cn[l] > 1 << l) bad("JPEG Huffman 表錯誤"); for (int i = 0; i < cn[l]; i++, k++, code++) if (l <= 9) for (int j = 0; j < 1 << (9 - l); j++) t.look[code << (9 - l) | j] = l << 8 | t.val[k]; t.maxc[l] = cn[l] ? code - 1 : -1; code <<= 1; } t.ok = true; } }
  void sof(Span d) { if (got) bad("JPEG 有多個影格"); if (d.at(0) != 8) bad("只支援 8 位元 JPEG"); h = d.be16(1); w = d.be16(3); check_size(w, h); const int n = d.at(5); if (n != 1 && n != 3 && n != 4) bad("JPEG 分量數不支援"); c.resize(n); for (int i = 0; i < n; i++) { c[i].id = d.at(6 + 3 * i); c[i].h = d.at(7 + 3 * i) >> 4; c[i].v = d.at(7 + 3 * i) & 15; c[i].tq = d.at(8 + 3 * i) & 3; if (!c[i].h || c[i].h > 4 || !c[i].v || c[i].v > 4) bad("JPEG 取樣比例錯誤"); hm = std::max(hm, c[i].h); vm = std::max(vm, c[i].v); }
    const int mx = (w + 8 * hm - 1) / (8 * hm), my = (h + 8 * vm - 1) / (8 * vm); for (auto& x : c) { x.bw = mx * x.h; x.bh = my * x.v; x.cw = (w * x.h + hm - 1) / hm; x.chh = (h * x.v + vm - 1) / vm; x.co.assign((size_t)x.bw * x.bh * 64, 0); } got = true; }
  void block(Comp& x, int16_t* b, int ss, int se, int ah, int al) {
    if (!prog) { const int t = huff(dc[x.td]); if (t > 16) bad("JPEG 係數錯誤"); x.dc += ext(bits(t), t); b[0] = x.dc; const HT& A = ac[x.ta]; for (int k = 1; k < 64;) { const int rs = huff(A), r = rs >> 4, n = rs & 15; if (!n) { if (r != 15) break; k += 16; continue; } k += r; const int v = ext(bits(n), n); b[ZZ[k++]] = v; } return; }
    if (!ss) { if (!ah) { const int t = huff(dc[x.td]); if (t > 16) bad("JPEG 係數錯誤"); x.dc += ext(bits(t), t); b[0] = x.dc * (1 << al); } else if (bits(1)) b[0] |= 1 << al; return; }
    const HT& A = ac[x.ta];
    if (!ah) { if (eobrun) { eobrun--; return; } for (int k = ss; k <= se;) { const int rs = huff(A), r = rs >> 4, n = rs & 15; if (!n) { if (r < 15) { eobrun = (1 << r) - 1; if (r) eobrun += bits(r); break; } k += 16; continue; } k += r; const int v = ext(bits(n), n); b[ZZ[k++]] = v * (1 << al); } return; }
    const int p1 = 1 << al, m1 = -1 * (1 << al); int k = ss; auto refine = [&](int16_t& v) { if (bits(1) && !(v & p1)) v += v >= 0 ? p1 : m1; };
    if (!eobrun) for (; k <= se; k++) { const int rs = huff(A); int r = rs >> 4, n = rs & 15, v = 0; if (n) v = bits(1) ? p1 : m1; else if (r != 15) { eobrun = 1 << r; if (r) eobrun += bits(r); break; } do { int16_t& z = b[ZZ[k]]; if (z) refine(z); else if (--r < 0) break; k++; } while (k <= se); if (n && k <= se) b[ZZ[k]] = v; }
    if (eobrun) { for (; k <= se; k++) { int16_t& z = b[ZZ[k]]; if (z) refine(z); } eobrun--; }
  }
  void scan(Span d) { if (!got) bad("JPEG 缺少影格標頭"); const int n = d.at(0); if (n < 1 || n > (int)c.size()) bad("JPEG 掃描標頭錯誤"); std::vector<Comp*> v; int mcu = 0; for (int i = 0; i < n; i++) { Comp* f = nullptr; for (auto& x : c) if (x.id == d.at(1 + 2 * i)) f = &x; if (!f) bad("JPEG 掃描標頭錯誤"); f->td = d.at(2 + 2 * i) >> 4 & 3; f->ta = d.at(2 + 2 * i) & 3; v.push_back(f); mcu += f->h * f->v; }
    int ss = d.at(1 + 2 * n), se = d.at(2 + 2 * n), ah = d.at(3 + 2 * n) >> 4, al = d.at(3 + 2 * n) & 15; if (!prog) ss = 0, se = 63, ah = al = 0; if (ss > se || se > 63 || al > 13 || (prog && ss == 0 && se != 0) || (ss && n != 1)) bad("JPEG 掃描參數錯誤"); for (auto* x : v) { if ((!ss && !ah && !dc[x->td].ok) || (se && !ac[x->ta].ok)) bad("JPEG 缺少 Huffman 表"); }
    bb = 0; bn = 0; mark = false; over = 0; eobrun = 0; for (auto& x : c) x.dc = 0; const bool il = n > 1; Comp& o = *v[0]; const int mw = il ? (w + 8 * hm - 1) / (8 * hm) : (o.cw + 7) / 8, mh = il ? (h + 8 * vm - 1) / (8 * vm) : (o.chh + 7) / 8; int left = rst; (void)mcu;
    for (int y = 0; y < mh; y++) for (int x = 0; x < mw; x++) { if (rst && !left) { restart(); left = rst; } left--; if (!il) block(o, &o.co[((size_t)y * o.bw + x) * 64], ss, se, ah, al); else for (auto* f : v) for (int j = 0; j < f->v; j++) for (int i = 0; i < f->h; i++) block(*f, &f->co[((size_t)(y * f->v + j) * f->bw + x * f->h + i) * 64], ss, se, ah, al); }
    if (!mark) pos -= std::min<size_t>(bn / 8, pos); }
  void restart() { bb = 0; bn = 0; mark = false; eobrun = 0; for (auto& x : c) x.dc = 0; while (pos + 1 < s.n && !(s.p[pos] == 0xff && s.p[pos + 1] != 0 && s.p[pos + 1] != 0xff)) pos++; if (pos + 1 < s.n && (s.p[pos + 1] & 0xf8) == 0xd0) pos += 2; else mark = true; }
  // libjpeg 的 ISLOW 反轉換。用無號運算（溢位行為有定義）：正常係數不會溢位，惡意係數只會得到錯的像素
  static void idct(const int16_t* in, const uint16_t* q, uint8_t* out, int st) {
    typedef uint32_t U; U ws[64]; constexpr int CB = 13, P1 = 2; auto ds = [](U x, int n) { return (int)(x + (1u << (n - 1))) >> n; }; auto D = [&](int i) { return (U)((int)in[i] * q[i]); };
    auto odd = [](U& t0, U& t1, U& t2, U& t3) { U z1 = t0 + t3, z2 = t1 + t2, z3 = t0 + t2, z4 = t1 + t3; const U z5 = (z3 + z4) * 9633; t0 *= 2446; t1 *= 16819; t2 *= 25172; t3 *= 12299; z1 *= (U)-7373; z2 *= (U)-20995; z3 = z3 * (U)-16069 + z5; z4 = z4 * (U)-3196 + z5; t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4; };
    for (int i = 0; i < 8; i++) { U* W = ws + i; if (!(in[i + 8] | in[i + 16] | in[i + 24] | in[i + 32] | in[i + 40] | in[i + 48] | in[i + 56])) { const U v = D(i) << P1; for (int k = 0; k < 8; k++) W[k * 8] = v; continue; }
      U z2 = D(i + 16), z3 = D(i + 48), z1 = (z2 + z3) * 4433; const U t2 = z1 - z3 * 15137, t3 = z1 + z2 * 6270; z2 = D(i); z3 = D(i + 32); const U t0 = (z2 + z3) << CB, t1 = (z2 - z3) << CB, a0 = t0 + t3, a3 = t0 - t3, a1 = t1 + t2, a2 = t1 - t2; U o0 = D(i + 56), o1 = D(i + 40), o2 = D(i + 24), o3 = D(i + 8); odd(o0, o1, o2, o3); constexpr int S = CB - P1;
      W[0] = ds(a0 + o3, S); W[56] = ds(a0 - o3, S); W[8] = ds(a1 + o2, S); W[48] = ds(a1 - o2, S); W[16] = ds(a2 + o1, S); W[40] = ds(a2 - o1, S); W[24] = ds(a3 + o0, S); W[32] = ds(a3 - o0, S); }
    for (int i = 0; i < 8; i++) { const U* W = ws + i * 8; uint8_t* o = out + i * st; U z2 = W[2], z3 = W[6], z1 = (z2 + z3) * 4433; const U t2 = z1 - z3 * 15137, t3 = z1 + z2 * 6270, t0 = (W[0] + W[4]) << CB, t1 = (W[0] - W[4]) << CB, a0 = t0 + t3, a3 = t0 - t3, a1 = t1 + t2, a2 = t1 - t2; U o0 = W[7], o1 = W[5], o2 = W[3], o3 = W[1]; odd(o0, o1, o2, o3); constexpr int S = CB + P1 + 3; auto cl = [&](U v) { return clip8(ds(v, S) + 128); };
      o[0] = cl(a0 + o3); o[7] = cl(a0 - o3); o[1] = cl(a1 + o2); o[6] = cl(a1 - o2); o[2] = cl(a2 + o1); o[5] = cl(a2 - o1); o[3] = cl(a3 + o0); o[4] = cl(a3 - o0); }
  }
  // 把一個分量第 y 列（輸出解析度）展開到 o[0..w)
  void up(const Comp& x, int y, uint8_t* o, std::vector<int>& tmp) const {
    const int rh = hm / x.h, rv = vm / x.v, cw = x.cw; auto row = [&](int r) { return &x.px[(size_t)std::min(std::max(r, 0), x.chh - 1) * x.stride]; };
    if (rh == 1 && rv == 1) { memcpy(o, row(y), w); return; }
    if (rh == 2 && rv == 1 && cw > 2) { const uint8_t* i = row(y); auto put = [&](int k, int v) { if (k < w) o[k] = v; }; put(0, i[0]); put(1, (i[0] * 3 + i[1] + 2) >> 2); for (int k = 1; k < cw - 1; k++) { const int v = i[k] * 3; o[2 * k] = (v + i[k - 1] + 1) >> 2; put(2 * k + 1, (v + i[k + 1] + 2) >> 2); } put(2 * cw - 2, (i[cw - 1] * 3 + i[cw - 2] + 1) >> 2); put(2 * cw - 1, i[cw - 1]); return; }
    if (rh == 2 && rv == 2 && cw > 2) { const uint8_t *a = row(y >> 1), *b = row((y >> 1) + (y & 1 ? 1 : -1)); int* t = tmp.data(); for (int k = 0; k < cw; k++) t[k] = a[k] * 3 + b[k]; auto put = [&](int k, int v) { if (k < w) o[k] = v; }; put(0, (t[0] * 4 + 8) >> 4); put(1, (t[0] * 3 + t[1] + 7) >> 4); for (int k = 1; k < cw - 1; k++) { o[2 * k] = (t[k] * 3 + t[k - 1] + 8) >> 4; put(2 * k + 1, (t[k] * 3 + t[k + 1] + 7) >> 4); } put(2 * cw - 2, (t[cw - 1] * 3 + t[cw - 2] + 8) >> 4); put(2 * cw - 1, (t[cw - 1] * 4 + 7) >> 4); return; }
    if (rh == 1 && rv == 2) { const uint8_t *a = row(y >> 1), *b = row((y >> 1) + (y & 1 ? 1 : -1)); const int bias = y & 1 ? 2 : 1; for (int k = 0; k < w; k++) o[k] = (a[k] * 3 + b[k] + bias) >> 2; return; }
    const uint8_t* i = row(y / rv); for (int k = 0; k < w; k++) o[k] = i[k / rh];
  }
  Image run(Span in) {
    s = in; pos = 2; bool eoi = false;
    while (!eoi) { while (pos < s.n && s.p[pos] != 0xff) pos++; while (pos < s.n && s.p[pos] == 0xff) pos++; if (pos >= s.n) { if (!got) bad("JPEG 資料不完整"); break; } const int m = s.p[pos++]; if (m == 0xd9) { eoi = true; break; } if (m == 0 || m == 1 || (m >= 0xd0 && m <= 0xd8)) continue; const size_t l = s.be16(pos); if (l < 2) bad("JPEG 區段錯誤"); const Span d = s.sub(pos + 2, l - 2); pos += l;
      switch (m) { case 0xc0: case 0xc1: sof(d); break; case 0xc2: prog = true; sof(d); break; case 0xc4: dht(d); break; case 0xdd: rst = d.be16(0); break; case 0xda: scan(d); break;
        case 0xdb: for (size_t o = 0; o < d.n;) { const int x = d.at(o++); if ((x & 15) > 3) bad("JPEG 量化表錯誤"); for (int i = 0; i < 64; i++) { q[x & 15][ZZ[i]] = x >> 4 ? d.be16(o) : d.at(o); o += x >> 4 ? 2 : 1; } } break;
        case 0xe0: if (d.n >= 5 && !memcmp(d.p, "JFIF", 5)) jfif = true; break; case 0xe1: if (d.n >= 6 && !memcmp(d.p, "Exif\0", 6)) orient = exif_orient(d); break; case 0xee: if (d.n >= 12 && !memcmp(d.p, "Adobe", 5)) adobe = d.at(11); break;
        default: if (m >= 0xc3 && m <= 0xcf && m != 0xc8 && m != 0xcc) bad("不支援的 JPEG 編碼方式"); } }
    if (!got) bad("JPEG 缺少影格標頭"); for (auto& x : c) if (hm % x.h || vm % x.v) bad("不支援的 JPEG 取樣比例");
    for (auto& x : c) { x.stride = x.bw * 8; x.px.resize((size_t)x.stride * x.bh * 8); par_rows(x.bh, (int64_t)x.bw * x.bh * 64, [&](int a, int b) { for (int y = a; y < b; y++) for (int i = 0; i < x.bw; i++) idct(&x.co[((size_t)y * x.bw + i) * 64], q[x.tq], &x.px[(size_t)y * 8 * x.stride + i * 8], x.stride); }); std::vector<int16_t>().swap(x.co); }
    Image m; m.w = w; m.h = h; m.ch = 3; m.orient = orient; m.px.resize((size_t)w * h * 3); const int n = c.size(); const bool ycc = n == 3 ? (jfif || (adobe >= 0 ? adobe != 0 : !(c[0].id == 'R' && c[1].id == 'G' && c[2].id == 'B'))) : n == 4 && adobe == 2;
    par_rows(h, (int64_t)w * h * 3, [&](int a, int b) { std::vector<uint8_t> t((size_t)w * 4 + 16); std::vector<int> tmp(w + 16); uint8_t* r[4]; for (int i = 0; i < 4; i++) r[i] = t.data() + (size_t)i * w; constexpr int F = 1 << 15; auto cr_r = [](int v) { return (91881 * (v - 128) + F) >> 16; }; auto cb_b = [](int v) { return (116130 * (v - 128) + F) >> 16; }; auto g_ = [](int cb, int cr) { return (-22554 * (cb - 128) - 46802 * (cr - 128) + F) >> 16; };
      for (int y = a; y < b; y++) { for (int i = 0; i < n; i++) up(c[i], y, r[i], tmp); uint8_t* o = &m.px[(size_t)y * w * 3];
        if (n == 1) for (int x = 0; x < w; x++) o[3 * x] = o[3 * x + 1] = o[3 * x + 2] = r[0][x];
        else if (n == 3) { if (ycc) for (int x = 0; x < w; x++) { const int Y = r[0][x], cb = r[1][x], cr = r[2][x]; o[3 * x] = clip8(Y + cr_r(cr)); o[3 * x + 1] = clip8(Y + g_(cb, cr)); o[3 * x + 2] = clip8(Y + cb_b(cb)); } else for (int x = 0; x < w; x++) for (int i = 0; i < 3; i++) o[3 * x + i] = r[i][x]; }
        else for (int x = 0; x < w; x++) { int v[4] = {r[0][x], r[1][x], r[2][x], r[3][x]}; if (ycc) { const int Y = v[0], cb = v[1], cr = v[2]; v[0] = clip8(255 - (Y + cr_r(cr))); v[1] = clip8(255 - (Y + g_(cb, cr))); v[2] = clip8(255 - (Y + cb_b(cb))); } const int nk = v[3]; for (int i = 0; i < 3; i++) o[3 * x + i] = clip8(nk - mul255(255 - v[i], nk)); } } });  // CMYK 依 Adobe 慣例為反相
    return m;
  }
};

// ---------------------------------------------------------------- GIF（只取第一格）
inline Image gif(Span s) {
  const int W = s.le16(6), H = s.le16(8), f = s.at(10); check_size(W, H); size_t o = 13; std::vector<uint8_t> gp; if (f & 128) { const size_t n = 3 << ((f & 7) + 1); const Span d = s.sub(o, n); gp.assign(d.p, d.p + n); o += n; } int tr = -1;
  for (;;) { const int b = s.at(o++);
    if (b == 0x21) { const int l = s.at(o++); if (l == 0xf9 && s.at(o) >= 4) { if (s.at(o + 1) & 1) tr = s.at(o + 4); } while (const int k = s.at(o)) o += k + 1; o++; continue; }
    if (b != 0x2c) bad("GIF 沒有影像"); const int x0 = s.le16(o), y0 = s.le16(o + 2), w = s.le16(o + 4), h = s.le16(o + 6), g = s.at(o + 8); o += 9; if (!w || !h) bad("GIF 影像尺寸錯誤"); check_size(w, h); std::vector<uint8_t> pal = gp; if (g & 128) { const size_t n = 3 << ((g & 7) + 1); const Span d = s.sub(o, n); pal.assign(d.p, d.p + n); o += n; } pal.resize(768, 0);
    const int mb = s.at(o++); if (mb < 1 || mb > 11) bad("GIF 編碼錯誤"); std::vector<uint8_t> d; while (const int k = s.at(o)) { const Span q = s.sub(o + 1, k); d.insert(d.end(), q.p, q.p + k); o += k + 1; }
    std::vector<uint8_t> ix((size_t)w * h, 0); size_t n = 0; std::vector<uint16_t> pre(4096); std::vector<uint8_t> suf(4096), st(4097); const int clr = 1 << mb; int cb = mb + 1, nx = clr + 2, old = -1, first = 0; uint32_t bits = 0; int bn = 0; size_t p = 0;
    while (n < ix.size()) { while (bn < cb && p < d.size()) bits |= (uint32_t)d[p++] << bn, bn += 8; if (bn < cb) bad("GIF 資料不完整"); int c = bits & ((1 << cb) - 1); bits >>= cb; bn -= cb; if (c == clr) { cb = mb + 1; nx = clr + 2; old = -1; continue; } if (c == clr + 1) break; const int in = c; int k = 0; if (old < 0) { if (c >= clr) bad("GIF 編碼錯誤"); ix[n++] = first = c; old = c; continue; } if (c > nx || (c == nx && nx >= 4096)) bad("GIF 編碼錯誤"); if (c == nx) { st[k++] = first; c = old; } while (c >= clr) { if (k >= 4096) bad("GIF 編碼錯誤"); st[k++] = suf[c]; c = pre[c]; } st[k++] = first = c; while (k && n < ix.size()) ix[n++] = st[--k]; if (nx < 4096) { pre[nx] = old; suf[nx] = first; if (++nx == 1 << cb && cb < 12) cb++; } old = in; }
    Image m; m.w = W; m.h = H; m.ch = tr >= 0 ? 4 : 3; m.px.resize((size_t)W * H * m.ch); auto put = [&](size_t i, int v) { memcpy(&m.px[i * m.ch], &pal[v * 3], 3); if (m.ch == 4) m.px[i * 4 + 3] = v == tr ? 0 : 255; }; if (x0 || y0 || w < W || h < H) for (size_t i = 0; i < (size_t)W * H; i++) put(i, std::max(tr, 0));
    static const int is[4] = {0, 4, 2, 1}, ig[4] = {8, 8, 4, 2}; int pass = 0, y = 0; for (int r = 0; r < h; r++) { const int Y = y0 + ((g & 64) ? y : r); if (g & 64) { y += ig[pass]; while (y >= h && pass < 3) y = is[++pass]; } if (Y < H) for (int x = 0; x < w && x0 + x < W; x++) put((size_t)Y * W + x0 + x, ix[(size_t)r * w + x]); }
    return m; }
}
Image webp(Span s);  // 在 webp.h

// ---------------------------------------------------------------- 整理成 RGB
inline void orient(Image& m) {
  const int o = m.orient; if (o <= 1) return; const int W = m.w, H = m.h, C = m.ch, nw = o >= 5 ? H : W, nh = o >= 5 ? W : H; std::vector<uint8_t> d(m.px.size());
  for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) { int sx, sy; switch (o) { case 2: sx = W - 1 - x; sy = y; break; case 3: sx = W - 1 - x; sy = H - 1 - y; break; case 4: sx = x; sy = H - 1 - y; break; case 5: sx = y; sy = x; break; case 6: sx = y; sy = H - 1 - x; break; case 7: sx = W - 1 - y; sy = H - 1 - x; break; default: sx = W - 1 - y; sy = x; } memcpy(&d[((size_t)y * nw + x) * C], &m.px[((size_t)sy * W + sx) * C], C); }
  m.px.swap(d); m.w = nw; m.h = nh; m.orient = 1;
}
inline void flatten(Image& m) {  // 透明部分合成到白底
  if (m.ch != 4) return; const size_t n = (size_t)m.w * m.h; std::vector<uint8_t> d(n * 3);
  for (size_t i = 0; i < n; i++) { const uint8_t* p = &m.px[i * 4]; const int a = p[3]; for (int c = 0; c < 3; c++) { const int t = p[c] * a + 255 * (255 - a) + 128; d[i * 3 + c] = ((t >> 8) + t) >> 8; } } m.px.swap(d); m.ch = 3;
}
inline Image decode(const uint8_t* p, size_t n) {
  const Span s{p, n}; Image m;
  if (n >= 8 && !memcmp(p, "\x89PNG\r\n\x1a\n", 8)) m = png(s); else if (n >= 3 && p[0] == 0xff && p[1] == 0xd8 && p[2] == 0xff) { auto j = std::make_unique<Jpeg>(); m = j->run(s); } else if (n >= 13 && (!memcmp(p, "GIF87a", 6) || !memcmp(p, "GIF89a", 6))) m = gif(s); else if (n >= 16 && !memcmp(p, "RIFF", 4) && !memcmp(p + 8, "WEBP", 4)) m = webp(s); else bad("不支援的圖片格式（支援 PNG、JPEG、GIF、WebP）");
  orient(m); flatten(m); return m;
}

// ---------------------------------------------------------------- 縮放
// 縮放後的大小（單位 28 px），面積上限 4096 格：在上下取整的組合中選長寬比最接近原圖的
inline void smart_size(int W, int H, int& gw, int& gh) {
  double h = H / 28.0, w = W / 28.0; const double r = w / h; if (h * w > 4096) { h = sqrt(4096 / r); w = h * r; } const int hs[2] = {(int)floor(h), (int)ceil(h)}, ws[2] = {(int)floor(w), (int)ceil(w)}; double best = 1e300; gw = gh = 0; const double t = (double)H / W;
  for (int a : hs) for (int b : ws) if (a >= 1 && b >= 1 && (int64_t)a * b <= 4096) { const double e = fabs((double)a / b - t); if (e < best) best = e, gh = a, gw = b; }
  if (!gw) { gh = std::max(1, (int)nearbyint(h)); gw = std::max(1, (int)nearbyint(w)); }
}
// 與 torchvision 的 uint8 LANCZOS（antialias）相同：16 位元定點權重，先水平再垂直，中間結果也是 uint8
struct Kern { int k = 0, prec = 0; std::vector<int> x0, cnt; std::vector<int16_t> w; };
inline Kern lanczos(int in, int out) {
  const double sc = (double)in / out, fs = std::max(sc, 1.0), sup = 3.0 * fs; Kern r; r.k = (int)ceil(sup) * 2 + 1; r.x0.resize(out); r.cnt.resize(out); std::vector<double> d((size_t)out * r.k, 0.0); double mx = 0; auto sinc = [](double x) { return x == 0 ? 1.0 : sin(M_PI * x) / (M_PI * x); }; auto L = [&](double x) { return x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0.0; };
  for (int i = 0; i < out; i++) { const double c = sc * (i + 0.5); const int a = std::max((int)(c - sup + 0.5), 0), b = std::min((int)(c + sup + 0.5), in); double t = 0; for (int j = a; j < b; j++) t += d[(size_t)i * r.k + j - a] = L((j - c + 0.5) / fs); for (int j = a; j < b; j++) { double& v = d[(size_t)i * r.k + j - a]; if (t != 0) v /= t; mx = std::max(mx, v); } r.x0[i] = a; r.cnt[i] = b - a; }
  for (r.prec = 0; r.prec < 22; r.prec++) if ((int)(0.5 + mx * (1 << (r.prec + 1))) >= 1 << 15) break; r.w.resize(d.size()); for (size_t i = 0; i < d.size(); i++) r.w[i] = (int16_t)(d[i] < 0 ? -0.5 + d[i] * (1 << r.prec) : 0.5 + d[i] * (1 << r.prec)); return r;
}
inline std::vector<uint8_t> resize(const Image& m, int W, int H) {
  std::vector<uint8_t> a; const uint8_t* s = m.px.data(); int w = m.w;
  if (W != m.w) { const Kern k = lanczos(m.w, W); a.resize((size_t)W * m.h * 3); par_rows(m.h, (int64_t)W * m.h * k.k, [&](int y0, int y1) { for (int y = y0; y < y1; y++) { const uint8_t* r = s + (size_t)y * m.w * 3; uint8_t* o = &a[(size_t)y * W * 3]; for (int x = 0; x < W; x++, o += 3) { const int16_t* q = &k.w[(size_t)x * k.k]; const uint8_t* p = r + (size_t)k.x0[x] * 3; int v0 = 1 << (k.prec - 1), v1 = v0, v2 = v0; for (int j = 0; j < k.cnt[x]; j++) v0 += p[3 * j] * q[j], v1 += p[3 * j + 1] * q[j], v2 += p[3 * j + 2] * q[j]; o[0] = clip8(v0 >> k.prec); o[1] = clip8(v1 >> k.prec); o[2] = clip8(v2 >> k.prec); } } }); s = a.data(); w = W; }
  if (H == m.h) return W == m.w ? m.px : a; const Kern k = lanczos(m.h, H); std::vector<uint8_t> b((size_t)W * H * 3); const size_t st = (size_t)w * 3;
  par_rows(H, (int64_t)W * H * k.k, [&](int y0, int y1) { std::vector<int> t(st); for (int y = y0; y < y1; y++) { std::fill(t.begin(), t.end(), 1 << (k.prec - 1)); const int16_t* q = &k.w[(size_t)y * k.k]; for (int j = 0; j < k.cnt[y]; j++) { const uint8_t* r = s + (size_t)(k.x0[y] + j) * st; const int c = q[j]; for (size_t x = 0; x < st; x++) t[x] += r[x] * c; } uint8_t* o = &b[(size_t)y * st]; for (size_t x = 0; x < st; x++) o[x] = clip8(t[x] >> k.prec); } });
  return b;
}
}  // namespace img
#include "webp.h"
