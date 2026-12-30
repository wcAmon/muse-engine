// WebP 解碼：VP8（有損，關鍵影格）、VP8L（無損）、ALPH、動畫的第一格。依 RFC 6386 / RFC 9649 撰寫，捨入方式與 libwebp 一致。由 image.h 引入。
#pragma once

namespace img {
// ---------------------------------------------------------------- VP8L
struct Vp8l {
  struct Code { Huff h; int one = -1; };
  struct Tr { int type, bits, w; std::vector<uint32_t> d; };
  Inflate z; size_t mem = 0;
  int sym(const Code& c) { return c.one >= 0 ? c.one : z.sym(c.h); }
  static int up(int v, int b) { return (int)(((int64_t)v + (1 << b) - 1) >> b); }
  void code(Code& c, int n) {
    std::vector<uint8_t> len(n, 0);
    if (z.get(1)) { const int two = z.get(1), a = z.get(z.get(1) ? 8 : 1); if (a >= n) bad("WebP 編碼表錯誤"); len[a] = 1; if (two) { const int b = z.get(8); if (b >= n) bad("WebP 編碼表錯誤"); len[b] = 1; } }
    else { static const uint8_t od[19] = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}; uint8_t cl[19] = {}; const int k = 4 + z.get(4); for (int i = 0; i < k; i++) cl[od[i]] = z.get(3); Code C; make(C, cl, 19);
      int mx = n; if (z.get(1)) { const int nb = 2 + 2 * z.get(3); mx = 2 + z.get(nb); if (mx > n) bad("WebP 編碼表錯誤"); } int prev = 8;
      for (int i = 0; i < n && mx-- > 0;) { z.fill(); const int s = sym(C); if (s < 16) { len[i++] = s; if (s) prev = s; continue; } int r = s == 16 ? 3 + z.get(2) : s == 17 ? 3 + z.get(3) : 11 + z.get(7); if (i + r > n) bad("WebP 編碼表錯誤"); while (r--) len[i++] = s == 16 ? prev : 0; } }
    make(c, len.data(), n);
  }
  void make(Code& c, const uint8_t* len, int n) { int k = 0, a = 0, sum = 0; for (int i = 0; i < n; i++) if (len[i]) k++, a = i, sum += 32768 >> len[i]; if (!k) bad("WebP 編碼表錯誤"); if (k == 1) { c.one = a; return; } if (sum != 32768 || !c.h.build(len, n)) bad("WebP 編碼表錯誤"); mem += c.h.t.size() * 4; if (mem > 256u << 20) bad("WebP 編碼表過大"); }
  int prefix(int c) { if (c < 4) return c + 1; const int e = (c - 2) >> 1; return ((2 + (c & 1)) << e) + z.get(e) + 1; }
  std::vector<uint32_t> stream(int w, int h, bool top) {
    std::vector<Tr> tr; int W = w, used = 0;
    if (top) while (z.get(1)) { Tr t; t.type = z.get(2); if (used >> t.type & 1) bad("WebP 轉換重複"); used |= 1 << t.type; t.bits = 0; t.w = W;
        if (t.type < 2) { t.bits = z.get(3) + 2; t.d = stream(up(W, t.bits), up(h, t.bits), false); }
        else if (t.type == 3) { const int n = z.get(8) + 1; t.d = stream(n, 1, false); for (int i = 1; i < n; i++) t.d[i] = add(t.d[i], t.d[i - 1]); t.d.resize(256, 0); t.bits = n <= 2 ? 3 : n <= 4 ? 2 : n <= 16 ? 1 : 0; W = up(W, t.bits); }
        tr.push_back(std::move(t)); }
    int cb = 0; if (z.get(1)) { cb = z.get(4); if (cb < 1 || cb > 11) bad("WebP 色彩快取錯誤"); } int mb = 0, mw = 0, ng = 1; std::vector<uint32_t> meta; if (top && z.get(1)) { mb = z.get(3) + 2; mw = up(W, mb); meta = stream(mw, up(h, mb), false); for (auto& v : meta) { v = v >> 8 & 0xffff; ng = std::max<int>(ng, v + 1); } }
    std::vector<std::array<Code, 5>> G(ng); for (auto& g : G) { code(g[0], 280 + (cb ? 1 << cb : 0)); code(g[1], 256); code(g[2], 256); code(g[3], 256); code(g[4], 40); }
    const size_t N = (size_t)W * h; std::vector<uint32_t> o(N), cache(cb ? 1 << cb : 0); auto put = [&](uint32_t v) { if (cb) cache[(0x1e35a7bdu * v) >> (32 - cb)] = v; }; size_t i = 0; int x = 0, y = 0; const int mask = mb ? (1 << mb) - 1 : ~0; const std::array<Code, 5>* g = &G[0];
    while (i < N) { if (!(x & mask) || !g) g = mb ? &G[meta[(size_t)(y >> mb) * mw + (x >> mb)]] : &G[0]; z.fill(); const int s = sym((*g)[0]);
      if (s < 256) { const uint32_t r = sym((*g)[1]), b = sym((*g)[2]); z.fill(); const uint32_t a = sym((*g)[3]); put(o[i++] = a << 24 | r << 16 | s << 8 | b); if (++x == W) x = 0, y++; }
      else if (s < 280) { const size_t l = prefix(s - 256); z.fill(); const int c = prefix(sym((*g)[4])); const int64_t d = c > 120 ? c - 120 : std::max<int64_t>(1, VP8L_DIST[2 * c - 2] + (int64_t)VP8L_DIST[2 * c - 1] * W); if ((size_t)d > i || l > N - i) bad("WebP 資料錯誤"); for (size_t k = 0; k < l; k++, i++) put(o[i] = o[i - d]); x += l % W; y += l / W; if (x >= W) x -= W, y++; g = nullptr; }
      else { if (s - 280 >= (int)cache.size()) bad("WebP 資料錯誤"); o[i++] = cache[s - 280]; if (++x == W) x = 0, y++; } }
    for (int k = (int)tr.size() - 1; k >= 0; k--) inverse(tr[k], o, h); return o;
  }
  static uint32_t add(uint32_t a, uint32_t b) { return (((a & 0xff00ff00) + (b & 0xff00ff00)) & 0xff00ff00) | (((a & 0x00ff00ff) + (b & 0x00ff00ff)) & 0x00ff00ff); }
  static uint32_t avg(uint32_t a, uint32_t b) { return (((a ^ b) & 0xfefefefe) >> 1) + (a & b); }
  template <class F> static uint32_t each(F f) { uint32_t r = 0; for (int s = 0; s < 32; s += 8) r |= (uint32_t)f(s) << s; return r; }
  static uint32_t pred(int m, uint32_t L, uint32_t T, uint32_t TR, uint32_t TL) {
    auto c = [](uint32_t v, int s) { return (int)(v >> s & 255); };
    switch (m) { case 1: return L; case 2: return T; case 3: return TR; case 4: return TL; case 5: return avg(avg(L, TR), T); case 6: return avg(L, TL); case 7: return avg(L, T); case 8: return avg(TL, T); case 9: return avg(T, TR); case 10: return avg(avg(L, TL), avg(T, TR));
      case 11: { int d = 0; for (int s = 0; s < 32; s += 8) d += abs(c(T, s) - c(TL, s)) - abs(c(L, s) - c(TL, s)); return d < 0 ? L : T; }
      case 12: return each([&](int s) { return clip8(c(L, s) + c(T, s) - c(TL, s)); }); case 13: { const uint32_t a = avg(L, T); return each([&](int s) { return clip8(c(a, s) + (c(a, s) - c(TL, s)) / 2); }); } default: return 0xff000000; }
  }
  static void inverse(const Tr& t, std::vector<uint32_t>& o, int h) {
    const int w = t.w;
    if (t.type == 0) { const int tw = up(w, t.bits); for (int y = 0; y < h; y++) { uint32_t* r = &o[(size_t)y * w]; const uint32_t* u = r - w; if (!y) { r[0] = add(r[0], 0xff000000); for (int x = 1; x < w; x++) r[x] = add(r[x], r[x - 1]); continue; } r[0] = add(r[0], u[0]); const uint32_t* m = &t.d[(size_t)(y >> t.bits) * tw]; for (int x = 1; x < w; x++) r[x] = add(r[x], pred(m[x >> t.bits] >> 8 & 15, r[x - 1], u[x], u[x + 1], u[x - 1])); } }  // 最右欄的 TR 正好是本列第一個像素（u[w]）
    else if (t.type == 1) { const int tw = up(w, t.bits); for (int y = 0; y < h; y++) { uint32_t* r = &o[(size_t)y * w]; const uint32_t* m = &t.d[(size_t)(y >> t.bits) * tw]; for (int x = 0; x < w; x++) { const uint32_t e = m[x >> t.bits], v = r[x]; const int8_t g = v >> 8; const int rd = (v >> 16) + ((int8_t)e * g >> 5), bl = v + ((int8_t)(e >> 8) * g >> 5) + ((int8_t)(e >> 16) * (int8_t)rd >> 5); r[x] = (v & 0xff00ff00) | (rd & 255) << 16 | (bl & 255); } } }
    else if (t.type == 2) for (auto& v : o) { const uint32_t g = v >> 8 & 255; v = (v & 0xff00ff00) | (((v & 0x00ff00ff) + (g << 16 | g)) & 0x00ff00ff); }
    else { const int pw = up(w, t.bits), bp = 8 >> t.bits, mk = (1 << t.bits) - 1; std::vector<uint32_t> d((size_t)w * h); for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) d[(size_t)y * w + x] = t.d[(o[(size_t)y * pw + (x >> t.bits)] >> 8 & 255) >> ((x & mk) * bp) & ((1 << bp) - 1)]; o.swap(d); }
  }
};

// ---------------------------------------------------------------- VP8
struct BoolDec {
  const uint8_t *p = nullptr, *e = nullptr; uint64_t v = 0; int n = -8; uint32_t r = 255;
  void init(Span s) { p = s.p; e = s.p + s.n; v = 0; n = -8; r = 255; }
  void load() { for (int i = 0; i < 6; i++) v = v << 8 | (p < e ? *p++ : 0); n += 48; }
  int get(int prob) { if (n < 0) load(); const uint32_t sp = 1 + (((r - 1) * prob) >> 8); const uint64_t b = (uint64_t)sp << n; int o; if (v >= b) v -= b, r -= sp, o = 1; else r = sp, o = 0; const int s = __builtin_clz(r) - 24; r <<= s; n -= s; return o; }
  int lit(int k) { int x = 0; while (k--) x = x << 1 | get(128); return x; }
  int slit(int k) { const int x = lit(k); return get(128) ? -x : x; }
  int opt(int k) { return get(128) ? slit(k) : 0; }
};
struct Vp8 {
  struct MB { uint8_t ym, uvm, seg, skip, b[16], inner; };  // ym：0 DC 1 V 2 H 3 TM 4 逐 4x4
  int w, h, mw, mh; std::vector<uint8_t> Y, U, V; std::vector<MB> mb; uint8_t P[4][8][3][11]; int dq[4][3][2]; BoolDec part[8];
  static int coefs(BoolDec& d, const uint8_t (*p)[3][11], int ctx, int n, const int* q, int16_t* o) {
    static const uint8_t band[17] = {0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0}, zz[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15}; static const uint8_t c3[] = {173, 148, 140, 0}, c4[] = {176, 155, 140, 135, 0}, c5[] = {180, 157, 141, 134, 130, 0}, c6[] = {254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0}; static const uint8_t* const cat[4] = {c3, c4, c5, c6};
    const uint8_t* t = p[band[n]][ctx];
    for (; n < 16; n++) { if (!d.get(t[0])) return n; while (!d.get(t[1])) { if (++n == 16) return 16; t = p[band[n]][0]; } int v; const auto nx = p[band[n + 1]];
      if (!d.get(t[2])) { v = 1; t = nx[1]; } else { if (!d.get(t[3])) v = !d.get(t[4]) ? 2 : 3 + d.get(t[5]); else if (!d.get(t[6])) { if (!d.get(t[7])) v = 5 + d.get(159); else { v = 7 + 2 * d.get(165); v += d.get(145); } } else { const int a = d.get(t[8]), c = 2 * a + d.get(t[9 + a]); v = 0; for (const uint8_t* k = cat[c]; *k; k++) v += v + d.get(*k); v += 3 + (8 << c); } t = nx[2]; }
      o[zz[n]] = (int16_t)((d.get(128) ? -v : v) * q[n > 0]); }
    return 16;
  }
  static void idct(const int16_t* in, uint8_t* o, int st) {
    int t[16]; auto m1 = [](int64_t a) { return int((a * 20091) >> 16) + (int)a; }; auto m2 = [](int64_t a) { return int((a * 35468) >> 16); };  // 損壞的檔案係數會很大，32 位元會溢位
    for (int i = 0; i < 4; i++) { const int a = in[i] + in[8 + i], b = in[i] - in[8 + i], c = m2(in[4 + i]) - m1(in[12 + i]), d = m1(in[4 + i]) + m2(in[12 + i]); t[i] = a + d; t[12 + i] = a - d; t[4 + i] = b + c; t[8 + i] = b - c; }
    for (int i = 0; i < 4; i++) { const int* r = t + 4 * i; uint8_t* p = o + i * st; const int a = r[0] + r[2] + 4, b = r[0] - r[2] + 4, c = m2(r[1]) - m1(r[3]), d = m1(r[1]) + m2(r[3]); p[0] = clip8(p[0] + ((a + d) >> 3)); p[3] = clip8(p[3] + ((a - d) >> 3)); p[1] = clip8(p[1] + ((b + c) >> 3)); p[2] = clip8(p[2] + ((b - c) >> 3)); }
  }
  static void block_pred(uint8_t* d, int st, int n, int mode, bool top, bool left) {  // d[-st..] 與 d[-1] 為鄰邊
    const uint8_t* A = d - st; if (mode == 0) { int s = 0, lg = n == 16 ? 4 : 3, v = 128; if (top) for (int i = 0; i < n; i++) s += A[i]; if (left) for (int i = 0; i < n; i++) s += d[i * st - 1]; if (top && left) v = (s + n) >> (lg + 1); else if (top || left) v = (s + n / 2) >> lg; for (int i = 0; i < n; i++) memset(d + i * st, v, n); return; }
    for (int i = 0; i < n; i++) { uint8_t* r = d + i * st; const int L = r[-1]; if (mode == 1) memcpy(r, A, n); else if (mode == 2) memset(r, L, n); else { const int k = L - A[-1]; for (int j = 0; j < n; j++) r[j] = clip8(A[j] + k); } }
  }
  static void sub_pred(uint8_t* d, int st, int mode, const uint8_t* tr) {  // tr：右上 4 個像素
    int A[8], L[4], E[9]; const int P = d[-st - 1]; for (int i = 0; i < 4; i++) A[i] = d[i - st], A[4 + i] = tr[i], L[i] = d[i * st - 1]; for (int i = 0; i < 4; i++) E[i] = L[3 - i], E[5 + i] = A[i]; E[4] = P;
    auto B = [&](int r, int c) -> uint8_t& { return d[r * st + c]; }; auto a3 = [](int x, int y, int z) { return (uint8_t)((x + 2 * y + z + 2) >> 2); }; auto a2 = [](int x, int y) { return (uint8_t)((x + y + 1) >> 1); }; auto E3 = [&](int i) { return a3(E[i - 1], E[i], E[i + 1]); }; auto E2 = [&](int i) { return a2(E[i], E[i + 1]); }; auto A3 = [&](int i) { return a3(i ? A[i - 1] : P, A[i], A[i + 1]); }; auto A2 = [&](int i) { return a2(A[i], A[i + 1]); };
    switch (mode) {
      case 0: { int v = 4; for (int i = 0; i < 4; i++) v += A[i] + L[i]; for (int i = 0; i < 4; i++) memset(d + i * st, v >> 3, 4); break; }
      case 1: for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) B(r, c) = clip8(L[r] + A[c] - P); break;
      case 2: for (int c = 0; c < 4; c++) { const uint8_t v = A3(c); for (int r = 0; r < 4; r++) B(r, c) = v; } break;
      case 3: memset(d, a3(P, L[0], L[1]), 4); memset(d + st, a3(L[0], L[1], L[2]), 4); memset(d + 2 * st, a3(L[1], L[2], L[3]), 4); memset(d + 3 * st, a3(L[2], L[3], L[3]), 4); break;
      case 4: for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) B(r, c) = r + c == 6 ? a3(A[6], A[7], A[7]) : A3(r + c + 1); break;
      case 5: for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) B(r, c) = E3(4 - r + c); break;
      case 6: B(3, 0) = E3(2); B(2, 0) = E3(3); B(3, 1) = B(1, 0) = E3(4); B(2, 1) = B(0, 0) = E2(4); B(3, 2) = B(1, 1) = E3(5); B(2, 2) = B(0, 1) = E2(5); B(3, 3) = B(1, 2) = E3(6); B(2, 3) = B(0, 2) = E2(6); B(1, 3) = E3(7); B(0, 3) = E2(7); break;
      case 7: B(0, 0) = A2(0); B(1, 0) = A3(1); B(2, 0) = B(0, 1) = A2(1); B(1, 1) = B(3, 0) = A3(2); B(2, 1) = B(0, 2) = A2(2); B(3, 1) = B(1, 2) = A3(3); B(2, 2) = B(0, 3) = A2(3); B(3, 2) = B(1, 3) = A3(4); B(2, 3) = A3(5); B(3, 3) = A3(6); break;
      case 8: B(3, 0) = E2(0); B(3, 1) = E3(1); B(2, 0) = B(3, 2) = E2(1); B(2, 1) = B(3, 3) = E3(2); B(2, 2) = B(1, 0) = E2(2); B(2, 3) = B(1, 1) = E3(3); B(1, 2) = B(0, 0) = E2(3); B(1, 3) = B(0, 1) = E3(4); B(0, 2) = E3(5); B(0, 3) = E3(6); break;
      default: B(0, 0) = a2(L[0], L[1]); B(0, 1) = a3(L[0], L[1], L[2]); B(0, 2) = B(1, 0) = a2(L[1], L[2]); B(0, 3) = B(1, 1) = a3(L[1], L[2], L[3]); B(1, 2) = B(2, 0) = a2(L[2], L[3]); B(1, 3) = B(2, 1) = a3(L[2], L[3], L[3]); B(2, 2) = B(2, 3) = B(3, 0) = B(3, 1) = B(3, 2) = B(3, 3) = L[3]; }
  }
  // 迴路濾波：st 為跨越邊界的方向，nx 為沿著邊界的方向。big = 巨集區塊邊界
  static int c7(int v) { return v < -128 ? -128 : v > 127 ? 127 : v; }
  static void edge(uint8_t* p, int st, int nx, int n, int E, int I, int hv, bool big, bool simple) {
    for (int i = 0; i < n; i++, p += nx) { const int p1 = p[-2 * st], p0 = p[-st], q0 = p[0], q1 = p[st]; if (4 * abs(p0 - q0) + abs(p1 - q1) > 2 * E + 1) continue; bool hev = true;
      if (!simple) { const int p3 = p[-4 * st], p2 = p[-3 * st], q2 = p[2 * st], q3 = p[3 * st]; if (abs(p3 - p2) > I || abs(p2 - p1) > I || abs(p1 - p0) > I || abs(q3 - q2) > I || abs(q2 - q1) > I || abs(q1 - q0) > I) continue; hev = abs(p1 - p0) > hv || abs(q1 - q0) > hv; 
        if (!hev && big) { const int a = c7(3 * (q0 - p0) + c7(p1 - q1)), a1 = (27 * a + 63) >> 7, a2 = (18 * a + 63) >> 7, a3 = (9 * a + 63) >> 7; p[-3 * st] = clip8(p2 + a3); p[-2 * st] = clip8(p1 + a2); p[-st] = clip8(p0 + a1); p[0] = clip8(q0 - a1); p[st] = clip8(q1 - a2); p[2 * st] = clip8(q2 - a3); continue; } }
      const int a = 3 * (q0 - p0) + (hev ? c7(p1 - q1) : 0), a1 = c7(a + 4) >> 3, a2 = c7(a + 3) >> 3; p[-st] = clip8(p0 + a2); p[0] = clip8(q0 - a1); if (!hev) { const int a3 = (a1 + 1) >> 1; p[-2 * st] = clip8(p1 + a3); p[st] = clip8(q1 - a3); } }
  }
  void decode(Span s) {
    const uint32_t tag = s.le24(0); if (tag & 1) bad("WebP 影格不是關鍵影格"); if (s.at(3) != 0x9d || s.at(4) != 1 || s.at(5) != 0x2a) bad("WebP 影格標頭錯誤"); w = s.le16(6) & 0x3fff; h = s.le16(8) & 0x3fff; check_size(w, h); mw = (w + 15) >> 4; mh = (h + 15) >> 4; const size_t p1 = tag >> 5; BoolDec d; d.init(s.sub(10, p1));
    d.lit(2); int seg = d.lit(1), umap = 0, ab = 0, sq[4] = {}, sl[4] = {}, sp[3] = {255, 255, 255}; if (seg) { umap = d.lit(1); if (d.lit(1)) { ab = d.lit(1); for (int& x : sq) x = d.opt(7); for (int& x : sl) x = d.opt(6); } if (umap) for (int& x : sp) x = d.lit(1) ? d.lit(8) : 255; }
    const int simple = d.lit(1), level = d.lit(6), sharp = d.lit(3), ld = d.lit(1); int rd[4] = {}, md[4] = {}; if (ld && d.lit(1)) { for (int& x : rd) if (d.lit(1)) x = d.slit(6); for (int& x : md) if (d.lit(1)) x = d.slit(6); }
    const int np = 1 << d.lit(2); { size_t o = 10 + p1, q = o + 3 * (np - 1); s.sub(o, 3 * (np - 1)); for (int i = 0; i < np; i++) { const size_t left = s.n - q, l = i == np - 1 ? left : std::min<size_t>(left, s.le24(o + 3 * i)); part[i].init(s.sub(q, l)); q += l; } }
    const int q0 = d.lit(7), y1d = d.opt(4), y2d = d.opt(4), y2a = d.opt(4), uvd = d.opt(4), uva = d.opt(4); auto cq = [](int v) { return v < 0 ? 0 : v > 127 ? 127 : v; };
    for (int i = 0; i < 4; i++) { const int q = !seg ? q0 : ab ? sq[i] : q0 + sq[i]; dq[i][0][0] = VP8_DCQ[cq(q + y1d)]; dq[i][0][1] = VP8_ACQ[cq(q)]; dq[i][1][0] = VP8_DCQ[cq(q + y2d)] * 2; dq[i][1][1] = std::max(8, VP8_ACQ[cq(q + y2a)] * 155 / 100); dq[i][2][0] = std::min<int>(132, VP8_DCQ[cq(q + uvd)]); dq[i][2][1] = VP8_ACQ[cq(q + uva)]; }
    d.lit(1); { uint8_t* c = &P[0][0][0][0]; for (int i = 0; i < 1056; i++) c[i] = d.get(VP8_COEF_UPD[i]) ? d.lit(8) : VP8_COEF_DEF[i]; } const int ns = d.lit(1), ps = ns ? d.lit(8) : 0;
    // 每個巨集區塊的模式
    mb.resize((size_t)mw * mh); { std::vector<uint8_t> top((size_t)mw * 4, 0); for (int y = 0; y < mh; y++) { uint8_t left[4] = {}; for (int x = 0; x < mw; x++) { MB& m = mb[(size_t)y * mw + x]; uint8_t* T = &top[x * 4]; m.seg = umap ? (d.get(sp[0]) ? 2 + d.get(sp[2]) : d.get(sp[1])) : 0; m.skip = ns ? d.get(ps) : 0; m.ym = !d.get(145) ? 4 : d.get(156) ? 2 + d.get(128) : d.get(163);
          if (m.ym == 4) for (int i = 0; i < 16; i++) { const uint8_t* p = &VP8_BMODE[(T[i & 3] * 10 + left[i >> 2]) * 9]; static const int8_t tree[18] = {0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -5, -6, -4, 14, -7, 16, -8, -9}; int k = 0; while ((k = tree[k + d.get(p[k >> 1])]) > 0) {} m.b[i] = T[i & 3] = left[i >> 2] = -k; }
          else { static const uint8_t im[4] = {0, 2, 3, 1}; memset(T, im[m.ym], 4); memset(left, im[m.ym], 4); }
          m.uvm = !d.get(142) ? 0 : !d.get(114) ? 1 : 2 + d.get(183); } } }
    const int ys = mw * 16, us = mw * 8; Y.assign((size_t)ys * mh * 16, 0); U.assign((size_t)us * mh * 8, 0); V.assign((size_t)us * mh * 8, 0); struct Nz { uint8_t y[4], u[2], v[2], y2; }; std::vector<Nz> top(mw, Nz{});
    for (int y = 0; y < mh; y++) { Nz L{}; BoolDec& t = part[y & (np - 1)];
      for (int x = 0; x < mw; x++) { MB& m = mb[(size_t)y * mw + x]; Nz& T = top[x]; int16_t c[25][16]; bool any = false; memset(c, 0, sizeof c);
        if (m.skip) { const uint8_t a = T.y2, b = L.y2; T = Nz{}; L = Nz{}; if (m.ym == 4) T.y2 = a, L.y2 = b; }
        else { int first = 0, ty = 3; if (m.ym != 4) { int16_t* e = c[24]; const int n = coefs(t, P[1], T.y2 + L.y2, 0, dq[m.seg][1], e); T.y2 = L.y2 = n > 0; first = 1; ty = 0; int b[16]; for (int i = 0; i < 4; i++) { const int a1 = e[i] + e[12 + i], b1 = e[4 + i] + e[8 + i], c1 = e[4 + i] - e[8 + i], d1 = e[i] - e[12 + i]; b[i] = a1 + b1; b[4 + i] = c1 + d1; b[8 + i] = a1 - b1; b[12 + i] = d1 - c1; } for (int i = 0; i < 4; i++) { const int *r = b + 4 * i, a1 = r[0] + r[3], b1 = r[1] + r[2], c1 = r[1] - r[2], d1 = r[0] - r[3]; c[4 * i][0] = (a1 + b1 + 3) >> 3; c[4 * i + 1][0] = (c1 + d1 + 3) >> 3; c[4 * i + 2][0] = (a1 - b1 + 3) >> 3; c[4 * i + 3][0] = (d1 - c1 + 3) >> 3; } }
          for (int i = 0; i < 16; i++) { uint8_t &a = T.y[i & 3], &l = L.y[i >> 2]; const int n = coefs(t, P[ty], a + l, first, dq[m.seg][0], c[i]); a = l = n > first; any |= n > 1 || c[i][0]; }
          for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) { uint8_t *tu = k ? T.v : T.u, *lu = k ? L.v : L.u, &a = tu[i & 1], &l = lu[i >> 1]; int16_t* o = c[16 + 4 * k + i]; const int n = coefs(t, P[2], a + l, 0, dq[m.seg][2], o); a = l = n > 0; any |= n > 1 || o[0]; } }
        m.inner = m.ym == 4 || any;
        // 重建：先在帶邊框的小緩衝裡預測並加上殘差，再寫回
        uint8_t wy[17 * 32], wc[9 * 32]; uint8_t* o = wy + 32 + 1; uint8_t* sy = &Y[(size_t)y * 16 * ys + x * 16]; memset(wy, 127, 32); if (y) { memcpy(o - 32, sy - ys, 16); if (x < mw - 1) memcpy(o - 16, sy - ys + 16, 4); else memset(o - 16, sy[15 - ys], 4); o[-33] = x ? sy[-ys - 1] : 129; } for (int i = 0; i < 16; i++) o[i * 32 - 1] = x ? sy[i * ys - 1] : 129;
        if (m.ym != 4) { block_pred(o, 32, 16, m.ym, y > 0, x > 0); if (any) for (int i = 0; i < 16; i++) idct(c[i], o + (i >> 2) * 128 + (i & 3) * 4, 32); }
        else { uint8_t tr[4]; memcpy(tr, o - 16, 4); for (int i = 0; i < 16; i++) { uint8_t* q = o + (i >> 2) * 128 + (i & 3) * 4; sub_pred(q, 32, m.b[i], (i & 3) == 3 ? tr : q - 28); if (any) idct(c[i], q, 32); } }
        for (int i = 0; i < 16; i++) memcpy(sy + i * ys, o + i * 32, 16);
        for (int k = 0; k < 2; k++) { uint8_t *q = wc + 32 + 1, *su = &(k ? V : U)[(size_t)y * 8 * us + x * 8]; memset(wc, 127, 32); if (y) { memcpy(q - 32, su - us, 8); q[-33] = x ? su[-us - 1] : 129; } for (int i = 0; i < 8; i++) q[i * 32 - 1] = x ? su[i * us - 1] : 129; block_pred(q, 32, 8, m.uvm, y > 0, x > 0); if (any) for (int i = 0; i < 4; i++) idct(c[16 + 4 * k + i], q + (i >> 1) * 128 + (i & 1) * 4, 32); for (int i = 0; i < 8; i++) memcpy(su + i * us, q + i * 32, 8); } } }
    // 迴路濾波（預測使用濾波前的像素，所以整張重建完再做）
    if (level || seg) for (int y = 0; y < mh; y++) for (int x = 0; x < mw; x++) { const MB& m = mb[(size_t)y * mw + x]; int l = !seg ? level : ab ? sl[m.seg] : level + sl[m.seg]; if (ld) { l += rd[0]; if (m.ym == 4) l += md[0]; } l = l < 0 ? 0 : l > 63 ? 63 : l; if (!l || !level) continue; int I = l; if (sharp) { I >>= sharp > 4 ? 2 : 1; I = std::min(I, 9 - sharp); } I = std::max(I, 1); const int E = 2 * l + I, hv = l >= 40 ? 2 : l >= 15 ? 1 : 0; uint8_t* a = &Y[(size_t)y * 16 * ys + x * 16];
        if (x) edge(a, 1, ys, 16, E + 4, I, hv, true, simple); if (m.inner) for (int i = 4; i < 16; i += 4) edge(a + i, 1, ys, 16, E, I, hv, false, simple); if (y) edge(a, ys, 1, 16, E + 4, I, hv, true, simple); if (m.inner) for (int i = 4; i < 16; i += 4) edge(a + i * ys, ys, 1, 16, E, I, hv, false, simple); if (simple) continue;
        for (auto* pl : {&U, &V}) { uint8_t* b = &(*pl)[(size_t)y * 8 * us + x * 8]; if (x) edge(b, 1, us, 8, E + 4, I, hv, true, false); if (m.inner) edge(b + 4, 1, us, 8, E, I, hv, false, false); if (y) edge(b, us, 1, 8, E + 4, I, hv, true, false); if (m.inner) edge(b + 4 * us, us, 1, 8, E, I, hv, false, false); } }
  }
  void rgb(uint8_t* out, int ch) const {
    const int ys = mw * 16, us = mw * 8, cw = (w + 1) / 2, hh = (h + 1) / 2;
    par_rows(h, (int64_t)w * h * 3, [&](int a, int b) { std::vector<uint8_t> t((size_t)w * 2 + 4);
      for (int y = a; y < b; y++) { const int n = y >> 1, f = std::min(std::max(y & 1 ? n + 1 : n - 1, 0), hh - 1);
        for (int k = 0; k < 2; k++) { const uint8_t *N = &(k ? V : U)[(size_t)n * us], *F = &(k ? V : U)[(size_t)f * us]; uint8_t* o = &t[k * w]; o[0] = (3 * N[0] + F[0] + 2) >> 2; for (int x = 1; x < cw; x++) { const int s = N[x - 1] + N[x] + F[x - 1] + F[x] + 8; o[2 * x - 1] = (((s + 2 * (N[x] + F[x - 1])) >> 3) + N[x - 1]) >> 1; if (2 * x < w) o[2 * x] = (((s + 2 * (N[x - 1] + F[x])) >> 3) + N[x]) >> 1; } if (!(w & 1)) o[w - 1] = (3 * N[cw - 1] + F[cw - 1] + 2) >> 2; }
        const uint8_t *yy = &Y[(size_t)y * ys], *u = &t[0], *v = &t[w]; uint8_t* o = out + (size_t)y * w * ch; for (int x = 0; x < w; x++, o += ch) { const int l = yy[x] * 19077 >> 8; o[0] = clip8((l + (v[x] * 26149 >> 8) - 14234) >> 6); o[1] = clip8((l - (u[x] * 6419 >> 8) - (v[x] * 13320 >> 8) + 8708) >> 6); o[2] = clip8((l + (u[x] * 33050 >> 8) - 17685) >> 6); } } });
  }
};
inline Image webp(Span s) {
  s.n = std::min<size_t>(s.n, 8 + (size_t)s.le32(4)); bool ext = false, al = false; int cw = 0, ch = 0, x0 = 0, y0 = 0, fw = 0, fh = 0, ori = 1; Span alph{nullptr, 0}, fr{nullptr, 0}; bool ll = false;
  auto walk = [&](auto& self, Span q, bool nested) -> void { for (size_t o = 0; o + 8 <= q.n;) { const char* t = (const char*)q.p + o; const size_t l = q.le32(o + 4); if (l > q.n - o - 8) { if (fr.p) return; bad("WebP 資料不完整"); } const Span d = q.sub(o + 8, l); o += 8 + l + (l & 1);
      if (!memcmp(t, "VP8X", 4) && !nested) { ext = true; al = d.at(0) & 0x10; cw = d.le24(4) + 1; ch = d.le24(7) + 1; check_size(cw, ch); } else if (!memcmp(t, "EXIF", 4)) ori = exif_orient(d); else if (fr.p) continue;
      else if (!memcmp(t, "ANMF", 4) && !nested) { x0 = d.le24(0) * 2; y0 = d.le24(3) * 2; self(self, d.sub(16, d.n - 16), true); } else if (!memcmp(t, "ALPH", 4)) alph = d; else if (!memcmp(t, "VP8 ", 4)) fr = d; else if (!memcmp(t, "VP8L", 4)) fr = d, ll = true; } };
  walk(walk, s.sub(12, s.n - 12), false); if (!fr.p) bad("WebP 沒有影像"); Image m;
  if (ll) { if (fr.at(0) != 0x2f) bad("WebP 標頭錯誤"); const uint32_t b = fr.le32(1); fw = (b & 0x3fff) + 1; fh = (b >> 14 & 0x3fff) + 1; if (b >> 29) bad("WebP 版本不支援"); check_size(fw, fh); if (!ext) al = b >> 28 & 1; Vp8l v{Inflate{fr.p + 5, fr.p + fr.n}}; const auto px = v.stream(fw, fh, true); m.ch = al ? 4 : 3; m.px.resize((size_t)fw * fh * m.ch); uint8_t* o = m.px.data(); const bool ua = b >> 28 & 1; for (uint32_t c : px) { o[0] = c >> 16; o[1] = c >> 8; o[2] = c; if (al) o[3] = ua ? c >> 24 : 255; o += m.ch; } }
  else { auto v = std::make_unique<Vp8>(); v->decode(fr); fw = v->w; fh = v->h; m.ch = al ? 4 : 3; m.px.resize((size_t)fw * fh * m.ch); v->rgb(m.px.data(), m.ch);
    if (al) { std::vector<uint8_t> A((size_t)fw * fh, 255); if (alph.p) { const int f = alph.at(0), flt = f >> 2 & 3; if ((f & 3) > 1) bad("WebP 透明度編碼錯誤"); if (!(f & 3)) { const Span r = alph.sub(1, A.size()); memcpy(A.data(), r.p, r.n); } else { Vp8l L{Inflate{alph.p + 1, alph.p + alph.n}}; const auto px = L.stream(fw, fh, true); for (size_t i = 0; i < px.size(); i++) A[i] = px[i] >> 8; }
          if (flt) for (int y = 0; y < fh; y++) { uint8_t* r = &A[(size_t)y * fw]; const uint8_t* u = r - fw; for (int x = 0; x < fw; x++) { int p; if (!x) p = y ? u[0] : 0; else if (!y) p = r[x - 1]; else p = flt == 1 ? r[x - 1] : flt == 2 ? u[x] : clip8(r[x - 1] + u[x] - u[x - 1]); r[x] += p; } } }
      for (size_t i = 0; i < A.size(); i++) m.px[i * 4 + 3] = A[i]; } }
  m.w = fw; m.h = fh; m.orient = ori; if (!ext || (cw == fw && ch == fh && !x0 && !y0)) return m;
  if (x0 + fw > cw || y0 + fh > ch) bad("WebP 影格超出畫布"); Image c; c.w = cw; c.h = ch; c.ch = m.ch; c.orient = ori; c.px.assign((size_t)cw * ch * c.ch, 0); for (int y = 0; y < fh; y++) memcpy(&c.px[((size_t)(y0 + y) * cw + x0) * c.ch], &m.px[(size_t)y * fw * c.ch], (size_t)fw * c.ch); return c;
}
}  // namespace img
