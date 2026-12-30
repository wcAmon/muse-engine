// 極簡 HTTP/1.1 伺服器：每條連線一個執行緒，支援 keep-alive、chunked 請求本文與 SSE 串流
#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>

struct HttpReq {
  std::string method, path, body; std::map<std::string, std::string> hdr;  // 標頭名稱為小寫
  const std::string& header(const char* k) const { static const std::string e; auto i = hdr.find(k); return i == hdr.end() ? e : i->second; }
};

struct HttpConn {
  static constexpr size_t MAX_BODY = 256u << 20, MAX_HDR = 64u << 10;
  int fd; std::string in; bool keep = true, broken = false, streaming = false;
  explicit HttpConn(int f) : fd(f) {}

  bool fill(int timeout_ms) {
    pollfd p{fd, POLLIN, 0}; if (poll(&p, 1, timeout_ms) <= 0) return false;
    char b[65536]; const ssize_t n = recv(fd, b, sizeof b, 0); if (n <= 0) { broken = true; return false; }
    in.append(b, n); return true;
  }
  bool write(const char* p, size_t n) {
    while (n && !broken) { const ssize_t k = send(fd, p, n, MSG_NOSIGNAL); if (k < 0 && errno == EINTR) continue; if (k <= 0) { broken = true; break; } p += k; n -= k; }
    return !broken;
  }
  bool write(const std::string& s) { return write(s.data(), s.size()); }
  // 對方是否已經斷線（不取走資料）
  bool closed() { if (broken) return true; char c; const ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT); if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) broken = true; return broken; }

  // 回傳 0：沒有更多請求；1：成功；其他：HTTP 錯誤碼
  int read(HttpReq& r) {
    size_t e; while ((e = in.find("\r\n\r\n")) == std::string::npos) { if (in.size() > MAX_HDR) return 431; if (!fill(in.empty() ? 120000 : 10000)) return 0; }
    r = {}; size_t p = in.find("\r\n"); const std::string line = in.substr(0, p); const size_t a = line.find(' '), b = line.rfind(' ');
    if (a == std::string::npos || b <= a) return 400;
    r.method = line.substr(0, a); r.path = line.substr(a + 1, b - a - 1); r.path = r.path.substr(0, r.path.find('?')); keep = line.substr(b + 1) != "HTTP/1.0";
    while (p < e) {
      const size_t s = p + 2, q = std::min(in.find("\r\n", s), e), c = in.find(':', s); p = q; if (c == std::string::npos || c >= q) continue;
      std::string k = in.substr(s, c - s); for (char& x : k) if (x >= 'A' && x <= 'Z') x += 32;
      size_t v = c + 1; while (v < q && (in[v] == ' ' || in[v] == '\t')) v++; r.hdr[k] = in.substr(v, q - v);
    }
    in.erase(0, e + 4); std::string cn = r.header("connection"); for (char& x : cn) if (x >= 'A' && x <= 'Z') x += 32; if (cn == "close") keep = false; else if (cn == "keep-alive") keep = true;
    if (r.header("expect") == "100-continue") write("HTTP/1.1 100 Continue\r\n\r\n");
    if (r.header("transfer-encoding") == "chunked") {
      for (;;) {
        size_t l; while ((l = in.find("\r\n")) == std::string::npos) if (!fill(30000)) return 0;
        char* end; const size_t n = strtoul(in.c_str(), &end, 16); if (end == in.c_str() || r.body.size() + n > MAX_BODY) return 413;
        while (in.size() < l + 2 + n + 2) if (!fill(30000)) return 0;
        r.body.append(in, l + 2, n); in.erase(0, l + 2 + n + 2); if (!n) break;
      }
    } else if (!r.header("content-length").empty()) {
      const size_t n = strtoull(r.header("content-length").c_str(), nullptr, 10); if (n > MAX_BODY) return 413;
      in.reserve(n); while (in.size() < n) if (!fill(30000)) return 0;
      r.body.assign(in, 0, n); in.erase(0, n);
    }
    return 1;
  }
  static const char* reason(int c) { switch (c) { case 200: return "OK"; case 400: return "Bad Request"; case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 413: return "Payload Too Large"; case 431: return "Request Header Fields Too Large"; case 503: return "Service Unavailable"; default: return "Error"; } }
  bool reply(int code, const std::string& body, const char* type = "application/json") {
    return write("HTTP/1.1 " + std::to_string(code) + " " + reason(code) + "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) + (keep ? "\r\n\r\n" : "\r\nConnection: close\r\n\r\n") + body);
  }
  // SSE：以 chunked 傳送，結束後連線仍可重用
  bool sse_begin() { streaming = true; return write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"); }
  bool sse(const std::string& data) { char h[24]; snprintf(h, sizeof h, "%zx\r\n", data.size() + 8); return write(h + ("data: " + data) + "\n\n\r\n"); }
  bool sse_end() { return write("0\r\n\r\n"); }
};

struct HttpServer {
  int fd = -1;
  // 失敗時回傳 false（例如 port 已被占用）
  bool listen_on(const char* host, int port) {
    fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0); int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); if (inet_pton(AF_INET, host, &a.sin_addr) != 1) return false;
    return bind(fd, (sockaddr*)&a, sizeof a) == 0 && listen(fd, 64) == 0;
  }
  void serve(const std::function<void(HttpConn&, HttpReq&)>& h) {
    for (;;) {
      const int c = accept4(fd, nullptr, nullptr, SOCK_CLOEXEC); if (c < 0) continue;
      int one = 1; setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); timeval tv{60, 0}; setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
      std::thread([c, &h] {
        HttpConn k(c); HttpReq r;
        while (k.keep && !k.broken) { const int s = k.read(r); if (s == 0) break; if (s != 1) { k.keep = false; k.reply(s, "{\"error\":{\"message\":\"無法解析的 HTTP 請求\",\"type\":\"BadRequestError\",\"param\":null,\"code\":" + std::to_string(s) + "}}"); break; } h(k, r); }
        shutdown(c, SHUT_WR); close(c);
      }).detach();
    }
  }
};
