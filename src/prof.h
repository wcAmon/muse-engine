// 階段計時：在 stream 上插入事件，彙總每種運算的 GPU 時間
#pragma once
#include "common.h"
#include <vector>
#include <map>
struct Prof { bool on = false; std::vector<std::pair<const char*, cudaEvent_t>> ev; size_t used = 0; std::vector<cudaEvent_t> pool; uint64_t* watch = nullptr; std::vector<uint64_t> wl = std::vector<uint64_t>(4096);
  void mark(const char* n, cudaStream_t s) { if (!on) return; if (used == pool.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); pool.push_back(e); } CK(cudaEventRecord(pool[used], s)); if (watch && used * 2 + 1 < wl.size()) { CK(cudaMemcpyAsync(&wl[used * 2], watch, 8, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(&wl[used * 2 + 1], watch + 16, 8, cudaMemcpyDeviceToHost, s)); } ev.emplace_back(n, pool[used++]); } };
extern Prof g_prof;
inline void prof_enable(bool b) { g_prof.on = b; }
inline void prof_reset() { g_prof.ev.clear(); g_prof.used = 0; }
void prof_print();
#define PROF(name) g_prof.mark(name, s)
