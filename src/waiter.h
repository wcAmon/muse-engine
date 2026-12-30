// 等 GPU 做完的方式：先睡掉預期時間的八成再空轉，既不會每步多等 CPU 喚醒的時間，也不會讓一顆核心整段空轉
#pragma once
#include "common.h"
#include <algorithm>
#include <thread>

struct Waiter {
  float mn[24] = {};
  void wait(cudaStream_t s, int kind, double t0) {  // t0：這件工作開始送出的時間；預期時間取同類工作上一次的耗時（只准慢慢變長），不會睡過頭
    float& m = mn[kind];
    if (m > 1) { const double z = m * 0.8 - (now_ms() - t0) - 0.2; if (z > 0.3) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(z)); }
    CK(cudaStreamSynchronize(s));
    const float d = float(now_ms() - t0); m = m > 0 ? std::min(m * 1.01f, d) : d;
  }
};
