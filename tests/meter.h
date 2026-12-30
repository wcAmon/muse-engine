// 效能測試共用的電錶：在量測期間取樣瞬時功率（累計電能計數器落後約一秒，不可用），並用 NVML GPM 讀實際的 DRAM 利用率與 tensor core 使用率
#pragma once
#include <nvml.h>
#include <atomic>
#include <chrono>
#include <thread>
struct Meter {
  nvmlDevice_t d; nvmlGpmSample_t a = nullptr, b = nullptr; bool gpm = false; std::atomic<bool> stop{true}; std::thread th; double sum = 0; int n = 0;
  double W = 0, dram = 0, tensor = 0, cap = 0, clk = 0;  // 平均功率、DRAM 流量（GB/s，讀加寫）、tensor core 忙碌比例（%）、被功耗上限降頻的時間比例（%）、平均 SM 時脈
  double sc = 0, sk = 0;
  Meter() { nvmlInit_v2(); nvmlDeviceGetHandleByIndex_v2(0, &d); nvmlGpmSupport_t s; s.version = NVML_GPM_SUPPORT_VERSION; gpm = nvmlGpmQueryDeviceSupport(d, &s) == NVML_SUCCESS && s.isSupportedDevice; if (gpm) { nvmlGpmSampleAlloc(&a); nvmlGpmSampleAlloc(&b); } }
  void begin() { sum = sc = sk = 0; n = 0; stop = false; if (gpm) nvmlGpmSampleGet(d, a); th = std::thread([this] { while (!stop) { nvmlFieldValue_t v{}; v.fieldId = NVML_FI_DEV_POWER_INSTANT; nvmlDeviceGetFieldValues(d, 1, &v); sum += v.value.uiVal / 1e3; n++; unsigned long long r = 0; nvmlDeviceGetCurrentClocksEventReasons(d, &r); sc += (r & nvmlClocksEventReasonSwPowerCap) != 0; unsigned c = 0; nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &c); sk += c; std::this_thread::sleep_for(std::chrono::milliseconds(5)); } }); }
  void end() { if (gpm) nvmlGpmSampleGet(d, b); stop = true; th.join(); if (n) W = sum / n, cap = 100 * sc / n, clk = sk / n; if (!gpm) return; nvmlGpmMetricsGet_t g{}; g.version = NVML_GPM_METRICS_GET_VERSION; g.numMetrics = 2; g.sample1 = a; g.sample2 = b; g.metrics[0].metricId = NVML_GPM_METRIC_DRAM_BW_UTIL; g.metrics[1].metricId = NVML_GPM_METRIC_ANY_TENSOR_UTIL; if (nvmlGpmMetricsGet(&g) == NVML_SUCCESS) { dram = g.metrics[0].value / 100 * 1792; tensor = g.metrics[1].value; } }
};
