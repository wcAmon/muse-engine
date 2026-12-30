# muse-engine（RTX PRO 6000 Blackwell 版）

只用 C++ 與 CUDA toolkit 寫的單人推論引擎，執行期沒有 Python、PyTorch、vLLM、llama.cpp。只服務 **Muse-Glimmer-1.5-30B-NVFP4-Uncensored** 加 **DFlash-2 drafter**，對外是 OpenAI 相容的 HTTP 伺服器。

架構移植自我先前為 DGX Spark GB10 寫的同名引擎，核心 kernel、記憶體排列與預抓方式則針對 RTX PRO 6000 Blackwell Max-Q（96 GB、188 個 SM、300 W）重寫。改了什麼、為什麼，見 `docs/DEVLOG.md`。

## 需求與權重

- NVIDIA Blackwell GPU（`sm_120`），空閒顯示記憶體 22 GB 以上；其他架構無法編譯執行。
- Linux、CUDA 13.x toolkit（開發時為 13.5）、支援 C++17 的 g++；`nvcc` 要在 `PATH` 裡。

權重不在這個 repo 裡，請自行從 Hugging Face 下載，並遵守各自的授權與使用政策：

```bash
hf download Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored --local-dir models/muse-glimmer-1.5-30b-nvfp4-uncensored
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir models/muse-glimmer-1.5-30b-nvfp4-assistant
```

## 使用

```bash
make -j16                          # 建置 build/muse-server，約 11 秒
./run.sh --port 8123               # 啟動，約 3 秒就緒；不加參數時是 127.0.0.1:8000
curl -s localhost:8123/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"你好"}]}'
```

- **顯示記憶體**：啟動後約 20 GB，對話快取再加最多 16 GB（`--cache-gb`）。不足 22 GB 時會直接說明並結束。
- 與其他服務共用 GPU 時，兩邊都會變慢（功耗上限是共用的）。
- **沒有驗證機制**，預設只監聽 127.0.0.1；不要直接對外開放。
- **端點**：`/health`、`/metrics`、`/v1/models`、`/tokenize`、`/v1/chat/completions`（串流、工具呼叫、JSON schema、推理內容、圖片輸入）。
- **參數**：`./run.sh --help`。
- **多個請求**：最多 4 個輪流執行，其餘排隊。輪流執行不會增加總吞吐，需要高並行時請用 vLLM。
- **多段對話**：各有快取，從最長的共同前綴接著算，可回退、可分叉。
- 做成常駐服務的範例在 `deploy/`。

## 效能

同一台機器、同一份權重、同一組請求（`scripts/e2e.py`，2026-12-30 實測，經過 HTTP；5 題是中文、英文、程式、數學、翻譯，各 400 token）：

| 項目 | muse-engine | vLLM＋同一個 drafter | vLLM，不開推測解碼 |
|---|---|---|---|
| 短問答生成，貪婪（5 題平均） | **370 tok/s** | 184 | 74 |
| 短問答生成，預設溫度（5 題平均） | **346 tok/s** | 166 | 73 |
| 改寫程式碼（大量照抄） | **5,700 tok/s** | 826 | 67 |
| 短問答首字（新的 prompt） | **27–50 ms** | 52–61 ms | 59–72 ms |
| 12.6 萬 token 冷啟動，首字 | **15.8 秒** | 21.9 秒 | 21.9 秒 |
| 13 萬 token 對話續接約 2,300 個新 token，首字 | **0.41 秒** | 0.85 秒 | 0.85 秒 |
| 同上，之後的生成速度 | **254 tok/s** | 56 | 61 |

- vLLM 用本機的 `ghcr.io/local-inference-lab/vllm:release-10152026`。這一版載不進 NVFP4 的 embedding 與 drafter，所以把這兩者解量化成 bf16 才跑起來；主模型的權重維持 NVFP4 原樣。
- 原專案在 GB10 上：短問答 50–58 tok/s，12.6 萬 token 冷啟動 72.6 秒（取自它的 README；硬體不同，只供參考）。
- 生成速度依內容而定。`build/gen` 的 8 段提示各 300 token，溫度 1 平均 528 tok/s（中文 322、英文 383、程式 351、數學 493、翻譯 600、工具呼叫 710、JSON 950）。

單次前向（ms，連續執行時的實測值）：

| context 長度 | 1 個節點 | 16 | 64 | 128 | 批次 prefill |
|---|---|---|---|---|---|
| 2,100 | 10.2 | 10.7 | 13.2 | 18.2 | 1,792 個 165 ms（10,860 tok/s） |
| 32,768 | 10.7 | 11.1 | 14.5 | 20.6 | — |
| 65,536 | — | — | — | — | 1,792 個 227 ms（7,900 tok/s） |
| 131,072 | 11.3 | 12.5 | 18.7 | 28.8 | — |

每一步都要從 DRAM 讀完 14.9 GB 權重，以實測頻寬 1,650 GB/s 計，下限是 9.0 ms。**所有負載全程都撞到 300 W 功耗上限**，所以時間等於耗能除以 300 W；同一設定隨 GPU 溫度有約 ±3% 的變動。

## 精度

- 權重 NVFP4 原樣使用。16 位元 activation 拆成 3 個 FP4 digit 走 tensor core，誤差與 bf16 相當。
- 注意力：滑動視窗層（39 層）的 KV 為 16 位元；全域層（13 層）為 E4M3，這是長 context 速度的來源。
- 與 f32 精確注意力相比（每份文字約 3,000–4,000 token），平均每 token 的 NLL 差在 −0.015 到 +0.010 之間。
- 與 vLLM 的 logprob 對照（6 種塊長），NLL 差：
  - 5 份 4,000 token 的中文、英文、程式碼：都在 ±0.02 內。
  - 2 份不到 300 token 的短文：±0.04 內（可比較的位置只有約 130 個，本來就比較不準）。
  - 1 份 argparse 原始碼：平均 +0.06。這份文字特別不穩定，只改變注意力的加總順序（數學上等價）就會在 −0.11 到 +0.15 之間跳動，vLLM 的單次結果也在這個範圍內；同樣長度的其他文字只會變動約 0.005。
- 推測解碼不改變輸出分布：取樣用共享的 Gumbel 雜訊，36 項統計檢定無異常。
- 這個模型對極小的數值差異很敏感：等價算法之間 top-1 一致率約 90–95%、|Δlogp| 約 0.1–0.25 是常態。所以同一提示在快取狀態不同時（從頭算或接著算），貪婪輸出可能在某個字之後分歧。

## 測試

```bash
make test                          # 全部正確性檢查，約 100 秒，要空出 GPU
python3 scripts/test_all.py cpu    # 只跑其中一組：cpu、gpu、api
python3 scripts/soak.py 300        # 耐久測試：6 個客戶端混合各種請求 300 秒（最近一次 434 個請求、0 錯誤）
```

| 組別 | 內容 |
|---|---|
| cpu | tokenizer 50,354 筆、對話模板 3,000 筆、JSON schema 11,533 筆（都與官方實作比對，0 不符）；圖片解碼 96 張；圖片模糊測試；取樣統計 |
| gpu | tensor core 指令逐元素、注意力對 float64、快照／分叉／回退逐位元相同、視覺編碼器對 PyTorch、樹狀解碼、對 f32 精確注意力、對 vLLM logprob |
| api | 工具、schema、圖片、並行、取消、超長輸出後續接、12.6 萬 token 長對話裡找回 7 個檢查碼 |

**這個 repo 只附自己寫的提示與短文（`testdata/p_*.txt`、`ref_zh.txt`、`ref_code.txt`）**。其他測試資料含有第三方內容，所以沒有公開；缺資料的項目 `make test` 會標成「略過」。可以自己產生的：

- `scripts/tokref.py`、`chatref.py`、`schemaref.py`：tokenizer、對話模板、JSON schema 的對照資料。
- `scripts/mklong.py`：`long20k.txt`（快照與樹狀解碼測試）。
- `scripts/mkref.py`：vLLM 的 logprob 對照；`scripts/vitref.py`：圖片與視覺編碼器對照，圖片自備，放在 `testdata/vit/in`。

圖片解碼有 4 張刻意與 PIL 不同：16 位元灰階取高位元組（PIL 會飽和成全白），2 位元灰階的透明色依 PNG 規格處理。

量速度用 `build/gen`、`build/bench_fwd`、`build/bench_attn`、`build/bench_mm`、`build/bench_mma`、`build/bench_slot`（用法在各檔案第一行）。量測時 GPU 上不能有別的工作。

## 程式結構（`src/`）

- `model.*`、`k_mm*.cu`、`k_mm.inc`、`k_misc.cu`、`k_head.cu`：權重載入與重排、矩陣乘法、背景預抓、lm_head top-64。
- `k_attn.cu`、`k_kv.cu`：注意力（全域層 E4M3、滑動視窗層 16 位元）、位置編碼、KV 寫入。
- `layout.h`、`mma.h`、`kutil.h`、`ops.h`：記憶體排列、tensor core 指令、kernel 共用工具與啟動介面。
- `draft.*`、`k_draft.cu`、`spec.h`：DFlash-2 drafter、候選樹、共享 Gumbel 雜訊取樣。
- `engine.*`、`waiter.h`：KV 儲存、快照／分叉／回退、prefill、推測解碼、等待 GPU 的方式。
- `server.cu`、`http.h`、`chat.h`、`tokenizer.h`、`json.h`、`jsonschema.h`：伺服器、對話模板、tokenizer、限制輸出。
- `vision.*`、`vit.h`、`k_vit.cu`、`k_mm_v.cu`、`image.h`、`webp.h`、`media.h`：視覺編碼器與圖片解碼。

其他目錄：`tests/`（測試與量測程式）、`scripts/`（測試腳本與對照資料產生器，只在測試時用 Python）、`testdata/`、`tools/`（Unicode 與 WebP 常數表產生器）、`models/`（權重，已核對官方 sha256）。

## 已知限制

- 只支援這一組模型，尺寸都是編譯期常數；只在 `sm_120` 上編譯與測試過。
- 全域層用 E4M3 是速度與精度的取捨；上面的對照量不到損失，但沒有做過大型評測（例如 MMLU）。
- 成本模型（`Engine::set_cost`，決定每步驗證幾個候選）是在 300 W 下擬合的，換功耗上限要用 `build/bench_fwd` 重新量。
- 圖片只接受 `data:` URL，不會對外連線抓圖。

## 授權

程式碼以 [Apache License 2.0](LICENSE) 釋出。模型權重不包含在內，依各自的授權。
