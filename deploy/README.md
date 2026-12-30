# 做成常駐服務（systemd user unit 範例）

假設專案放在 `~/projects/muse-engine`；放在別處請先改 `muse-engine.service` 裡的路徑。

```bash
cp deploy/muse-engine.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start muse-engine          # 約 3 秒就緒
journalctl --user -u muse-engine -f         # 每個請求一行紀錄
systemctl --user enable muse-engine         # 要開機自動啟動才需要
```

要知道的事：

- **port 用 8130**，要換就改 `muse-engine.service` 的 `--port`。
- **顯示記憶體**：需要約 20 GB，加上最多 16 GB 的對話快取。其他模型服務若把整張卡占滿，這個服務會啟動失敗並說明剩多少。反過來，想在它執行時啟動別的大模型，先用 `--cache-gb` 限制快取，或停掉它。
- **共用 GPU 時兩邊都會變慢**：300 W 功耗上限是整張卡共用的。
- 只監聽 127.0.0.1，沒有驗證機制。要給別台機器用，請放在有驗證的 gateway 後面，不要直接改成 `--host 0.0.0.0`。
- `systemctl --user stop` 會立刻結束，進行中的請求會斷線。
