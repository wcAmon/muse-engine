#!/bin/bash
# 啟動 muse-server，參數直接傳給它（./run.sh --help 看說明）。還沒建置過就先建置。
cd "$(dirname "$0")" || exit 1
[ -x build/muse-server ] || make -j"$(nproc)" || exit 1
exec build/muse-server "$@"
