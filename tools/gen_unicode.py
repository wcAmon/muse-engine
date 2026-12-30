#!/usr/bin/env python3
"""產生 src/unicode_tab.h：tokenizer 切詞用的 Unicode 分類（只在開發時執行一次，執行期不需要 Python）。"""
import unicodedata, sys
WS = {0x9,0xb,0xc,0x20,0x85,0xa0,0x1680,0x2028,0x2029,0x202f,0x205f,0x3000} | set(range(0x2000,0x200b))
def cls(c):
    if c in (0xa,0xd): return 1            # CR/LF
    if c in WS: return 2                   # 其他空白
    k = unicodedata.category(chr(c))
    if k in ('Lu','Lt'): return 3          # 大寫
    if k == 'Ll': return 4                 # 小寫
    if k in ('Lm','Lo'): return 5          # 無大小寫的字母
    if k[0] == 'M': return 6               # 附加符號
    if k[0] == 'N': return 7               # 數字
    return 0
out, prev = [], None
for c in range(0x110000):
    k = cls(c)
    if k != prev: out.append((c, k)); prev = k
with open(sys.argv[1], 'w') as f:
    f.write(f'// 由 tools/gen_unicode.py 產生（Unicode {unicodedata.unidata_version}），請勿手動修改\n// 每筆：起始碼位 << 3 | 類別；0 其他、1 換行、2 空白、3 大寫、4 小寫、5 無大小寫字母、6 附加符號、7 數字\n#pragma once\n#include <cstdint>\nstatic const uint32_t UNI_TAB[] = {{\n')
    for i in range(0, len(out), 12): f.write(','.join(str(c << 3 | k) for c, k in out[i:i+12]) + ',\n')
    f.write('};\n')
print(len(out), unicodedata.unidata_version)
