# 從 RFC 6386（VP8）與 RFC 9649（WebP）的文字檔抽出解碼需要的常數表。用法：python3 -I gen_webp_tab.py rfc6386.txt rfc9649.txt > src/webp_tab.h
import re, sys
def clean(p):
    s = open(p, encoding='utf-8', errors='replace').read()
    s = re.sub(r'\n[^\n]*\[Page \d+\]\n\f?\n?[^\n]*RFC \d+[^\n]*\n', '\n', s); return s.replace('\f', '')
a, b = clean(sys.argv[1]), clean(sys.argv[2])
def nums(s, start, n, lo, hi):
    i = s.index(start); i = s.index('{', i); j = s.index('---- End code block', i); body = re.sub(r'/\*.*?\*/', '', s[i:j], flags=re.S); v = [int(x) for x in re.findall(r'-?\d+', body)][:n]
    assert len(v) == n and min(v) >= lo and max(v) <= hi, (start, len(v), min(v), max(v)); return v
def emit(t, name, dims, v):
    print('static const %s %s%s = {' % (t, name, ''.join('[%d]' % d for d in dims)));
    for i in range(0, len(v), 33): print('  ' + ','.join(map(str, v[i:i + 33])) + ',')
    print('};')
print('// 由 tools/gen_webp_tab.py 從 RFC 6386 / RFC 9649 產生，勿手動修改\n#pragma once\n#include <cstdint>')
emit('uint8_t', 'VP8_COEF_UPD', [1056], nums(a, 'const Prob coeff_update_probs [4] [8] [3] [num_dct_tokens-1] =', 1056, 0, 255))
emit('uint8_t', 'VP8_COEF_DEF', [1056], nums(a, 'const Prob default_coeff_probs [4] [8] [3] [num_dct_tokens - 1] =', 1056, 0, 255))
i = a.index('11.5.  Subblock Mode Probability Table', a.index('11.4.  Chroma Modes')); emit('uint8_t', 'VP8_BMODE', [900], nums(a[i:], '[num_intra_bmodes-1] =', 900, 1, 255))
emit('uint8_t', 'VP8_DCQ', [128], nums(a, 'static const int dc_qlookup[QINDEX_RANGE] =', 128, 4, 157))
i = a.index('static const int ac_qlookup[QINDEX_RANGE] ='); emit('uint16_t', 'VP8_ACQ', [128], nums(a[i:], 'ac_qlookup', 128, 4, 284))
i = b.index('pixel offset (xi, yi) is as follows'); m = re.findall(r'\((-?\d+), (-?\d+)\)', b[i:b.index('Figure 20', i)]); assert len(m) == 120 and len(set(m)) == 120
emit('int8_t', 'VP8L_DIST', [240], [int(x) for p in m for x in p])
