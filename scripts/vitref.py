# 視覺測試的標準答案（只供離線測試）。需要 vLLM、transformers、torch 的環境：
#   python -I scripts/vitref.py pre [輸出目錄]   圖片解碼（vLLM 的處理流程）與 pixel_values：testdata/vit/{in,in2} -> <輸出目錄>/{out,out2}
#   python -I scripts/vitref.py feat <名稱...>   視覺編碼器的 PyTorch f32 對照與中間層：讀 out/<名稱>.pv，寫 out/<名稱>.feat 等
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; D = ROOT + 'models/muse-glimmer-1.5-30b-nvfp4-uncensored/'; O = ROOT + 'testdata/vit/out/'
if sys.argv[1] == 'pre':
    import numpy as np
    from vllm.multimodal.media.image import ImageMediaIO
    from transformers import AutoImageProcessor
    p = AutoImageProcessor.from_pretrained(D); Q = (sys.argv[2] if len(sys.argv) > 2 else ROOT + 'testdata/vit') + '/'; print(type(p).__name__, p.resample)
    for a, b in (('in', 'out'), ('in2', 'out2')):
        a = ROOT + 'testdata/vit/' + a + '/'; b = Q + b + '/'; os.makedirs(b, exist_ok=True)
        for f in sorted(os.listdir(a)):
            try: im = ImageMediaIO().load_bytes(open(a + f, 'rb').read())
            except Exception as e: print(f, 'ERR', str(e)[:100]); continue
            im = getattr(im, 'media', im); x = np.asarray(im); o = p(images=im, return_tensors='np'); g = o['image_grid_thw'][0]; pv = np.asarray(o['pixel_values'], dtype=np.float32)
            with open(b + f + '.rgb', 'wb') as h: h.write(np.array([x.shape[1], x.shape[0]], dtype=np.int32).tobytes()); h.write(x.tobytes())
            with open(b + f + '.pv', 'wb') as h: h.write(np.array([g[1], g[2]], dtype=np.int32).tobytes()); h.write(pv.tobytes())
    sys.exit()
import sys, json, struct, math, numpy as np, torch, torch.nn.functional as F, time
import glob; T = {}
for f in sorted(glob.glob(D + '*.safetensors')):
    fh = open(f, 'rb'); n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        if k.startswith('model.vision'): T[k] = (f, 8 + n + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], v['shape'])
def raw(k): f, o, n, d, s = T[k]; return torch.from_numpy(np.fromfile(f, dtype=np.uint8, count=n, offset=o).copy()).cuda(), d, s
def bf(k): r, d, s = raw(k); assert d == 'BF16'; return r.view(torch.bfloat16).view(s).float()
e = torch.arange(256); s_, ex, m = (e >> 7), (e >> 3) & 15, e & 7
E4 = torch.where(ex == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (ex - 7.0)) * torch.where(s_ == 1, -1.0, 1.0); E4 = E4.cuda()
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]).cuda()
def w8(p):
    r, d, s = raw(p + '.weight'); assert d == 'F8_E4M3', d; c, d2, s2 = raw(p + '.weight_scale_inv'); assert d2 == 'U8'
    return E4[r.long()].view(s) * (2.0 ** (c.float() - 127)).view(s2).repeat_interleave(32, 1), bf(p + '.bias')
def w4(p):
    r, d, s = raw(p + '.weight'); c, d2, s2 = raw(p + '.weight_scale'); g, _, _ = raw(p + '.weight_scale_2'); g = g.view(torch.float32)
    v = torch.stack([FP4[(r & 15).long()], FP4[(r >> 4).long()]], -1).view(s[0], -1); return v * E4[c.long()].view(s2).repeat_interleave(16, 1) * g, bf(p + '.bias')
P = 'model.vision_tower.'
def mx8(x):  # 模擬 MXFP8 activation
    s = x.shape; b = x.view(-1, s[-1] // 32, 32); e = torch.ceil(torch.log2(b.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448)); y = b * 2.0 ** -e
    a = y.abs(); q = torch.floor(torch.log2(a.clamp_min(2.0 ** -6))); u = 2.0 ** (q - 3); y = torch.sign(y) * (torch.round(a / u) * u).clamp_max(448); return (y * 2.0 ** e).view(s)
def run(name, quant, save):
    d = np.fromfile(O + name + '.pv', dtype=np.int32, count=2); gh, gw = int(d[0]), int(d[1]); x = torch.from_numpy(np.fromfile(O + name + '.pv', dtype=np.float32, offset=8)).cuda().view(gh * gw, 1176)
    Q = mx8 if quant else (lambda v: v)
    x = x @ bf(P + 'patch_embedder.patch_embedding.weight').T; tab = bf(P + 'patch_embedder.position_embedding_table.weight')
    def ax(G): g = (np.arange(G, dtype=np.float32) + .5) * np.float32(32 / G) - .5; f = np.floor(g).astype(np.int64); return f, g - f
    hf, hr = ax(gh); wf, wr = ax(gw); pos = torch.zeros(gh, gw, 1536).cuda()
    for a, wa in ((hf, 1 - hr), (hf + 1, hr)):
        for b, wb in ((wf, 1 - wr), (wf + 1, wr)):
            ok = ((a >= 0) & (a < 32))[:, None] & ((b >= 0) & (b < 32))[None]; w = wa[:, None] * wb[None] * ok
            idx = a.clip(0, 31)[:, None] * 32 + b.clip(0, 31)[None]; pos += tab[torch.from_numpy(idx).cuda()] * torch.from_numpy(w.astype(np.float32)).cuda()[..., None]
    ln = lambda x, n: F.layer_norm(x, (1536,), bf(P + n + '.weight'), bf(P + n + '.bias'), 1e-5)
    x = ln(x + pos.view(-1, 1536), 'ln_pre')
    ph, pw = math.ceil(gh / 32) * 32, math.ceil(gw / 32) * 32; I = np.full((ph, pw), -1); I[:gh, :gw] = np.arange(gh * gw).reshape(gh, gw); I = I.reshape(ph // 32, 32, pw // 32, 32).transpose(0, 2, 1, 3).reshape(-1, 1024)
    seg = [(i[i >= 0]) for i in I]; perm = np.concatenate(seg); lens = [len(s) for s in seg]; x = x[torch.from_numpy(perm).cuda()]; r, c = np.divmod(perm, gw)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 48, 2).float().cuda() / 48)); fr = torch.cat([torch.outer(torch.from_numpy(c + 1).float().cuda(), inv), torch.outer(torch.from_numpy(r + 1).float().cuda(), inv)], -1); fr = torch.cat([fr, fr], -1); co, si = fr.cos()[:, None], fr.sin()[:, None]
    rot = lambda q: q * co + torch.cat([-q[..., 48:], q[..., :48]], -1) * si
    dump = {'pre': x}
    for l in range(50):
        L = f'{P}layers.{l}.'; h = Q(ln(x, f'layers.{l}.norm1')); q, k, v = [F.linear(h, *w8(L + 'attn.' + n)).view(-1, 16, 96) for n in ('q_proj', 'k_proj', 'v_proj')]; q, k = rot(q), rot(k)
        full = l % 4 == 3 or l == 49; ls = [gh * gw] if full else lens; o = []; p0 = 0
        for n in ls: a, b, c_ = [t[p0:p0 + n].transpose(0, 1)[None] for t in (q, k, v)]; o.append(F.scaled_dot_product_attention(a, b, c_)[0].transpose(0, 1).reshape(n, 1536)); p0 += n
        x = x + F.linear(Q(torch.cat(o)), *w8(L + 'attn.proj')); h = F.linear(ln(x, f'layers.{l}.norm2'), *w4(L + 'mlp.fc1')); x = x + F.linear(Q(F.gelu(h)), *w8(L + 'mlp.fc2'))
        if l in (0, 3, 24, 49): dump[f'l{l}'] = x
        if save and l in (0, 3, 24, 49): print(name, l, 'rms', x.pow(2).mean().sqrt().item(), 'max', x.abs().max().item())
    y = torch.empty_like(x); y[torch.from_numpy(perm).cuda()] = x; y = ln(y, 'ln_post'); od = np.arange(gh * gw).reshape(gh // 2, 2, gw // 2, 2).transpose(0, 2, 1, 3).reshape(-1); y = y[torch.from_numpy(od).cuda()].view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)
    y = F.gelu(y @ bf('model.vision_adapter.fc1.weight').T); y = F.gelu(y @ bf('model.vision_adapter.fc2.weight').T); y = y @ bf('model.vision_projection.weight').T; y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5); dump['feat'] = y
    if save:
        for k, v in dump.items(): v.cpu().numpy().astype(np.float32).tofile(O + name + '.' + k)
    return dump
for n in sys.argv[2:]:
    t = time.time(); a = run(n, False, True); b = run(n, True, False); cs = lambda a, b: F.cosine_similarity(a, b, -1)
    print(n, 'f32 對 MXFP8 模擬：', {k: '%.5f/%.5f' % (cs(a[k], b[k]).mean().item(), cs(a[k], b[k]).min().item()) for k in a}, '%.1fs' % (time.time() - t), flush=True)
