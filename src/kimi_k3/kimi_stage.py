# Copied unchanged (below this header) from Siddhant Rajhans's published pipeline code for this
# competition, https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code
# (Apache License 2.0, see LICENSE in this folder). We use it as a tool to run Kimi-K3's open
# weights; what we add is in src/features/kimi.py and src/models/kimi_model.py.
#!/usr/bin/env python3
# The INT3 Kimi-K3 reader as a likelihood set for ll_member_k3.py (mode 'kint3'). Reads texts.tsv
# (<row>\t<escaped text>, rows in the order to score), scores every passage behind the Kimi chat prefix on both T4s
# (kimi_reader.run_groups: passes over the 1.19 TB weights, each serving one token group per GPU), and appends to out.tsv one
# line per row: <row>\t<log p per token>\t<expected log p>\t<variance of log p>. Rows are dealt into passes in file order, so
# a short budget drops the last rows; a pass starts only if the time left covers it, and the script always exits 0.
#   python kimi_stage.py <texts.tsv> <out.tsv> --prefix <kimi_prefix.txt> [--budget S] [--max_tokens 512] [--group_tokens 70000]
import argparse, glob, json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kimi_reader as kr

def unesc(t):
    out, i = ([], 0)
    while i < len(t):
        c = t[i]
        if c == '\\' and i + 1 < len(t):
            n = t[i + 1]
            out.append({'n': '\n', 't': '\t', 'r': '\r', '\\': '\\'}.get(n, '\\' + n))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('texts')
    ap.add_argument('out')
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--budget', type=float, default=0)
    ap.add_argument('--max_tokens', type=int, default=512)
    ap.add_argument('--group_tokens', type=int, default=70000)
    ap.add_argument('--pass_s', type=float, default=1800)
    ap.add_argument('--gpu_banks', type=int, default=3)
    ap.add_argument('--pool_layers', default='', help='comma list of layers whose pooled states go to <out dir>/pooled.npz (the Kimi probe)')
    ap.add_argument('--full_rows', type=int, default=-1, help='rows past the first N (file order) are read only up to the deepest pooled layer, for the probe (-1: every row in full)')
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    roots = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/model-*-of-00094.safetensors', recursive=True)})
    r0 = [r for r in roots if os.path.exists(os.path.join(r, 'config.json'))][0]
    cfg = kr.Cfg(json.load(open(os.path.join(r0, 'config.json')))['text_config'])
    store = kr.Store(roots, threads=32, piece_mb=8, many=True)
    tok = kr.Tok(os.path.join(r0, 'tiktoken.model'))
    pre = tok.prefix(a.prefix)
    rows, seqs = ([], [])
    for line in open(a.texts, encoding='utf-8'):
        i, t = line.rstrip('\n').split('\t', 1)
        rows.append(i)
        seqs.append([pre[-1]] + tok.encode(unesc(t))[:a.max_tokens])
    ndev = max(1, torch.cuda.device_count())
    devs = [f'cuda:{d}' for d in range(ndev)]
    PL = tuple((int(x) for x in a.pool_layers.split(',') if x))
    prow, pst = ([], {k: [] for k in PL})
    nfull = len(seqs) if a.full_rows < 0 or not PL else min(a.full_rows, len(seqs))
    cap = a.group_tokens * ndev
    lens = np.array([len(s) for s in seqs])
    passes = []
    for lo, hi, kind in ((0, nfull, 'full'), (nfull, len(seqs), 'probe')):
        cur, used = ([], 0)
        for j in range(lo, hi):
            if cur and used + lens[j] > cap:
                passes.append((kind, cur))
                cur, used = ([], 0)
            cur.append(j)
            used += lens[j]
        if cur:
            passes.append((kind, cur))
    print(f'kimi_stage: {len(rows)} rows ({nfull} in full), {lens.sum()} tokens, {len(passes)} passes on {ndev} GPUs, tokenizer {tok.kind}, setup {time.time() - t0:.0f} s', flush=True)
    try:
        dq = kr.bench_dequant(store, cfg, torch.device(devs[0]), log=lambda s: print(s, flush=True))
    except Exception as e:
        print(f'kimi_stage: compiled dequant off ({e!r})'[:200], flush=True)
        dq = None
    depth = max(PL) + 1 if PL else cfg.L
    pass_s = {'full': a.pass_s, 'probe': a.pass_s * depth / cfg.L}
    done = 0
    probed = False
    with open(a.out, 'w') as fo:
        for p, (kind, mem) in enumerate(passes):
            left = a.budget - (time.time() - t0) if a.budget else 1e+18
            if left < 1.1 * pass_s[kind]:
                print(f'kimi_stage: stop before pass {p} ({kind}): {left:.0f} s left, a pass takes about {pass_s[kind]:.0f} s', flush=True)
                break
            load = np.zeros(ndev)
            members = [[] for _ in range(ndev)]
            for j in sorted(mem, key=lambda j: -lens[j]):
                d = int(np.argmin(load))
                members[d].append(j)
                load[d] += lens[j]
            tp = time.time()
            outs = kr.run_groups(store, cfg, pre[:-1], [(devs[d], [seqs[j] for j in members[d]]) for d in range(ndev) if members[d]], chunk=16, sub=4, log=lambda s: print(s, flush=True), stats_every=8, bank_host=True, gpu_banks=a.gpu_banks, dq_fn=dq, pool_layers=PL, layers=None if kind == 'full' else depth, final=kind == 'full')
            for o, mem_d in zip(outs, [m for m in members if m]):
                for k, j in enumerate(mem_d):
                    if PL:
                        prow.append(rows[j])
                        for L_ in PL:
                            pst[L_].append(o['pooled'][L_][k].numpy().astype(np.float16))
                    if kind != 'full':
                        continue
                    lp, en, m2 = (o['logp'][k], o['ent'][k], o['m2'][k])
                    var = np.maximum(m2 - en * en, 0.0)
                    fo.write(f'{rows[j]}\t' + ' '.join(('%.5f' % v for v in lp)) + '\t' + ' '.join(('%.5f' % -v for v in en)) + '\t' + ' '.join(('%.5f' % v for v in var)) + '\n')
            fo.flush()
            done += len(mem)
            pass_s[kind] = time.time() - tp
            if kind == 'full' and (not probed):
                pass_s['probe'] = pass_s['full'] * depth / cfg.L
            probed = probed or kind == 'probe'
            if PL:
                pz = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'pooled.npz')
                np.savez(pz + '.tmp.npz', rows=np.array(prow), **{f'pool_{L_}': np.stack(pst[L_]) for L_ in PL})
                os.replace(pz + '.tmp.npz', pz)
            print(f'kimi_stage: pass {p} ({kind}) done in {pass_s[kind]:.0f} s, {done}/{len(rows)} rows', flush=True)
            del outs
            torch.cuda.empty_cache()
    print(f'KIMI_STAGE_DONE {done}/{len(rows)} rows in {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    main()
