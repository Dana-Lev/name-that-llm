# Copied unchanged from ntl-segrun by José Padilla (estopadilla), the newer version published in the
# public competition notebook https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab (it adds the
# per-text user-turn prefix, --user-template; shared code is open-source licensed under section 6b of
# the competition rules). src/features/glm.py runs it for the prefix runs only.
"""Score texts under a big model that does not fit on the GPUs, with ntl-segrun, one layer range at a time.

Two ways to give the model:
  --segs 'GLOB'   layer-segment GGUFs (one file per range, the GLM mirrors), or
  --model FIRST   a whole model, possibly split by size with gguf-split (Kimi-K3: 16 shards of ~48 GB), run by
                  layer ranges with ntl-segrun --layers; --plan gives the ranges ('S:E@M,...', M = first layer on
                  the second GPU) or 'auto' (from the tensor sizes in the shard headers and --gpu-gb per GPU).

Every text goes through segment k before segment k+1 is loaded, so each weight is read once per chunk.
The residual state between segments lives in one file on local disk, rewritten in place.
If the disk cannot hold the state of all texts, the texts are split into chunks (each chunk reads the
model again).

    python run_pipeline.py --bin BIN_DIR (--segs 'GLOB' | --model FIRST.gguf [--plan auto] [--gpu-gb 13])
        --csv train.csv --out OUT_DIR --tag flash
        [--work /tmp/ntl] [--prefix STR] [--max-text-tokens 320] [--seq-batch 8] [--state-dtype auto]
        [--limit N] [--deadline-s S] [--pack] [--ubatch-div P] [--budget-s S] [--prefetch [--prefetch-after F]]

--pack sorts the texts by token count (longest first) and packs them into padded decodes (see ntl-segrun.cpp);
the scores are put back in the input order. --budget-s is a hard limit for the whole call: every ntl-segrun call
gets the time left as its timeout, and after each segment the time of the rest is projected from the segments
done so far; if it does not fit, the call stops with exit code 3 (BudgetExceeded) and writes nothing.
--prefetch: once ntl-segrun has loaded segment k ("context ready"), a background thread reads segment k+1 once
(to /dev/null), so its pages are in the page cache when it is mapped; during the last segment it reads
--prefetch-after (e.g. the first segment of the next model). The same bytes, only earlier: scores are unchanged.

Writes OUT_DIR/{tag}_scores.npz (per-token logprob/entropy/m2/rank, offsets, ids), {tag}_features.csv
and {tag}_timing.json.
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features  # noqa: E402
import segio  # noqa: E402

CHAT_PREFIX = '[gMASK]<sop><|user|><|assistant|><think></think>'
# Kimi-K3 (its chat template with thinking on and no thinking-effort message): empty user turn, then the assistant
# turn with an empty think block, the text being the response
KIMI_PREFIX = ('<|open|>message role="user"<|sep|><|close|>message<|sep|><|end_of_msg|>'
               '<|open|>message role="assistant"<|sep|><|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>')


def seg_index(path):
    m = re.search(r'seg(\d+)-of-(\d+)', os.path.basename(path))
    assert m, path
    return int(m.group(1)), int(m.group(2))


def gguf_kv_u32(path, key):
    """Read one uint32 metadata value from a GGUF header without the gguf package."""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        _ver, _nt, nkv = struct.unpack('<IQQ', f.read(20))

        def rstr():
            (n,) = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf-8', 'replace')

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                it, n = struct.unpack('<IQ', f.read(12))
                if it in sizes:
                    f.seek(sizes[it] * n, 1)
                else:
                    for _ in range(n):
                        skip(it)
            else:
                f.seek(sizes[t], 1)

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack('<I', f.read(4))
            if k == key:
                assert t == 4, (key, t)
                return struct.unpack('<I', f.read(4))[0]
            skip(t)
    return None


_GG_SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


def gguf_header(path):
    """(metadata dict, {tensor name: (data offset, n_dims)}, data start) of one GGUF file; arrays of strings are
    skipped (vocabulary), other arrays are read as lists."""
    meta, tensors = {}, {}
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF', path
        _ver, nt, nkv = struct.unpack('<IQQ', f.read(20))

        def rstr():
            (n,) = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf-8', 'replace')

        def val(t):
            if t == 8:
                return rstr()
            if t == 9:
                it, n = struct.unpack('<IQ', f.read(12))
                if it == 8:
                    for _ in range(n):
                        rstr()
                    return None
                fmt = _GG_SCALAR[it]
                sz = struct.calcsize(fmt)
                return [struct.unpack(fmt, f.read(sz))[0] for _ in range(n)] if n <= 4096 else f.seek(sz * n, 1) and None
            fmt = _GG_SCALAR[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack('<I', f.read(4))
            meta[k] = val(t)
        for _ in range(nt):
            name = rstr()
            (nd,) = struct.unpack('<I', f.read(4))
            f.read(8 * nd)
            _typ, off = struct.unpack('<IQ', f.read(12))
            tensors[name] = off
        align = meta.get('general.alignment', 32)
        start = (f.tell() + align - 1) // align * align
    return meta, tensors, start


def split_files(first):
    """All shards of a gguf-split model from the first one (NAME-00001-of-000NN.gguf), else [first]."""
    m = re.match(r'(.*)-(\d{5})-of-(\d{5})\.gguf$', first)
    if not m:
        return [first]
    n = int(m.group(3))
    files = [f'{m.group(1)}-{i:05d}-of-{n:05d}.gguf' for i in range(1, n + 1)]
    missing = [p for p in files if not os.path.exists(p)]
    assert not missing, f'missing shards: {missing}'
    return files


def model_layout(first):
    """Metadata of the model and the bytes of each layer (sum over shards; 'blk.N.' tensors) and of the rest."""
    meta, per_layer, other = None, {}, {}
    for p in split_files(first):
        m, tensors, start = gguf_header(p)
        meta = meta or m
        size = os.path.getsize(p)
        items = sorted(tensors.items(), key=lambda kv: kv[1])
        for j, (name, off) in enumerate(items):
            nb = (items[j + 1][1] if j + 1 < len(items) else size - start) - off
            mm = re.match(r'blk\.(\d+)\.', name)
            if mm:
                per_layer[int(mm.group(1))] = per_layer.get(int(mm.group(1)), 0) + nb
            else:
                other[name] = nb
    return meta, per_layer, other


def auto_plan(n_layer, per_layer, head_bytes, gpu_bytes):
    """Greedy plan of (s, e, m): layers [s, m) on GPU 0 and [m, e) on GPU 1, each half within gpu_bytes;
    the output head (head_bytes) goes with the last layer on GPU 1."""
    plan, s = [], 0
    while s < n_layer:
        e, used = s, 0
        while e < n_layer and (e == s or used + per_layer[e] <= gpu_bytes):
            used += per_layer[e]
            e += 1
        m = e
        used = 0
        while e < n_layer and (e == m or used + per_layer[e] + (head_bytes if e == n_layer - 1 else 0) <= gpu_bytes):
            used += per_layer[e] + (head_bytes if e == n_layer - 1 else 0)
            e += 1
        plan.append((s, e, m if m < e else None))
        s = e
    return plan


def parse_plan(txt):
    plan = []
    for part in txt.split(','):
        rng, _, m = part.partition('@')
        s, e = (int(x) for x in rng.split(':'))
        plan.append((s, e, int(m) if m else None))
    return plan


def state_widths(meta, s, e):
    """(input width, output width) of the state of trunk layers [s, e); 0 = tokens / scores."""
    arch = meta['general.architecture']
    n_layer = meta[f'{arch}.block_count'] - meta.get(f'{arch}.nextn_predict_layers', 0)
    n_embd = meta[f'{arch}.embedding_length']
    if arch == 'kimi-k3':
        # residual stream + the cross-layer residual checkpoints stored before the boundary (layers 0, bs, 2bs, ...)
        bs = meta[f'{arch}.attn_res.block_size']

        def w(il):
            return (1 + (il + bs - 1) // bs) * n_embd
    elif arch == 'glm5-next':
        def w(il):
            return meta[f'{arch}.hyper_connection.count'] * n_embd
    else:
        def w(il):
            return n_embd
    return (w(s) if s > 0 else 0), (w(e) if e < n_layer else 0)


class BudgetExceeded(RuntimeError):
    """The time budget (--budget-s) is not enough: stop and let the caller fall back."""


class EarlyFailure(RuntimeError):
    """ntl-segrun failed before writing any output (model load or context reservation, e.g. out of GPU memory)."""


_PREFETCHED = {}


def prefetch(path):
    """Read a file once in a daemon thread (page cache warm-up for the next mmap); each file at most once."""
    path = os.path.realpath(path)
    if path in _PREFETCHED:
        return
    info = _PREFETCHED[path] = {'s': None}

    def read():
        t0 = time.time()
        with open(path, 'rb', buffering=0) as f:
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except (AttributeError, OSError):
                pass
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass
        info['s'] = time.time() - t0
    threading.Thread(target=read, daemon=True).start()


def run(cmd, log, timeout=None, on_ready=None):
    """Run one ntl-segrun call; on_ready() is called when it prints "context ready" (the model is loaded)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    expired = threading.Event()

    def kill():
        expired.set()
        p.kill()
    timer = threading.Timer(timeout, kill) if timeout is not None else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    lines = []
    for line in p.stdout:
        lines.append(line)
        if on_ready is not None and 'context ready' in line:
            on_ready()
            on_ready = None
    p.wait()
    if timer is not None:
        timer.cancel()
    out = ''.join(lines)
    if expired.is_set():
        with open(log, 'a') as lf:
            lf.write('$ ' + ' '.join(cmd) + '\n' + out + '\n[killed: timeout]\n')
        raise BudgetExceeded(f'timeout after {timeout:.0f} s: {" ".join(cmd)}')
    with open(log, 'a') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\n' + out)
    dt = time.time() - t0
    if p.returncode != 0:
        print('\n'.join(out.splitlines()[-40:]), flush=True)
        err = EarlyFailure if 'context ready' not in out else RuntimeError
        raise err(f'failed ({p.returncode}): {" ".join(cmd)}')
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--segs', default='', help='glob of the segment files')
    ap.add_argument('--model', default='', help='whole model (first shard of a gguf-split model), run by --plan')
    ap.add_argument('--plan', default='auto', help="with --model: 'S:E@M,...' or auto")
    ap.add_argument('--gpu-gb', type=float, default=13.0, help='auto plan: weight GiB per GPU')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--text-col', default='text')
    ap.add_argument('--id-col', default='id')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--work', default='/tmp/ntl')
    ap.add_argument('--prefix', default=CHAT_PREFIX, help="chat prefix before each text ('kimi' = KIMI_PREFIX)")
    ap.add_argument('--user-template', default='Write a single paragraph of about {n_words} words, with no title or headings.',
                    help="with '{user}' in --prefix: the user turn of each text ({n_words} = its word count)")
    ap.add_argument('--load-mode', default='', help='with --model: ntl-segrun --load-mode (default none)')
    ap.add_argument('--max-text-tokens', type=int, default=320)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--state-dtype', default='auto', help='auto | f32 | f16 | bf16')
    ap.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--disk-frac', type=float, default=0.8, help='share of the free work disk the state may use')
    ap.add_argument('--deadline-s', type=float, default=0, help='stop before starting a chunk after this many seconds')
    ap.add_argument('--pack', action='store_true', help='sort by length and pack padded decodes (ntl-segrun --pack)')
    ap.add_argument('--ubatch-div', type=int, default=1, help='n_ubatch = n_batch / P (pipeline parallel on 2 GPUs)')
    ap.add_argument('--budget-s', type=float, default=0, help='hard time limit of the whole call (0 = none)')
    ap.add_argument('--prefetch', action='store_true', help='read the next segment while the current one computes')
    ap.add_argument('--prefetch-after', default='', help='with --prefetch: file to read during the last segment')
    a = ap.parse_args()
    assert bool(a.segs) != bool(a.model), 'give --segs or --model'
    if a.prefix == 'kimi':
        a.prefix = KIMI_PREFIX
    try:
        main_run(a)
    except BudgetExceeded as e:
        print(f'[{a.tag}] BUDGET EXCEEDED: {e}', flush=True)
        sys.exit(3)


def user_prefix_tokens(a, segrun, tok_model, texts, tx, tk, log):
    """A prefix with a user turn that depends on the text: --prefix holds '{user}', replaced for each text by
    --user-template formatted with n_words (the text's word count), e.g. prvsiyan's GLM prefix
    '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>'.
    ntl-segrun tokenize takes one prefix for all texts, so the tokens are put together from two calls (exact: the
    special tokens split the string before BPE, so each plain-text piece is tokenized on its own):
      full = tokenize(texts, prefix with an empty user turn) = H + T + text   (H = up to '{user}', T = the rest)
      user = tokenize(user turns, prefix H)                    = H + U_i
    and each text gets H + U_i + T + text, with n_prefix = len(H + U_i + T). Checked on the first 3 texts
    against a tokenization with their whole prefix; if that check fails (a tokenizer where the pieces are not
    independent), the exact fallback tokenizes each group of texts that share the user turn with its whole prefix."""
    users = [a.user_template.format(n_words=len(t.split())) for t in texts]
    try:
        return _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log)
    except AssertionError as e:
        # exact fallback: one tokenize call per distinct user turn (texts with the same word count share it)
        print(f'[{a.tag}] user-turn prefix: piecewise tokens rejected ({e}); tokenizing by groups', flush=True)
    groups = {}
    for i, u in enumerate(users):
        groups.setdefault(u, []).append(i)
    seqs = [None] * len(texts)
    for j, (u, idx) in enumerate(groups.items()):
        gx, gk = tk + f'.g{j}.bin', tk + f'.g{j}_tok.bin'
        segio.write_texts(gx, [texts[i] for i in idx])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', gx, '--out', gk, '--prefix', a.prefix.replace('{user}', u),
             '--max-text-tokens', str(a.max_text_tokens)], log)
        for i, sq in zip(idx, segio.read_tokens(gk)):
            seqs[i] = sq
        os.remove(gx); os.remove(gk)
    print(f'[{a.tag}] user-turn prefix: {len(groups)} groups, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens; e.g. {users[0]!r}', flush=True)
    return seqs


def _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log):
    head = a.prefix.split('{user}')[0]
    run([segrun, 'tokenize', '--model', tok_model, '--texts', tx, '--out', tk, '--prefix', a.prefix.replace('{user}', ''),
         '--max-text-tokens', str(a.max_text_tokens)], log)
    full = segio.read_tokens(tk)
    ux, uk = tk + '.user_texts.bin', tk + '.user_tok.bin'
    segio.write_texts(ux, users)
    run([segrun, 'tokenize', '--model', tok_model, '--texts', ux, '--out', uk, '--prefix', head,
         '--max-text-tokens', '100000'], log)
    user = segio.read_tokens(uk)
    n_h = user[0][1]
    seqs = []
    for (f_ids, f_pre), (u_ids, u_pre) in zip(full, user):
        assert u_pre == n_h and f_pre >= n_h and list(f_ids[:n_h]) == list(u_ids[:n_h]), 'prefix head differs'
        seqs.append((np.concatenate([u_ids, f_ids[n_h:]]).astype('<i4'), len(u_ids) + f_pre - n_h))
    for i in range(min(3, len(texts))):
        one_x, one_k = tk + f'.check{i}.bin', tk + f'.check{i}_tok.bin'
        segio.write_texts(one_x, [texts[i]])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', one_x, '--out', one_k,
             '--prefix', a.prefix.replace('{user}', users[i]), '--max-text-tokens', str(a.max_text_tokens)], log)
        ids, pre = segio.read_tokens(one_k)[0]
        assert pre == seqs[i][1] and list(ids) == list(seqs[i][0]), f'user-prefix tokens differ for text {i}'
    print(f'[{a.tag}] user-turn prefix: head {n_h} tokens, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens (pieces checked on {min(3, len(texts))} texts); e.g. {users[0]!r}', flush=True)
    return seqs


def main_run(a):

    t_start = time.time()

    def left():
        return None if not a.budget_s else a.budget_s - (time.time() - t_start)

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')

    multi_gpu = False
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        multi_gpu = out.count('GPU ') > 1
    except FileNotFoundError:
        pass

    # the steps: (model file, extra ntl-segrun args, state width in, state width out)
    if a.segs:
        segs = sorted(glob.glob(a.segs), key=lambda p: seg_index(p)[0])
        assert segs, a.segs
        n_seg = seg_index(segs[0])[1]
        assert [seg_index(p)[0] for p in segs] == list(range(n_seg)), segs
        ranges = [(gguf_kv_u32(p, 'ntl.layer_start'), gguf_kv_u32(p, 'ntl.layer_end')) for p in segs]
        print(f'[{a.tag}] {n_seg} segments, layers {ranges}', flush=True)
        for (s0, e0), (s1, _e1) in zip(ranges, ranges[1:]):
            assert e0 == s1, ranges
        # state width: glm5-next hc*n_embd, glm-dsa n_embd (read from the first segment's metadata)
        n_embd = gguf_kv_u32(segs[0], 'glm5-next.embedding_length')
        if n_embd is not None:
            width = gguf_kv_u32(segs[0], 'glm5-next.hyper_connection.count') * n_embd
        else:
            width = gguf_kv_u32(segs[0], 'glm-dsa.embedding_length')
        steps = [(p, ['--split-mid'] if multi_gpu else [], width if k > 0 else 0, width if k < n_seg - 1 else 0)
                 for k, p in enumerate(segs)]
        tok_model = segs[0]
        pass_cols = 0
    else:
        assert not a.prefetch, '--prefetch is for --segs'
        meta, per_layer, other = model_layout(a.model)
        arch = meta['general.architecture']
        n_layer = meta[f'{arch}.block_count'] - meta.get(f'{arch}.nextn_predict_layers', 0)
        assert sorted(per_layer) == list(range(n_layer)), (n_layer, sorted(per_layer)[:5], len(per_layer))
        head = sum(v for k, v in other.items() if k.startswith('output'))
        print(f'[{a.tag}] {arch}, {n_layer} layers, {sum(per_layer.values())/2**30:.1f} GiB of layers '
              f'(min {min(per_layer.values())/2**30:.2f}, max {max(per_layer.values())/2**30:.2f}), '
              f'other {sum(other.values())/2**30:.2f} GiB (head {head/2**30:.2f})', flush=True)
        gpu = int(a.gpu_gb * 2**30)
        if a.plan == 'auto':
            plan = auto_plan(n_layer, per_layer, head, gpu if multi_gpu else 2 * gpu)
            if not multi_gpu:
                plan = [(s, e, None) for s, e, _m in plan]
        else:
            plan = parse_plan(a.plan)
        assert plan[0][0] == 0 and plan[-1][1] == n_layer and all(p[1] == q[0] for p, q in zip(plan, plan[1:])), plan
        segs, ranges, steps = [], [], []
        for s, e, m in plan:
            args = ['--layers', f'{s}:{e}'] + (['--load-mode', a.load_mode] if a.load_mode else [])
            if multi_gpu and m is not None:
                args += ['--split-mid', '--split-at', str(m)]
            steps.append((a.model, args) + state_widths(meta, s, e))
            segs.append(f'{s}:{e}' + (f'@{m}' if m is not None else ''))
            ranges.append((s, e))
            g0 = sum(per_layer[i] for i in range(s, m if m is not None else e))
            print(f'[{a.tag}] segment {len(steps)}: layers [{s}, {e}) split at {m}: '
                  f'{g0/2**30:.2f} + {(sum(per_layer[i] for i in range(s, e)) - g0)/2**30:.2f} GiB, '
                  f'state {steps[-1][2]} -> {steps[-1][3]}', flush=True)
        n_seg = len(steps)
        tok_model = a.model
        # kimi-k3: when the width does not change, the checkpoint stack passes through: in place, only the residual
        # stream (the first n_embd values of each row) is written back
        pass_cols = meta[f'{arch}.embedding_length'] if arch == 'kimi-k3' else 0

    df = pd.read_csv(a.csv)
    if a.limit > 0:
        df = df.iloc[:a.limit]
    texts = df[a.text_col].astype(str).tolist()
    tx = os.path.join(a.work, f'{a.tag}_texts.bin')
    tk = os.path.join(a.work, f'{a.tag}_tok.bin')
    segio.write_texts(tx, texts)
    if '{user}' in a.prefix:
        seqs = user_prefix_tokens(a, segrun, tok_model, texts, tx, tk, log)
    else:
        run([segrun, 'tokenize', '--model', tok_model, '--texts', tx, '--out', tk, '--prefix', a.prefix,
             '--max-text-tokens', str(a.max_text_tokens)], log)
        seqs = segio.read_tokens(tk)
    n_rows = np.array([len(ids) for ids, _ in seqs])
    # processing order: longest first when packing (similar lengths share a decode, little padding)
    order = np.argsort(-n_rows, kind='stable') if a.pack else np.arange(len(seqs))
    print(f'[{a.tag}] {len(seqs)} texts, {n_rows.sum()} rows, max {n_rows.max()}, prefix {seqs[0][1]}', flush=True)

    # disk per row: the state is rewritten in place when the width does not change, else the input and the
    # output state are both on disk
    width = max(1, max((wi + wo if wi != wo else wi) for _p, _x, wi, wo in steps))
    free = shutil.disk_usage(a.work).free
    if a.state_dtype == 'auto':
        # exact f32 if the whole state fits in one chunk, else bf16 (half the disk, no overflow risk)
        a.state_dtype = 'f32' if n_rows.sum() * width * 4 <= free * a.disk_frac else 'bf16'
        print(f'[{a.tag}] state dtype auto -> {a.state_dtype}', flush=True)
    el = 2 if a.state_dtype in ('f16', 'bf16') else 4
    max_rows = int(free * a.disk_frac / (width * el))
    chunks, cur, cur_rows = [], [], 0
    for i in order:
        r = n_rows[i]
        if cur and cur_rows + r > max_rows:
            chunks.append(cur)
            cur, cur_rows = [], 0
        cur.append(i)
        cur_rows += r
    chunks.append(cur)
    print(f'[{a.tag}] state width (disk) {width}, {el} B/value, {n_rows.sum() * width * el / 2**30:.1f} GiB, {free/2**30:.1f} GiB free on {a.work} -> '
          f'{len(chunks)} chunk(s)', flush=True)

    timing = {'tag': a.tag, 'n_texts': len(seqs), 'n_rows': int(n_rows.sum()), 'chunks': [], 'segments': segs,
              'ranges': ranges, 'seq_batch': a.seq_batch, 'state_dtype': a.state_dtype, 'prefix': a.prefix,
              'pack': a.pack, 'ubatch_div': a.ubatch_div, 'budget_s': a.budget_s}
    all_scores = [None] * len(seqs)
    sts = [os.path.join(a.work, f'{a.tag}_state{j}.bin') for j in (0, 1)]
    done = 0
    for ci, idx in enumerate(chunks):
        if a.deadline_s and time.time() - t_start > a.deadline_s:
            print(f'[{a.tag}] deadline reached before chunk {ci}, stopping', flush=True)
            break
        ctk = os.path.join(a.work, f'{a.tag}_tok_c{ci}.bin')
        segio.write_tokens(ctk, [seqs[i] for i in idx])
        sc = os.path.join(a.work, f'{a.tag}_scores_c{ci}.bin')
        seg_t = []
        cur = 0   # sts[cur] holds the current state
        for k, (p, xargs, w_in, w_out) in enumerate(steps):
            # in place if the width does not change, else into the other file
            dst = sc if k == n_seg - 1 else sts[cur] if (k == 0 or w_in == w_out) else sts[1 - cur]
            while True:
                cmd = [segrun, 'run', '--model', p, '--tokens', ctk, '--threads', str(a.threads),
                       '--seq-batch', str(a.seq_batch), '--state-dtype', a.state_dtype] + xargs
                if a.pack:
                    cmd.append('--pack')
                if a.ubatch_div > 1:
                    cmd += ['--ubatch-div', str(a.ubatch_div)]
                if k > 0:
                    cmd += ['--state-in', sts[cur]]
                    if pass_cols and dst == sts[cur]:
                        cmd += ['--inplace-cols', str(pass_cols)]
                cmd += ['--out', dst]
                if left() is not None and left() <= 0:
                    raise BudgetExceeded('no time left')
                ready = None
                if a.prefetch:
                    nxt = (segs[k + 1] if k + 1 < n_seg else segs[0] if ci + 1 < len(chunks) else a.prefetch_after)
                    ready = (lambda f=nxt: prefetch(f)) if nxt else None
                try:
                    dt = run(cmd, log, timeout=left(), on_ready=ready)
                    break
                except EarlyFailure:
                    # nothing written yet (the input state is intact): retry with half the texts per decode
                    if a.seq_batch == 1:
                        raise
                    a.seq_batch //= 2
                    timing['seq_batch_reduced_to'] = a.seq_batch
                    print(f'[{a.tag}] segment {k+1} failed before writing: retrying with seq-batch {a.seq_batch}', flush=True)
            if k > 0 and dst != sts[cur]:
                os.remove(sts[cur])
            if dst in sts:
                cur = sts.index(dst)
            seg_t.append(dt)
            print(f'[{a.tag}] chunk {ci+1}/{len(chunks)} segment {k+1}/{n_seg} {os.path.basename(p)} {" ".join(xargs)}: {dt:.0f} s '
                  f'(total {time.time()-t_start:.0f} s)', flush=True)
            if a.budget_s:
                # projection: the remaining segments of this chunk at the mean so far (the last one, with the
                # softmax over the vocabulary, counts double), plus the other chunks at this chunk's pace
                rest = n_seg - k - 1
                per = float(np.mean(seg_t))
                proj = per * (rest + (1 if rest > 0 else 0)) + per * n_seg * 1.15 * (len(chunks) - ci - 1)
                if proj > left():
                    raise BudgetExceeded(f'projected {proj:.0f} s for the rest, {left():.0f} s left')
        for i, s in zip(idx, segio.read_scores(sc)):
            all_scores[i] = s
        done += len(idx)
        timing['chunks'].append({'n_texts': len(idx), 'seg_seconds': seg_t})
        for f in [ctk, sc] + sts:
            if os.path.exists(f):
                os.remove(f)

    ok = [i for i, s in enumerate(all_scores) if s is not None]
    off = np.zeros(len(ok) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(all_scores[i]) for i in ok])
    np.savez_compressed(os.path.join(a.out, f'{a.tag}_scores.npz'),
                        ids=df[a.id_col].astype(str).values[ok],
                        scores=np.concatenate([all_scores[i] for i in ok]).astype(np.float32),
                        offsets=off,
                        n_prefix=np.array([seqs[i][1] for i in ok]),
                        tokens=np.concatenate([seqs[i][0][seqs[i][1]:] for i in ok]).astype(np.int32))
    feats = features.text_features([all_scores[i] for i in ok], [texts[i] for i in ok])
    feats.insert(0, a.id_col, df[a.id_col].astype(str).values[ok])
    feats.to_csv(os.path.join(a.out, f'{a.tag}_features.csv'), index=False)
    timing['total_s'] = time.time() - t_start
    if a.prefetch:
        timing['prefetch_s'] = {os.path.basename(k): v['s'] for k, v in _PREFETCHED.items()}
    timing['n_done'] = len(ok)
    with open(os.path.join(a.out, f'{a.tag}_timing.json'), 'w') as f:
        json.dump(timing, f, indent=1)
    print(f'[{a.tag}] done: {len(ok)}/{len(seqs)} texts in {timing["total_s"]:.0f} s', flush=True)


if __name__ == '__main__':
    main()
