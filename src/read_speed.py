"""How fast can a Kaggle session read the Kimi-K3 weights?

The Kimi reader (src/kimi_k3) streams 1.19 TB of weights per pass, so a pass
takes as long as the reads do. Our first run read at 0.05 GB/s (a pass of
about 6.5 hours) where the reader's author plans for 30 minutes. This times
plain reads of the weight files in a few patterns, each on bytes not read
before, to see what limits the speed: one stream, many streams in one file
(what the reader does), several files in one input folder, or several input
folders at once. It also prints how the input folders are mounted.

CPU session, no GPU needed; any parts of andy2709/kimi-k3-int3-t4 attached.
"""

import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PIECE = 8 << 20  # the reader's piece size


def weight_files(root="/kaggle/input"):
    """The weight files by input folder, largest folders first."""
    folders = {}
    for path in sorted(Path(root).rglob("model-*-of-00094.safetensors")):
        folders.setdefault(str(path.parent), []).append(str(path))
    return sorted(folders.values(), key=len, reverse=True)


def timed_read(jobs, threads, seconds):
    """Read (path, offset, n_bytes) jobs on `threads` threads for about `seconds`; returns GB per second."""
    done, lock, stop = [0], threading.Lock(), time.time() + seconds

    def job(item):
        path, offset, n_bytes = item
        if time.time() > stop:
            return
        fd = os.open(path, os.O_RDONLY)
        try:
            got = 0
            while got < n_bytes and time.time() <= stop:
                block = os.pread(fd, min(PIECE, n_bytes - got), offset + got)
                if not block:
                    break
                got += len(block)
                with lock:
                    done[0] += len(block)
        finally:
            os.close(fd)

    started = time.time()
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(job, jobs))
    return done[0] / 1e9 / (time.time() - started)


def pieces(path, start, total, piece=PIECE):
    return [(path, start + offset, min(piece, total - offset)) for offset in range(0, total, piece)]


def main(seconds=40, span=6 << 30):
    folders = weight_files()
    files = [path for folder in folders for path in folder]
    print(f"{len(files)} weight files in {len(folders)} input folders; {os.cpu_count()} CPUs", flush=True)
    for command in (["findmnt", "-T", folders[0][0]], ["sh", "-c", "grep -c kaggle/input /proc/mounts; grep kaggle/input /proc/mounts | cut -c1-200 | head -12"]):  # fmt: skip
        print(subprocess.run(command, capture_output=True, text=True).stdout.strip(), flush=True)

    first = folders[0]
    size = os.path.getsize(first[0])
    span = min(span, size // 4)
    tests = [
        ("one stream, one file", [(first[0], 0, span)], 1),
        ("4 streams in one file, 8 MB pieces", pieces(first[0], span, span), 4),
        ("32 streams in one file, 8 MB pieces (the reader)", pieces(first[0], 2 * span, span), 32),
        ("32 streams in one file, 64 MB pieces", pieces(first[0], 3 * span, span, 64 << 20), 32),
    ]
    if len(first) >= 5:
        tests.append(("4 files of one folder, one stream each", [(path, 0, span) for path in first[1:5]], 4))
    if len(first) >= 13:
        tests.append(("8 files of one folder, one stream each", [(path, 0, span) for path in first[5:13]], 8))
    if len(folders) >= 2:
        others = [folder[-1] for folder in folders[1:9]]
        tests.append((f"{len(others)} folders, one stream each", [(path, 0, span) for path in others], len(others)))
        tests.append((f"{len(others)} folders, 4 streams each", [job for path in others for job in pieces(path, span, span, span // 4)], 4 * len(others)))  # fmt: skip
    tests.append(("one stream, one file, again (bytes read before)", [(first[0], 0, span)], 1))

    results = {}
    for name, jobs, threads in tests:
        results[name] = timed_read(jobs, threads, seconds)
        print(f"{name}: {results[name]:.3f} GB/s", flush=True)
    return results
