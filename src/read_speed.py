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


def whole(path, piece=PIECE):
    return pieces(path, 0, os.path.getsize(path), piece)


def main(seconds=30, windows=10):
    """Short tests of a few read patterns, then the reader's pattern for `windows` x `seconds`
    on end, since a pass of the reader reads for hours: a speed that holds for a few seconds
    may not hold."""
    folders = weight_files()
    print(f"{sum(map(len, folders))} weight files in {len(folders)} input folders; {os.cpu_count()} CPUs", flush=True)
    for folder in folders:  # how each input folder is mounted: the speed may depend on it
        mount = subprocess.run(["findmnt", "-n", "-o", "FSTYPE,SOURCE", "-T", folder[0]], capture_output=True, text=True)  # fmt: skip
        print(f"{len(folder)} files: {mount.stdout.strip()[:110]}", flush=True)
    print(subprocess.run(["sh", "-c", "nvidia-smi -L 2>/dev/null | head -2; free -g | head -2"], capture_output=True, text=True).stdout.strip(), flush=True)  # fmt: skip

    big = [path for folder in folders for path in folder if os.path.getsize(path) > 4 << 30]
    fresh = iter(big)  # every test reads files no earlier test has read
    tests = [
        ("one stream, one file", [(next(fresh), 0, 1 << 40)], 1),
        ("4 streams in one file, 8 MB pieces", whole(next(fresh)), 4),
        ("8 files of several folders, one stream each", [(path, 0, 1 << 40) for path in big[-8:]], 8),
    ]
    results = {}
    for name, jobs, threads in tests:
        results[name] = timed_read(jobs, threads, seconds)
        print(f"{name}: {results[name]:.3f} GB/s", flush=True)

    rest = [path for path in fresh if path not in big[-8:]]
    for window in range(windows):
        files, rest = rest[:4], rest[4:]
        if not files:
            break
        name = f"32 streams, 8 MB pieces (the reader), seconds {window * seconds} to {(window + 1) * seconds}"
        results[name] = timed_read([job for path in files for job in whole(path)], 32, seconds)
        print(f"{name}: {results[name]:.3f} GB/s", flush=True)
    return results
