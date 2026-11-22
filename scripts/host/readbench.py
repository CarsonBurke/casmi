import os, sys, time
from concurrent.futures import ThreadPoolExecutor
path, start_gb, total_gb, threads, chunk_mb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
fd = os.open(path, os.O_RDONLY)
chunk = chunk_mb << 20
start = int(start_gb * (1 << 30)); n = int(total_gb * (1 << 30)) // chunk
def work(i):
    buf = bytearray(chunk); off = start + i * chunk
    got = os.preadv(fd, [buf], off)
    os.posix_fadvise(fd, off, chunk, os.POSIX_FADV_DONTNEED)
    return got
t = time.perf_counter()
with ThreadPoolExecutor(threads) as ex:
    b = sum(ex.map(work, range(n)))
dt = time.perf_counter() - t
print(f"{path.split('/')[-1]} threads={threads} chunk={chunk_mb}MB read {b/2**30:.1f} GiB logical in {dt:.1f}s = {b/2**30/dt:.2f} GiB/s")
