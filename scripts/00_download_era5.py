"""Original hourly ERA5 fields from the NSF NCAR copy on AWS (s3://nsf-ncar-era5), 1950-2025.

Files are stored under their original names; nothing is aggregated or rescaled here.
Resumable: a file is skipped once its size equals the size in the bucket listing.
Order: 2 m temperature first, then the other inputs. Total precipitation = cp + lsp.
Accumulated fields (cp, lsp, ssrd, strd) are forecast files; Dec 1949 is included
because it holds the first hours of 1 January 1950.
"""
import re, shutil, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

B = "https://nsf-ncar-era5.s3.amazonaws.com"
OUT = C.ERA5_DIR
AN, FC = "e5.oper.an.sfc", "e5.oper.fc.sfc.accumu"
ORDER = [(AN, "2t"), (FC, "cp"), (FC, "lsp"), (AN, "2d"), (AN, "10u"), (AN, "10v"),
         (AN, "sp"), (FC, "ssrd"), (FC, "strd")]
MONTHS = [f"{y}{m:02d}" for y in range(1950, 2026) for m in range(1, 13)]


def listing(arg):
    group, month = arg
    url = f"{B}/?list-type=2&prefix={group}/{month}/"
    for attempt in range(5):
        try:
            x = urllib.request.urlopen(url, timeout=60).read().decode()
            assert "<IsTruncated>false" in x
            return [(group, k, int(s)) for k, s in
                    re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x)]
        except Exception as e:
            err = e
    raise RuntimeError(f"listing failed {url}: {err}")


def fetch(job):
    var, key, size = job
    target = OUT / var / key.split("/")[-1]
    if target.exists() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".nc.part")
    if shutil.disk_usage(OUT).free < 1e12:
        print("STOP less than 1 TB free", flush=True)
        return
    r = subprocess.run(["curl", "-sSf", "-C", "-", "--retry", "8", "--retry-all-errors",
                        "--retry-delay", "30", "--speed-limit", "10000", "--speed-time", "300",
                        "-o", str(part), f"{B}/{key}"])
    if r.returncode == 0 and part.stat().st_size == size:
        part.rename(target)
        print("DONE", target.name, size, flush=True)
    else:
        print("FAIL", target.name, r.returncode, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    args = [(AN, m) for m in MONTHS] + [(FC, m) for m in ["194912", *MONTHS]]
    with ThreadPoolExecutor(8) as ex:
        found = [f for files in ex.map(listing, args) for f in files]
    jobs = []
    for group, var in ORDER:
        sel = [(var, k, s) for g, k, s in found
               if g == group and re.search(rf"\.128_\d+_{var}\.ll025", k)]
        print(f"PLAN {var}: {len(sel)} files {sum(s for *_, s in sel) / 1e12:.3f} TB", flush=True)
        jobs += sel
    print(f"PLAN total {len(jobs)} files {sum(s for *_, s in jobs) / 1e12:.3f} TB", flush=True)
    with ThreadPoolExecutor(48) as ex:
        list(ex.map(fetch, jobs))
    bad = [k for v, k, s in jobs
           if not ((p := OUT / v / k.split("/")[-1]).exists() and p.stat().st_size == s)]
    print("END missing", len(bad), flush=True)
