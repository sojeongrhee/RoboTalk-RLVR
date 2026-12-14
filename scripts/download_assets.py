"""Parallel ranged download of the RoboCasa365 kitchen assets.

Same URLs, target folders and extraction as robocasa/scripts/download_kitchen_assets.py (RoboTalk),
with several connections per file, because the host limits each connection.
usage: <sim python> scripts/download_assets.py [--conns 24] [--types all]
"""
import argparse, os, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY

CHUNK = 8 * 1024 * 1024
UA = {"User-Agent": "python-urllib"}

def total_size(url):
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")
        return int(cr.split("/")[-1])

def fetch(url, path, lo, hi, done):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != hi - lo + 1:
                raise IOError(f"short read {len(data)} vs {hi-lo+1}")
            with open(path, "r+b") as f:
                f.seek(lo); f.write(data)
            done[0] += len(data)
            return
        except Exception as exc:  # retry, finite
            print(f"retry {lo}-{hi} #{attempt}: {exc}", flush=True); time.sleep(2 + attempt * 3)
    raise RuntimeError(f"chunk {lo}-{hi} failed")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--conns", type=int, default=24)
    ap.add_argument("--types", nargs="+", default=["all"]); a = ap.parse_args()
    for name, cfg in DOWNLOAD_ASSET_REGISTRY.items():
        if "all" not in a.types and name not in a.types: continue
        folder = cfg["folder"]; url = cfg["url"]
        ddir = os.path.abspath(os.path.join(folder, os.pardir)); os.makedirs(ddir, exist_ok=True)
        marker = folder + ".download_complete"
        if os.path.exists(marker):
            print(f"[skip] {name}", flush=True); continue
        zpath = os.path.join(ddir, os.path.basename(folder) + ".zip")
        size = total_size(url); print(f"[{name}] {size/1e9:.2f} GB -> {zpath}", flush=True)
        with open(zpath, "wb") as f: f.truncate(size)
        done = [0]; t0 = time.time(); stop = threading.Event()
        def prog():
            while not stop.wait(30):
                print(f"[{name}] {done[0]/1e9:.2f}/{size/1e9:.2f} GB  {done[0]/(time.time()-t0)/1e6:.2f} MB/s", flush=True)
        threading.Thread(target=prog, daemon=True).start()
        with ThreadPoolExecutor(a.conns) as ex:
            futs = [ex.submit(fetch, url, zpath, lo, min(lo + CHUNK, size) - 1, done) for lo in range(0, size, CHUNK)]
            for fu in futs: fu.result()
        stop.set()
        with zipfile.ZipFile(zpath) as z:
            bad = z.testzip()
            if bad: raise RuntimeError(f"corrupt member {bad}")
            z.extractall(ddir)
        os.remove(zpath); open(marker, "w").write(time.strftime("%F %T"))
        print(f"[{name}] done in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
