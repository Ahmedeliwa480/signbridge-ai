"""Download dataset files from signed storage URLs.

Kaggle hands out short-lived signed URLs for individual files. This fetches them in
parallel and writes them under <out>/<relative name>, skipping anything already present
at the right size, so an interrupted run can be restarted without starting over.

Input: a JSON file holding a list of {"name": "Full Data/baby/1-1.mp4", "url": "https://..."}.
Signed URLs expire, so pass a fresh batch rather than a stale file.

Usage:
  python3 ml/fetch_signed.py --manifest urls.json --out /downloads/asl20 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request

DONE = 0
FAIL = []
LOCK = threading.Lock()


def fetch(item, out_root, timeout=180):
    global DONE
    name = item["name"]
    url = item["url"]
    dest = os.path.join(out_root, name)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and item.get("size") and os.path.getsize(dest) == item["size"]:
        with LOCK:
            DONE += 1
        return
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "signbridge/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        if item.get("size") and os.path.getsize(tmp) != item["size"]:
            raise IOError(f"size mismatch: got {os.path.getsize(tmp)} want {item['size']}")
        os.replace(tmp, dest)
        with LOCK:
            DONE += 1
            if DONE % 50 == 0:
                print(f"  {DONE} done", flush=True)
    except Exception as exc:  # noqa: BLE001
        with LOCK:
            FAIL.append((name, str(exc)[:160]))
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as fh:
        items = json.load(fh)
    print(f"{len(items)} files to fetch", flush=True)

    threads = []
    queue = list(items)
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                item = queue.pop(0)
            fetch(item, args.out)

    for _ in range(args.workers):
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    print(f"fetched {DONE}, failed {len(FAIL)}")
    for name, err in FAIL[:15]:
        print("  FAIL", name, err)
    if FAIL:
        sys.exit(1)


if __name__ == "__main__":
    main()
