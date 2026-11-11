"""Download the PFF FC World Cup 2022 data from the public Google Drive folders.

Usage:
    python download_data.py            # download everything (skips existing files)
    python download_data.py --list     # only list the folders, download nothing
"""
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "data"

FOLDERS = {
    "Event Data": ("1A7ZvTNzVZ715PDATIhaGA9fPb1KfFmPx", b"[", ".json"),
    "Tracking Data": ("1-ug2vouBfYazPy8z5lZlgd9abAAJSA5q", b"BZh", ".jsonl.bz2"),
    "Metadata": ("1vTCH5W9RMlfWmucTHbrPJ1LrkKnpTJw0", b"[", ".json"),
    "Rosters": ("1Rp8tpK-MIJt3oSMjufgX6swa9VZZNRy7", b"[", ".json"),
}

LIST_URL = "https://drive.google.com/embeddedfolderview?id={}#list"
DL_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
ENTRY_RE = re.compile(r'id="entry-([A-Za-z0-9_-]+)".*?flip-entry-title">([^<]+)<', re.S)
MAX_TRIES = 5
WORKERS = 4

session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0"


def list_folder(folder_id):
    r = session.get(LIST_URL.format(folder_id), timeout=60)
    r.raise_for_status()
    return [(fid, name.strip()) for fid, name in ENTRY_RE.findall(r.text)]


def valid_start(path, magic):
    # Metadata/rosters may be a JSON object instead of an array: accept "[" or "{".
    with open(path, "rb") as f:
        head = f.read(16).lstrip()
    if magic == b"[":
        return head[:1] in (b"[", b"{")
    return head.startswith(magic)


def download(file_id, dest, magic):
    if dest.exists() and dest.stat().st_size > 0 and valid_start(dest, magic):
        return dest, "skip", dest.stat().st_size
    tmp = dest.with_name(dest.name + ".part")
    last_err = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with session.get(DL_URL.format(file_id), stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if not valid_start(tmp, magic):
                raise ValueError("unexpected file start (probably an HTML error page)")
            tmp.replace(dest)
            return dest, "ok", dest.stat().st_size
        except Exception as e:  # retry on any network / content error
            last_err = e
            time.sleep(3 * attempt)
    if tmp.exists():
        tmp.unlink()
    return dest, f"FAILED: {last_err}", 0


def main():
    list_only = "--list" in sys.argv
    jobs = []
    for folder, (folder_id, magic, ext) in FOLDERS.items():
        entries = list_folder(folder_id)
        entries = [(fid, n) for fid, n in entries if n.endswith(ext)]
        print(f"{folder}: {len(entries)} files listed", flush=True)
        if list_only:
            for fid, n in entries[:3]:
                print(f"   {n}  ({fid})")
            continue
        out = ROOT / folder
        out.mkdir(parents=True, exist_ok=True)
        jobs += [(fid, out / n, magic) for fid, n in entries]
    if list_only:
        return

    total = len(jobs)
    done = failed = 0
    mb = 0.0
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(download, *j) for j in jobs]
        for fut in as_completed(futs):
            dest, status, size = fut.result()
            done += 1
            if status.startswith("FAILED"):
                failed += 1
            elif status == "ok":
                mb += size / 1e6
            el = time.time() - t0
            print(f"[{done:3d}/{total}] {status:4s} {dest.parent.name}/{dest.name} "
                  f"({size / 1e6:.1f} MB) | downloaded {mb:.0f} MB in {el / 60:.1f} min",
                  flush=True)
    print(f"Done. {done - failed} ok/skipped, {failed} failed.", flush=True)


if __name__ == "__main__":
    main()
