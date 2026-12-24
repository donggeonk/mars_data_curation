#!/usr/bin/env python
"""Upload data_llm to Box through the Box API without ever listing Box.

Box resolves a path by scanning the parent folder, and image/ holds one folder per unit (17K+),
so every rclone upload spent ~8 s per unit just finding or creating its folder and Box
rate-limited parallel attempts. Here each unit costs one POST /folders (409 = exists, the id is
in the conflict) plus one POST per file (409 = exists: Box returns its sha1, equal → skip,
different → upload a new version). Files over 50 MB go through `rclone copyto` (chunked upload).
Auth is rclone's own Box token (~/.config/rclone/rclone.conf), refreshed by calling rclone.

  .venv/bin/python box_upload.py                      files newer than _state/box_since
  .venv/bin/python box_upload.py --since 2026-10-31T19:17
  .venv/bin/python box_upload.py --loop               every 5 min while run_all.sh runs, then once more
  .venv/bin/python box_upload.py --limit 20           first 20 units only (timing test)
"""
import argparse, configparser, hashlib, json, os, pathlib, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

OUT = pathlib.Path(__file__).resolve().parent / "data_llm"
BOX_PATH = "Mars-Photojournal"
CLASSES = ("image", "animation", "video")
WORKERS = 3                      # parallel units; Box throttles heavier parallel writes to one folder
BIG = 50 * 1024 * 1024           # Box's simple-upload limit
SETTLE = 60                      # skip files modified in the last SETTLE s (still being written)
API, UP = "https://api.box.com/2.0", "https://upload.box.com/api/2.0"
RCLONE_CONF = pathlib.Path.home() / ".config/rclone/rclone.conf"

_lock, _local = threading.Lock(), threading.local()
_token = {"v": None}


def token(force=False):
    with _lock:
        if force or not _token["v"]:
            if force:                      # rclone refreshes the token and rewrites its conf
                subprocess.run(["rclone", "lsd", "box:", "--max-depth", "1"], capture_output=True)
            c = configparser.RawConfigParser(); c.read(RCLONE_CONF)
            _token["v"] = json.loads(c["box"]["token"])["access_token"]
        return _token["v"]


def api(method, url, **kw):
    if not hasattr(_local, "s"): _local.s = requests.Session()
    tok, tries, auth_tries = token(), 0, 0
    while True:
        try:
            r = _local.s.request(method, url, headers={"Authorization": f"Bearer {tok}"}, timeout=300, **kw)
        except requests.RequestException:
            tries += 1
            if tries > 6: raise
            time.sleep(10 * tries); continue
        if r.status_code == 401:
            auth_tries += 1
            if auth_tries > 2: r.raise_for_status()
            tok = token(force=True); continue
        if r.status_code == 429 or r.status_code >= 500:
            tries += 1
            if tries > 8: r.raise_for_status()
            time.sleep(float(r.headers.get("Retry-After", 5 * tries))); continue
        return r


def child_folder(parent_id, name):
    r = api("POST", f"{API}/folders", json={"name": name, "parent": {"id": parent_id}})
    if r.status_code == 201: return r.json()["id"]
    if r.status_code == 409: return r.json()["context_info"]["conflicts"][0]["id"]
    r.raise_for_status()


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def upload(folder_id, path, remote):
    """-> 'new' | 'same' | 'replaced' | 'big'"""
    if path.stat().st_size > BIG:
        subprocess.run(["rclone", "copyto", str(path), f"box:{BOX_PATH}/{remote}"], check=True); return "big"
    with open(path, "rb") as f:
        r = api("POST", f"{UP}/files/content", files={
            "attributes": (None, json.dumps({"name": path.name, "parent": {"id": folder_id}})),
            "file": (path.name, f)})
    if r.status_code == 201: return "new"
    if r.status_code != 409: r.raise_for_status()
    c = r.json()["context_info"]["conflicts"]
    c = c[0] if isinstance(c, list) else c
    if c.get("sha1") == sha1(path): return "same"
    with open(path, "rb") as f:
        api("POST", f"{UP}/files/{c['id']}/content", files={"file": (path.name, f)}).raise_for_status()
    return "replaced"


def pending(since):
    cutoff = time.time() - SETTLE
    fresh = lambda f: f.is_file() and since <= f.stat().st_mtime < cutoff
    for cls in CLASSES:
        for d in sorted(p for p in (OUT / cls).iterdir() if p.is_dir()):
            files = [f for f in d.iterdir() if fresh(f)]
            if files: yield (cls, d.name), files
    files = [f for f in OUT.iterdir() if fresh(f)]
    if files: yield (), files


def run_pass(since, limit=None):
    t0 = time.time()
    root = child_folder("0", BOX_PATH)
    ids = {cls: child_folder(root, cls) for cls in CLASSES}
    units = list(pending(since))[:limit]
    print(f"[{datetime.now():%m-%d %H:%M}] since {datetime.fromtimestamp(since):%m-%d %H:%M}: "
          f"{len(units)} unit(s), {sum(len(f) for _, f in units)} file(s)", flush=True)
    tally, failed = {}, []

    def do(unit, files):
        try:
            fid = child_folder(ids[unit[0]], unit[1]) if unit else root
            for f in files:
                res = upload(fid, f, "/".join(unit + (f.name,)))
                with _lock:
                    tally[res] = tally.get(res, 0) + 1
                    if sum(tally.values()) % 1000 == 0: print(f"  {tally}", flush=True)
        except Exception as e:
            with _lock: failed.append((unit, f"{type(e).__name__}: {str(e)[:120]}"))

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (unit, files) in enumerate(units, 1):
            ex.submit(do, unit, files)
    for u, e in failed[:10]: print(f"  FAILED {'/'.join(u) or '(root)'}: {e}")
    print(f"  done in {(time.time() - t0) / 60:.1f} min: {tally}  failed units: {len(failed)}", flush=True)
    if not failed and limit is None:
        (OUT / "_state" / "box_since").write_text(str(t0))
    return not failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="ISO time; default _state/box_since")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    state = OUT / "_state" / "box_since"
    since = (datetime.fromisoformat(a.since).timestamp() if a.since
             else float(state.read_text()) if state.exists() else 0.0)
    while True:
        ok = run_pass(since, a.limit)
        if ok: since = float(state.read_text()) if state.exists() and a.limit is None else since
        alive = subprocess.run(["pgrep", "-f", "run_all.sh"], capture_output=True).returncode == 0
        if not a.loop or not alive:
            break
        time.sleep(300)
    if a.loop:                                    # the run ended while we slept: catch its last chunk
        run_pass(since)


if __name__ == "__main__":
    main()
