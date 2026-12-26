#!/usr/bin/env python3
"""Download the two public model files and check all three model files against their SHA-256.

  python fetch_weights.py            download what is missing into weights/, then check
  python fetch_weights.py --check    only check, download nothing

Our own file (the page-finder head) comes with this package. Only Python's standard library is used. An interrupted download
continues when the command is run again."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import socket
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
FILES = [  # name under weights/, size, sha256, address (None: part of this package)
    ("dinovol_8um_ps192_102126/teacher_step_640000.pt", 642926527,
     "2354c493f050070e17ea0cda5cd3c1a6ebdde19a70a9c28bc9d368b80faabb86",
     "https://huggingface.co/scrollprize/dinovol_8um_ps192_102126/resolve/1dcc3f533ef4fee2c615cedd850732113bdca633/teacher_step_640000.pt"),
    ("studio-softloss-20261023-ema.safetensors", 893443724,
     "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90",
     "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/"
     "studio-softloss-20261023-ema.safetensors"),
    ("student2_frozen_s0_last.pt", 8280431, "cc7ef1db461f4094f08ece0cd8d5f99e9a4067bf9ebbcd77fb34dbf70fe5595b", None),
]


_getaddrinfo = socket.getaddrinfo


def _ipv4_first(*a, **k):
    """On some networks IPv6 connections are cut off; use IPv4 where there is one."""
    found = _getaddrinfo(*a, **k)
    return [f for f in found if f[0] == socket.AF_INET] or found


socket.getaddrinfo = _ipv4_first


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def problem(path, size, digest):
    """None if the file is the right one, else what is wrong with it."""
    if not os.path.isfile(path):
        return "missing"
    if os.path.getsize(path) != size:
        return f"{os.path.getsize(path)} bytes, expected {size}"
    return None if sha256(path) == digest else "wrong SHA-256"


def download(url, path, size):
    part = path + ".part"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"User-Agent": "fetch-weights", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:  # the server sends the whole file again
                have = 0
            if r.length is not None and have + r.length != size:  # a login page, or another file than the one we want
                raise OSError(f"the server offers {have + r.length} bytes, expected {size}")
            with open(part, "ab" if have else "wb") as f:
                while block := r.read(1 << 22):
                    f.write(block)
                    have += len(block)
                    print(f"\r  {have / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
        print()
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check the files")
    a = ap.parse_args()
    bad = 0
    for name, size, digest, url in FILES:
        path = os.path.join(HERE, *name.split("/"))
        why = problem(path, size, digest)
        if why == "missing" and url and not a.check:
            print(f"{name}: downloading from {url}")
            try:
                for attempt in range(4):  # each try goes on where the last one stopped
                    try:
                        part = download(url, path, size)
                        break
                    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                        if attempt == 3 or isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                            raise
                        print(f"\n  interrupted ({e}), trying again")
                        time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                print(f"\n{name}: download failed ({e}). Run the command again to continue.")
                bad += 1
                continue
            why = problem(part, size, digest)
            if why is None:
                os.replace(part, path)
            elif os.path.getsize(part) >= size:
                os.remove(part)
        if why not in (None, "missing") and url and not a.check:
            why += ". Delete the file and run the command again" if os.path.isfile(path) else ". Run the command again"
        print(f"{name}: {'ok' if why is None else why}")
        bad += why is not None
    if bad:
        print(f"{bad} of {len(FILES)} model files are not ready", file=sys.stderr)
        raise SystemExit(1)
    print("all model files are ready")


if __name__ == "__main__":
    main()
