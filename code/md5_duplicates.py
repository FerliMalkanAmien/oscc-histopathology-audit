"""
Find exact duplicate images (identical MD5) in the Rahman et al. oral histopathology dataset
and flag pairs whose folder labels conflict (Normal vs OSCC).

Usage:  python code/md5_duplicates.py /path/to/dataset --out duplicates.csv
The dataset folder is expected to contain the original 100x / 400x and Normal / OSCC sub-folders.
"""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def tag(path):
    p = str(path).lower()
    mag = "400x" if "400" in p else ("100x" if "100" in p else "unknown")
    cls = "Normal" if "normal" in p else ("OSCC" if ("oscc" in p or "scc" in p) else "unknown")
    return mag, cls


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", help="dataset root folder")
    ap.add_argument("--out", default="duplicates.csv", help="output CSV path")
    args = ap.parse_args()

    root = Path(args.root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    groups = defaultdict(list)
    for p in files:
        groups[md5(p)].append(p)

    rows, summary = [], Counter()
    gid = 0
    for h, ps in groups.items():
        if len(ps) < 2:
            continue
        gid += 1
        tags = [tag(p) for p in ps]
        classes = {c for _, c in tags}
        mags = {m for m, _ in tags}
        typ = "Conflicting label" if len(classes) > 1 else "Same label"
        mag = mags.pop() if len(mags) == 1 else "mixed"
        summary[(typ, mag)] += 1
        for p, (m, c) in zip(ps, tags):
            rows.append(dict(Group=gid, Type=typ, Magnification=mag, **{"Class (folder)": c},
                             **{"File (relative path)": str(p.relative_to(root))}, MD5=h))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Group", "Type", "Magnification", "Class (folder)",
                                          "File (relative path)", "MD5"])
        w.writeheader()
        w.writerows(rows)

    print(f"Scanned {len(files)} images; {gid} duplicate groups written to {args.out}")
    for (typ, mag), k in sorted(summary.items()):
        print(f"  {typ:18s} {mag:8s} {k}")


if __name__ == "__main__":
    main()
