#!/usr/bin/env python3
"""Download the paper's trained checkpoints from the PRIVATE Hugging Face repo and verify them.

    python scripts/fetch_weights.py [--only MODEL [MODEL ...]] [--dest weights/hf] [--revision REV] [--list]

* Needs a Hugging Face token with read access to EricBoi/mlmm-twobody-weights (private until publication):
  `hf auth login`, or HF_TOKEN in the environment, or --token.
* Every downloaded file is checked against the sha256 and size in weights/MANIFEST.json; exit code 1 on any mismatch
  or missing file.
* MODEL = folder name in the repo (e.g. dcm_student, acetone_student, watmeoh_mdaug_ft_ep59, wmo_ft3_al5g3,
  dcmnet_n3_cgenff); --list prints all models with epoch, EMA/raw and the manuscript labels that use them.
"""
import argparse, hashlib, json, sys
from pathlib import Path

REPO = "EricBoi/mlmm-twobody-weights"
HERE = Path(__file__).resolve().parent.parent
MANIFEST = HERE / "weights" / "MANIFEST.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="MODEL", help="download only these model folders")
    ap.add_argument("--dest", default=str(HERE / "weights" / "hf"), help="local directory (default weights/hf)")
    ap.add_argument("--revision", default=None, help="HF revision (commit/branch); default main")
    ap.add_argument("--token", default=None, help="HF token (default: cached login or HF_TOKEN)")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--list", action="store_true", help="list models and exit")
    a = ap.parse_args()

    man = json.loads(Path(a.manifest).read_text())
    models = man["models"]
    if a.list:
        for n, i in models.items():
            ema = i["params"].split(" ")[0].rstrip(":;,")
            print(f"{n:28s} epoch={str(i['epoch']):5s} {ema:4s} {i['size'] / 1e6:6.2f} MB  {', '.join(i['used_in'][:3])}")
        return 0
    sel = a.only or list(models)
    bad = [m for m in sel if m not in models]
    if bad:
        sys.exit(f"unknown model(s): {bad}; use --list")

    from huggingface_hub import snapshot_download
    patterns = [f"{m}/*" for m in sel] + ["README.md", "MANIFEST.json"] + [f"{m}/**" for m in sel]
    local = snapshot_download(repo_id=REPO, repo_type="model", revision=a.revision, token=a.token,
                              local_dir=a.dest, allow_patterns=patterns)
    local = Path(local)

    n_ok, errors = 0, []
    for rel, f in man["files"].items():
        if f["model"] not in sel:
            continue
        p = local / rel
        if not p.is_file():
            errors.append(f"missing  {rel}")
        elif p.stat().st_size != f["size"] or sha256(p) != f["sha256"]:
            errors.append(f"MISMATCH {rel}")
        else:
            n_ok += 1
    remote_man = local / "MANIFEST.json"
    if remote_man.is_file() and sha256(remote_man) != sha256(a.manifest):
        print("note: MANIFEST.json in the HF repo differs from weights/MANIFEST.json (different revision?)", file=sys.stderr)
    print(f"{n_ok} files verified (sha256) for {len(sel)} model(s) in {local}")
    for e in errors:
        print(e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
