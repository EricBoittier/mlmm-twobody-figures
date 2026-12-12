#!/usr/bin/env python3
"""Download trained models from Hugging Face and check their sha256 (needs `pip install huggingface_hub`).

    python scripts/fetch_weights.py                        # the final RI-MP2 models
    python scripts/fetch_weights.py --only dcm_student     # one or more folders of the repository
    python scripts/fetch_weights.py --all                  # everything (1.4 GB)
"""
import argparse, hashlib, json, sys
from pathlib import Path

REPO = "EricBoi/mlmm-twobody-models"
FINAL = "mp2_final_2026-12-04"


def expected(root):
    """Relative path -> sha256, from the MANIFEST.json files of the repository."""
    out = {k: v["sha256"] for k, v in json.loads((root / "MANIFEST.json").read_text())["files"].items()}
    for man in root.glob("*/MANIFEST.json"):
        for run, files in json.loads(man.read_text())["runs"].items():
            for name, sha in files.items():
                if isinstance(sha, str) and len(sha) == 64:
                    out[f"{man.parent.name}/{run}/{name}"] = sha
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="FOLDER", default=[FINAL])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dest", default="weights")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    patterns = None if a.all else ["README.md", "MANIFEST.json"] + [f"{f}/*" for f in a.only]
    root = Path(snapshot_download(REPO, local_dir=a.dest, allow_patterns=patterns))
    want = {k: v for k, v in expected(root).items() if a.all or k.split("/")[0] in a.only}
    bad = [k for k, v in want.items()
           if not (root / k).is_file() or hashlib.sha256((root / k).read_bytes()).hexdigest() != v]
    print(f"{len(want) - len(bad)} of {len(want)} files verified in {root}")
    for k in bad:
        print("missing or different:", k, file=sys.stderr)
    return 1 if bad or not want else 0


if __name__ == "__main__":
    sys.exit(main())
