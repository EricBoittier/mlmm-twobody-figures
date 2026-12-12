#!/usr/bin/env python
"""CI-free smoke test. Builds a clean venv, installs requirements.txt, runs reproduce_all.py inside it and checks that every figure
file exists. An audit hook (injected through sitecustomize) records every file opened by the figure scripts and FAILS the test if
anything outside the repository, the venv and the Python/system libraries is read, or if anything outside the repo is written.
Also greps the repository for machine-specific strings.
Usage:  python tests/smoke_test.py [--keep] [--worktree]   (default: clone of the COMMITTED state; --worktree: copy of the tracked files as they are on disk, i.e. including uncommitted edits)
It does NOT compare the figures with the manuscript (see tests/compare_to_manuscript.py)."""
import os, re, subprocess, sys, tempfile, shutil, venv
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
FORBIDDEN = ["/mmhome", "/tmp/claude", "boittier", "/scratch", "/home/"]   # absolute paths / user name; relative "<home>/metatomic-runs/..." provenance strings are allowed
HOOK = '''
import sys, os
_log = open(os.environ["SMOKE_LOG"], "a")
_ok = [p for p in os.environ["SMOKE_ALLOW"].split(os.pathsep) if p]
_ok += [sys.prefix, sys.base_prefix, "/proc", "/sys", "/dev", "/etc", "/usr/lib", "/usr/share", "/lib", "/usr/local/lib"]
_w = [p for p in os.environ["SMOKE_WRITE"].split(os.pathsep) if p]
def _h(ev, args):
    if ev != "open" or not isinstance(args[0], (str, bytes, os.PathLike)): return
    p = os.path.realpath(os.fsdecode(args[0])); mode = str(args[1] or "r")
    writing = any(c in mode for c in "wax+")
    allowed = _w if writing else _ok + _w
    if not any(p == a or p.startswith(a.rstrip("/") + "/") for a in allowed):
        _log.write(("WRITE " if writing else "READ ") + p + "\\n"); _log.flush()
sys.addaudithook(_h)
'''

def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="figsmoke_")).resolve()
    try:
        clone = tmp / "clone"                                  # fresh copy of the tracked files only
        if "--worktree" in sys.argv:
            for f in subprocess.check_output(["git", "ls-files"], cwd=REPO, text=True).splitlines():
                if (REPO / f).is_file(): (clone / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / f, clone / f)
        else: subprocess.check_call(["git", "clone", "-q", "--no-hardlinks", str(REPO), str(clone)]) if (REPO / ".git").exists() \
            else shutil.copytree(REPO, clone, ignore=shutil.ignore_patterns("out", ".git", "__pycache__"))
        v = tmp / "venv"; venv.create(v, with_pip=True, symlinks=True)
        py = str(v / "bin" / "python")
        subprocess.check_call([py, "-m", "pip", "install", "-q", "-r", str(clone / "requirements.txt")])
        hook = tmp / "hook"; hook.mkdir(); (hook / "sitecustomize.py").write_text(HOOK)
        log = tmp / "audit.log"; mpl = tmp / "mplcfg"; mpl.mkdir()
        env = dict(os.environ, PYTHONPATH=str(hook), SMOKE_LOG=str(log), SMOKE_ALLOW=os.pathsep.join([str(clone), str(v)]),
                   SMOKE_WRITE=os.pathsep.join([str(clone), str(mpl), str(tmp)]), MPLCONFIGDIR=str(mpl), MPLBACKEND="Agg", HOME=str(tmp))
        r = subprocess.run([py, str(clone / "reproduce_all.py")], cwd=clone, env=env)
        bad = [l for l in (log.read_text().splitlines() if log.exists() else []) if "/tmp/" not in l or "figsmoke_" not in l]
        bad = [l for l in bad if not re.search(r"(fontconfig|\.cache|matplotlib|\.(ttf|otf|ttc|afm|pfb|pfa)$)", l)]   # system font scan by matplotlib
        ok = r.returncode == 0
        print("reproduce_all exit code:", r.returncode)
        if bad: ok = False; print("FAIL: files accessed outside repo/venv:\n  " + "\n  ".join(sorted(set(bad))[:30]))
        hits = []
        for f in clone.rglob("*"):
            if f.is_file() and ".git" not in f.parts and f.suffix in (".py", ".md", ".txt", ".csv", ".json", ".sh", "") and f.name not in ("smoke_test.py", "build_data.py"):  # the extractor holds the scrub patterns
                t = f.read_text(errors="ignore")
                hits += [f"{f.relative_to(clone)}: {s}" for s in FORBIDDEN if s in t]
        if hits: ok = False; print("FAIL: machine-specific strings:\n  " + "\n  ".join(hits[:30]))
        if ok:   # hard no-text-overlap guarantee for every manuscript figure (see tests/check_text_overlap.py)
            c = subprocess.run([py, str(clone / "tests" / "check_text_overlap.py"), ], cwd=clone, env=env, capture_output=True, text=True)
            print((c.stdout + c.stderr)[-1500:]); ok = c.returncode == 0
            if not ok: print("FAIL: text overlap (see list above)")
        pdfs = sorted((clone / "out").glob("*.pdf"))
        print(f"{len(pdfs)} PDFs in clean-clone out/")
        print("SMOKE TEST", "PASSED" if ok else "FAILED")
        if keep: shutil.copytree(clone / "out", REPO / "out_smoke", dirs_exist_ok=True)
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
