#!/usr/bin/env python3
"""Data files a traced Reproducible Run reads before anything in the run writes them (= the inputs to ship).

    PYTHONPATH=<dir with tracing sitecustomize.py> TRACE_LOG=LOGS/t WORK_DIR=WORK ./code/run
    python trace_inputs.py LOGS WORK CAPSULE > data_keep.txt

The tracing sitecustomize.py logs every open (path, mode, time) of every Python process. A file counts as an input if
its first open is a read and it is in the capsule's data/ folder.
"""
import sys
from pathlib import Path

logs, work, capsule = (Path(a) for a in sys.argv[1:4])
first = {}                                          # path -> (time, mode) of its first open
for f in logs.glob("t.*"):
    lines = f.read_text(errors="replace").splitlines()
    if any(l.startswith("argv\t- ") or l == "argv\t-" for l in lines[:3]):
        continue                                    # code/run's own copy of the outputs to results/
    for line in lines:
        p = line.split("\t")
        if p[0] != "open" or len(p) < 4 or not p[2].startswith(str(work) + "/"):
            continue
        rel, t = p[2][len(str(work)) + 1:], float(p[3])
        if rel not in first or t < first[rel][0]:
            first[rel] = (t, p[1])
data = capsule / "data"
keep = sorted(r for r, (t, m) in first.items()
              if not any(c in m for c in "wax+") and (data / r).is_file())
print("\n".join(keep))
print(f"{len(keep)} input files", file=sys.stderr)
