"""The numbers the manuscript text reports, each traced to the result table it comes from and checked against it.

Spec: results/numbers/text_numbers_spec/*.csv (one file per part of the manuscript), one row per number in the text:
  id         stable key, e.g. p2.depth.ratio_spec  (unique across all spec files)
  file       results.tex | methods.tex | supplemental.tex | dataset_table_revision.tex
  anchor     a short verbatim snippet of the .tex next to the number (locates it; checked to occur in the file)
  text       the number exactly as printed, without LaTeX: ".77", "1,430", "76", "-28", "<.001", "2.1";
             "n.s." (the value must be a p or q value >= .05)
  description what the number is
  source     path relative to the repo root of an aggregate CSV (or .csv.gz); or "unsaved" when no table holds it
  query      pandas DataFrame.query string selecting the row(s) (empty = all rows); use backticks for odd column names
  column     column to read
  agg        first (default) | mean | median | min | max | sum | count | nunique | se (sd/sqrt(n)) | share_true
  transform  none (default) | x100 | exp | exp_x100m100 ((e^x - 1) * 100) | neg | neg_x100 | abs | x12 | inv | one_minus_x100 |
             div1e3 | div1e6 (thousands, millions) | frames_to_hours (0.2 Hz frames x 5 s) | spearman_brown4 (4r / (1 + 3r))
  note       optional
Numbers that are design constants (0.2 Hz, 10,000 resamples ...) or citations are not listed.

Checks: the value, rounded to the decimals printed in `text`, must equal the printed number ("<.001" passes when the value
is below .001; "~1,430" passes when the value rounds to 1,430 at its last non-zero digit; a leading minus sign is part
of the number). Usage:

  python text_numbers.py [spec.csv ...]     # check spec rows; prints failures; default = every spec file
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPEC = HERE / "results" / "numbers" / "text_numbers_spec"
TEX = REPO / "analysis" / "manuscript-2026" / "revision_private" / "manuscript_revision" / "latex_revision"
COLS = ["id", "file", "anchor", "text", "description", "source", "query", "column", "agg", "transform", "note"]

_cache: dict = {}


def _read(src: str) -> pd.DataFrame:
    if src not in _cache:
        _cache[src] = pd.read_csv(REPO / src, low_memory=False)
    return _cache[src]


def _agg(s: pd.Series, how: str):
    how = how or "first"
    if how == "first":
        if len(s) != 1:
            raise ValueError(f"query selects {len(s)} rows; give agg or narrow the query")
        return s.iloc[0]
    if how == "se":
        s = s.astype(float)
        return s.std(ddof=1) / np.sqrt(len(s))
    if how == "share_true":
        return s.astype(bool).mean()
    return getattr(s, how)()


TRANSFORMS = {
    "none": lambda v: v, "x100": lambda v: v * 100, "exp": np.exp, "exp_x100m100": lambda v: (np.exp(v) - 1) * 100,
    "neg": lambda v: -v, "neg_x100": lambda v: -v * 100, "abs": abs, "x12": lambda v: v * 12, "inv": lambda v: 1 / v,
    "one_minus_x100": lambda v: (1 - v) * 100, "div1e3": lambda v: v / 1e3, "div1e6": lambda v: v / 1e6, "frames_to_hours": lambda v: v * 5 / 3600,
    "spearman_brown4": lambda r: 4 * r / (1 + 3 * r),
}


def _transform(v, how: str):
    return TRANSFORMS[how or "none"](float(v))


def parse_text(t: str):
    """'1,430' -> (1430.0, 0, None); '.77' -> (.77, 2, None); '<.001' -> (.001, 3, '<')."""
    t = str(t).strip().replace("−", "-").replace("$", "").replace("\\", "")
    op = None
    m = re.match(r"^(<=|>=|<|>|≤|≥|~|≈|approx)\s*", t)
    if m:
        op, t = m.group(1), t[m.end():]
    t = t.replace(",", "").rstrip("%")
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t), dec, op


def matches(value, text) -> bool:
    if str(text).strip().lower() in ("n.s.", "ns"):          # printed as not significant: value is a p (or q) value
        return value >= .05
    x, dec, op = parse_text(text)
    if op in ("~", "≈", "approx"):            # rounded at the last non-zero digit: ~1,430 matches 1,425 to 1,435
        digits = str(int(x)) if x >= 1 else ""
        place = len(digits) - len(digits.rstrip("0")) if digits else -dec
        return abs(value - x) <= 0.5 * 10 ** place + 1e-9
    if op == "<":
        return value < x
    if op == ">":
        return value > x
    if op in ("≤", "<="):
        return round(value, dec) <= x
    if op in ("≥", ">="):
        return round(value, dec) >= x
    # round half away from zero at the printed precision, tolerant of float noise
    r = np.sign(value) * np.floor(abs(value) * 10 ** dec + 0.5 + 1e-9) / 10 ** dec
    return abs(r - x) < 10 ** (-dec) / 2


def evaluate(spec: pd.DataFrame) -> pd.DataFrame:
    tex = {}
    out = []
    for r in spec.fillna("").to_dict("records"):
        row = {c: r.get(c, "") for c in COLS}
        val, err = np.nan, ""
        try:
            if r['source'] == "unsaved":
                err = "no saved table"
            else:
                d = _read(r['source'])
                if r['query']:
                    d = d.query(r['query'], engine="python")
                val = _transform(_agg(d[r['column']], r['agg']), r['transform'])
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            err = f"{type(e).__name__}: {e}"
        f = r['file']
        if f not in tex:
            p = TEX / f
            tex[f] = re.sub(r"\s+", " ", p.read_text()) if p.exists() else None
        anchor_ok = tex[f] is not None and re.sub(r"\s+", " ", str(r['anchor'])) in tex[f]
        try:
            ok = bool(not err and matches(val, r['text']))
        except Exception as e:  # noqa: BLE001
            ok, err = False, f"text not parseable: {e}"
        row.update(value=val, matches=ok, anchor_found=anchor_ok, error=err)
        out.append(row)
    return pd.DataFrame(out)


def load_spec(paths=None) -> pd.DataFrame:
    paths = [Path(p) for p in paths] if paths else sorted(SPEC.glob("*.csv"))
    s = pd.concat([pd.read_csv(p, dtype=str).assign(spec_file=p.name) for p in paths], ignore_index=True)
    dup = s[s.id.duplicated(keep=False)]
    if len(dup):
        raise SystemExit(f"duplicate ids: {sorted(dup.id.unique())[:20]}")
    return s


def main():
    s = load_spec(sys.argv[1:] or None)
    e = evaluate(s)
    if not TEX.exists():                                    # reproducibility capsule: no manuscript sources, values only
        e["anchor_found"] = True
        print("manuscript .tex not present: checking each number against its source table only")
    bad = e[~e.matches | ~e.anchor_found]
    print(f"{len(e)} numbers; {int(e.matches.sum())} match their source; {int((~e.anchor_found).sum())} anchors not found; "
          f"{int((e.error == 'no saved table').sum())} unsaved")
    if len(bad):
        with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
            print(bad[["id", "text", "value", "anchor_found", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
