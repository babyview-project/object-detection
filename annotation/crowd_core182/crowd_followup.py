#!/usr/bin/env python3
"""Follow-ups to analyze_crowd.py (main run, bathtub dropped). Reads out/private/crowd/ratings.csv.

1. Ties via rater weighting (Dawid-Skene, binary): EM estimates each rater's sensitivity (marks truly wrong crops) and
   specificity (leaves truly right crops) and each crop's posterior P(valid). Category precision_ds = mean posterior.
   Planned robustness check (not the fixed rule); reports how many 2-2 ties it resolves and decision changes.
2. Toy / depiction rule: per rater, invalid share on Qwen toy crops and on picture crops (drawing / photo / screen) vs
   real crops; gap and two-proportion z-test (BH over raters). Qwen's format is not ground truth, so each gap is also
   compared with the median rater's gap (a rater whose toy gap is far above the others' is not following the rule).
3. Montages of the dropped categories: every rated crop, border = share of raters who left it unmarked (green valid,
   red invalid), corner tag = Qwen format. Crops flagged by the nudity screen are NOT drawn (grey tile).
Outputs: out/private/crowd/{categories_ds.csv, raters_format.csv}, out/private/review/dropped/*.jpg
  /data/j7yang/anaconda3/bin/python crowd_followup.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
P = HERE / "out" / "private"; D = P / "crowd"
THRESHOLD = 0.50


def dawid_skene(X, iters=200):
    """X: rows (crop, rater, invalid). Returns P(valid) per crop, rater (sens, spec)."""
    crops, raters = X.filename.astype("category"), X.rater.astype("category")
    ci, ri, y = crops.cat.codes.values, raters.cat.codes.values, X.invalid.values
    nc, nr = len(crops.cat.categories), len(raters.cat.categories)
    q = 1 - np.bincount(ci, y, nc) / np.bincount(ci, minlength=nc)          # init: share valid
    for _ in range(iters):
        w_inv, w_val = (1 - q)[ci], q[ci]
        sens = (np.bincount(ri, w_inv * y, nr) + 1) / (np.bincount(ri, w_inv, nr) + 2)       # P(mark | invalid)
        spec = (np.bincount(ri, w_val * (1 - y), nr) + 1) / (np.bincount(ri, w_val, nr) + 2)  # P(no mark | valid)
        prior = q.mean()
        lv = np.bincount(ci, np.log(np.where(y == 1, 1 - spec[ri], spec[ri])), nc) + np.log(prior)
        li = np.bincount(ci, np.log(np.where(y == 1, sens[ri], 1 - sens[ri])), nc) + np.log(1 - prior)
        q_new = 1 / (1 + np.exp(li - lv))
        if np.abs(q_new - q).max() < 1e-6:
            q = q_new; break
        q = q_new
    return (pd.Series(q, index=crops.cat.categories, name="p_valid"),
            pd.DataFrame({"sensitivity": sens, "specificity": spec}, index=raters.cat.categories))


def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty_like(p); n = len(p)
    r[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(r, 1)


def main():
    X = pd.read_csv(D / "ratings.csv")
    X = X[(X.version == "bv_objects_core182_parts") & (X.status == "complete")]
    C = pd.read_csv(D / "categories.csv", index_col=0)

    # 1. Dawid-Skene
    q, rq = dawid_skene(X)
    crop = X.groupby(["category", "filename"]).invalid.agg(p_inv="mean", n="size").reset_index()
    crop["p_valid"] = crop.filename.map(q); crop["tie"] = crop.p_inv == .5
    C["precision_ds"] = crop.groupby("category").p_valid.mean()
    C["keep_ds"] = C.precision_ds > THRESHOLD
    C.to_csv(D / "categories_ds.csv")
    t = crop[crop.tie]
    print(f"DAWID-SKENE: {len(t)} tied crops; resolved valid {(t.p_valid > .5).sum()}, invalid {(t.p_valid < .5).sum()}, "
          f"still ~.5 (.4-.6): {((t.p_valid > .4) & (t.p_valid < .6)).sum()}")
    print(f" keep: fixed rule {C.keep.sum()}, weighted {C.keep_ds.sum()}; decisions changed: {(C.keep != C.keep_ds).sum()}")
    print("  now kept:", sorted(C[~C.keep & C.keep_ds].index)); print("  now dropped:", sorted(C[C.keep & ~C.keep_ds].index))
    ts_ = C[C.tie_sensitive]
    print(f" tie-sensitive categories ({len(ts_)}): weighted decision agrees with fixed rule for {(ts_.keep == ts_.keep_ds).sum()}")
    print(" rater sensitivity / specificity (median, range):",
          rq.median().round(2).to_dict(), rq.min().round(2).to_dict(), rq.max().round(2).to_dict())

    # 2. toy / depiction rule
    X["fmt3"] = X.qwen_format.map(lambda f: "toy" if f == "toy" else "real" if f == "real" else "picture")
    rows = []
    for r, g in X.groupby("rater"):
        real = g[g.fmt3 == "real"].invalid
        row = dict(rater=r, real=real.mean(), n_real=len(real))
        for f in ("toy", "picture"):
            s = g[g.fmt3 == f].invalid; p1, p0 = s.mean(), real.mean()
            pp = (s.sum() + real.sum()) / (len(s) + len(real)); se = np.sqrt(pp * (1 - pp) * (1 / len(s) + 1 / len(real)))
            row.update({f: p1, f"n_{f}": len(s), f"{f}_gap": p1 - p0, f"{f}_p": 2 * norm.sf(abs(p1 - p0) / se)})
        rows.append(row)
    F = pd.DataFrame(rows).set_index("rater")
    for f in ("toy", "picture"):
        F[f"{f}_q"] = bh(F[f"{f}_p"].values)
        F[f"{f}_excess"] = F[f"{f}_gap"] - F[f"{f}_gap"].median()
        F[f"{f}_flag"] = (F[f"{f}_q"] < .05) & (F[f"{f}_gap"] > 0)
    F = F.join(rq)
    F.to_csv(D / "raters_format.csv")
    print(f"\nFORMAT RULE ({len(F)} raters; invalid share, median over raters): real {F.real.median():.2f}, "
          f"toy {F.toy.median():.2f}, picture {F.picture.median():.2f}")
    for f in ("toy", "picture"):
        print(f" {f}: marked more than real crops (BH q < .05): {F[f + '_flag'].sum()} raters; gap > +.15: "
              f"{(F[f + '_gap'] > .15).sum()}; median gap {F[f + '_gap'].median():+.2f}; "
              f"crops per rater median {int(F['n_' + f].median())}")
    print(F[F.toy_flag | F.picture_flag][["real", "toy", "toy_gap", "toy_q", "picture", "picture_gap", "picture_q"]]
          .round(2).to_string())

    # 3. montages of dropped categories (nudity-flagged crops not drawn)
    S = pd.read_csv(P / "nudity_screen.csv"); flagged = set(S[S.tier != "low"].file)
    M = pd.read_csv(P / "manifest.csv"); M["filename"] = "task/" + M.category + "/" + M.item_id + ".jpg"
    fmt = M.set_index("filename").qwen_format
    out = P / "review" / "dropped"; out.mkdir(parents=True, exist_ok=True)
    drop = C[~C.keep].sort_values("precision")
    T, COLS, B = 150, 10, 6
    for c, r in drop.iterrows():
        g = crop[crop.category == c].sort_values("p_inv")
        rows_ = (len(g) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * (T + 4), rows_ * (T + 4) + 30), "white"); d = ImageDraw.Draw(sheet)
        d.text((6, 8), f"{c}: precision {r.precision:.2f} (weighted {r.precision_ds:.2f}); border: share valid "
                       f"(green 1 ... red 0); tag: Qwen format", fill="black")
        for k, x in enumerate(g.itertuples()):
            X0, Y0 = (k % COLS) * (T + 4), 30 + (k // COLS) * (T + 4)
            v = 1 - x.p_inv; col = (int(220 * (1 - v)), int(170 * v), 40)
            d.rectangle([X0, Y0, X0 + T, Y0 + T], fill=col)
            if x.filename in flagged:
                d.rectangle([X0 + B, Y0 + B, X0 + T - B, Y0 + T - B], fill=(150, 150, 150))
                d.text((X0 + 12, Y0 + T // 2 - 6), "nudity screen:\nnot shown", fill="white")
            else:
                im = Image.open(P / "img" / x.filename).convert("RGB").resize((T - 2 * B, T - 2 * B))
                sheet.paste(im, (X0 + B, Y0 + B))
            tag = f"{fmt.get(x.filename, '?')} {v:.2f}"
            d.rectangle([X0 + B, Y0 + B, X0 + B + 7 * len(tag), Y0 + B + 12], fill="white"); d.text((X0 + B + 1, Y0 + B), tag, fill="black")
        sheet.save(out / f"{r.precision:.2f}_{c.replace(' ', '_')}.jpg", quality=90)
    print(f"\nwrote {len(drop)} montages to {out} (nudity-flagged crops greyed out: "
          f"{sum(f in flagged for f in crop[crop.category.isin(drop.index)].filename)})")


if __name__ == "__main__":
    main()
