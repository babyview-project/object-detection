# %% [markdown]
# # 01. Detection validation and the category set
#
# **Paper:** Results, "Validating object detections"; Methods, "Category inclusion" and "Validation"; SI 1.1; Supplemental Figures A1 and A2.
#
# **Workflow**
# 1. Gold set: trained coders corrected Qwen's detections on 997 BabyView frames. Precision and recall per category
#    (`data/validation/gold_set_by_category.csv`) → Supplemental Figure A1.
# 2. Crowd study: 181 core categories (present in all five datasets), 30 crops each, rated by four raters per crop.
#    A category's precision is the mean share of raters who judged its crops valid (2–2 ties count .5).
#    Rule: keep a category if precision > .50 → 152 categories.
# 3. Main set: the 152 minus the two CDI "outside" categories (building, stick) → the 150 categories of every main
#    result (`data/categories/main_set_150.txt`) → Supplemental Figure A2.
#
# The gold-set and crowd scoring used the coders' and raters' responses, which stay with the restricted data
# (`code/pipeline/annotation/`); the per-category summaries are in `data/validation/`.

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd
from IPython.display import Image, display
from bvobjects import data as D, figures as F

# %% [markdown]
# ## 1. Gold set: precision and recall per category (Supplemental Figure A1)
# Categories with at least 60 Qwen boxes in the gold set. Body parts are left out (privacy).

# %%
b = pd.read_csv(D.DATA / "validation" / "gold_set_by_category.csv", index_col=0)
b = b[b.qwen_boxes >= 60]
b = b[[D.QWEN_DOMAIN.get(n, "other") != "body_parts" for n in b.index]]
print(len(b), "categories; median precision", round(b.precision.median(), 2), "; median recall", round(b.recall.median(), 2))
display(Image(F.gold_set_categories(b), width=700))

# %% [markdown]
# ## 2–3. Crowd precision and the main set (Supplemental Figure A2)

# %%
t = pd.read_csv(D.DATA / "validation" / "crowd_precision_by_category.csv")
t = t.sort_values("precision", ascending=False).reset_index(drop=True)
t["kept"] = t.category.isin(D.MAIN)
t["domain"] = t.category.map(D.DISPLAY_DOMAIN)
t["status"] = ["kept" if k else ("passed, excluded (outdoor)" if p > .5 else "below .50") for k, p in zip(t.kept, t.precision)]
t[["category", "domain", "precision", "ci_lo", "ci_hi", "kept", "status", "precision_ds", "keep_strict"]].to_csv(
    D.out("01_validation", "crowd_precision.csv"), index=False)
print(f"{len(t)} rated categories; {(t.precision > .5).sum()} with precision > .50; "
      f"{t.kept.sum()} in the main set; excluded as outdoor: {sorted(t.category[t.status == 'passed, excluded (outdoor)'])}")
display(Image(F.crowd_precision(t), width=700))

# %% [markdown]
# The main set by THINGS-27 domain (categories of smaller THINGS-27 groups are shown as "other"):

# %%
pd.Series([D.domain(c) for c in D.MAIN]).value_counts().rename("categories").to_frame()
