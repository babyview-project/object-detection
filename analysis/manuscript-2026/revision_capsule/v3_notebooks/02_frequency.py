# %% [markdown]
# # 02. How often children see each category
#
# **Paper:** Results, "Category frequencies in the child's view are long-tailed"; Figure 2; Supplemental Figures A3 and A4; SI 1.2.
#
# **Workflow**
# 1. Prevalence: the share of all sampled frames (one frame every 5 s) in which a category is detected, pooled over
#    children (BabyView) or sessions (VEDB); all formats, and real objects only.
# 2. Long tail: a power law, value ∝ rank^−α, fit by least squares on log prevalence against log rank, for the 150
#    main-set categories (overall and per domain with ≥ 5 categories) and for the 795 open-vocabulary categories.
# 3. Figure 2 (BabyView), Supplemental Figure A3 (VEDB), Supplemental Figure A4 (BabyView against VEDB).
#
# Inputs: `data/counts/` (frames with each category, per child or session; frames sampled per child or session).

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd
from scipy.stats import spearmanr
from IPython.display import Image, display
from bvobjects import data as D, figures as F, stats as S

# %% [markdown]
# ## 1. Prevalence of the 150 main-set categories

# %%
P = pd.DataFrame({f"{ds}_{fm}": D.prevalence(ds, fm, D.MAIN) for ds in ("bv", "vedb") for fm in ("all", "real")})
P["domain"] = [D.domain(c) for c in P.index]
P.to_csv(D.out("02_frequency", "prevalence.csv"), index_label="category")
print({ds: f"{D.frames_total(ds).frames.sum():,} frames" for ds in ("bv", "vedb")})
P.sort_values("bv_all", ascending=False).head(10)

# %% [markdown]
# ## 2. Power-law fits

# %%
fits = []
for ds in ("bv", "vedb"):
    for fm in ("all", "real"):
        v = P[f"{ds}_{fm}"]
        for dom, vv in [("all", v)] + [(d, v[P.domain == d]) for d in sorted(P.domain.unique())]:
            vv = vv[vv > 0]
            if len(vv) >= 5:
                a, r2 = S.power_law(vv.values)
                fits.append(dict(dataset=ds, formats=fm, domain=dom, n=len(vv), alpha=a, r2_log=r2))
fits = pd.DataFrame(fits)
fits.to_csv(D.out("02_frequency", "long_tail_powerlaw.csv"), index=False)
fits[fits.domain == "all"].round(3)

# %% [markdown]
# The same fit over the 795 open-vocabulary categories (the 828 Tier 1 categories without body parts and people):

# %%
rows = []
for fm in ("all", "real"):
    v = D.prevalence("bv", fm, D.OPEN_795); v = v[v > 0]
    a, r2 = S.power_law(v.values)
    rows.append(dict(formats=fm, domain="all", n=len(v), alpha=a, r2_log=r2))
tail795 = pd.DataFrame(rows)
tail795.to_csv(D.out("02_frequency", "long_tail_795_categories.csv"), index=False)
tail795.round(3)

# %% [markdown]
# ## 3. Figures

# %%
display(Image(F.long_tail(P, fits, "bv", name="Fig2"), width=800))

# %%
display(Image(F.long_tail(P, fits, "vedb", name="FigA3"), width=800))

# %%
s = P[(P.bv_all > 0) & (P.vedb_all > 0)]
rho = spearmanr(s.bv_all, s.vedb_all).statistic
print(f"BabyView vs VEDB prevalence: Spearman rho = {rho:.2f} ({len(s)} categories)")
display(Image(F.bv_vs_vedb(P, rho), width=650))
