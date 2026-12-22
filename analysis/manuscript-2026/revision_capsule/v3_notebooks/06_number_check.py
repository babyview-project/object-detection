# %% [markdown]
# # 06. Every number in the manuscript, checked against its table
#
# Each number the text reports is a row of `code/number_check/*.csv` (one file per part of the manuscript): the number
# as printed, the table it comes from, the row (a query) and the column. Tables under `results/tables/` were just
# recomputed by notebooks 01–05; tables under `data/precomputed/` come from the restricted pipeline
# (`data/precomputed/PROVENANCE.csv` names the script that wrote each). The check rounds each value to the decimals
# printed and compares.
#
# Put the manuscript's .tex files in `code/manuscript/` to also check that each number's anchor text
# occurs in the manuscript.

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd
from bvobjects import numbers

e = numbers.check()
e.to_csv(numbers.RESULTS / "number_check.csv", index=False)

# %% [markdown]
# Numbers per table:

# %%
e.assign(table=e.source.str.replace("results/tables/", "recomputed: ").str.replace("data/precomputed/", "precomputed: ")) \
 .groupby("table").agg(numbers=("id", "size"), match=("matches", "sum")).sort_values("numbers", ascending=False)
