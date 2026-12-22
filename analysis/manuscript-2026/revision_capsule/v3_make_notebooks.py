"""v3_notebooks/*.py (cells split at '# %%') -> OUT/code/notebooks/*.ipynb, without outputs."""
import re, sys
from pathlib import Path
import nbformat as nbf

OUT = Path(sys.argv[1]) / "code" / "notebooks"; OUT.mkdir(parents=True, exist_ok=True)
for src in sorted((Path(__file__).parent / "v3_notebooks").glob("*.py")):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    for block in re.split(r"^# %%", src.read_text(), flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        if head.strip() == "[markdown]":
            nb.cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").split("\n"))))
        else:
            nb.cells.append(nbf.v4.new_code_cell(body.strip("\n")))
    nbf.write(nb, OUT / f"{src.stem}.ipynb", version=4)
    print(src.stem, len(nb.cells), "cells")
