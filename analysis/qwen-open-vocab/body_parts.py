"""Body-part categories: one rule for every analysis that leaves body parts out (2026-12-18).

Body parts are left out of every analysis (privacy; build_frame_stats.py). A category is a body part if its name is in
BODY (the CDI body-part words and the THINGS "body part" concepts) or Qwen's category hierarchy puts it in body_parts
(out/private/open_renamed/categories.csv). The main set never had body parts; the open-vocabulary sets (Tier 1, 828
categories; its 592 with >= 30 depicted exemplars) did until 2026-12-18, when they were dropped from Fig. 4 and the
breadth figure (co-author checklist: the figures showed hand and face blocks).

People (2026-12-21): the prompt asked for people to be labeled "person" (excluded), but the model sometimes named them
more specifically (adult, baby, boy, child, girl, man, woman) or named characters (e.g., santa claus). The 13 categories
of the THINGS-27 "people" domain are left out like body parts (co-author check: a "people" domain conflicted with the
Methods). drop_body_parts() drops both, so the open-vocabulary sets are 795 of the 828 categories.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

BODY = {"arm", "beard", "ear", "eye", "eyes", "face", "feet", "finger", "fingers", "foot", "hair", "hair bun", "hand", "hands",
        "head", "knee", "leg", "legs", "lip", "lips", "mouth", "nose", "skeleton", "skull", "tattoo", "teeth", "toe", "toes",
        "thumb", "tongue", "wrist", "elbow", "shoulder", "neck", "chin", "cheek", "eyebrow", "forehead", "belly", "body"}


def body_part_categories():
    """Every category name the rule calls a body part."""
    qd = pd.read_csv(HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain
    return BODY | set(qd[qd == "body_parts"].index)


def people_categories():
    """Categories in the THINGS-27 "people" domain (people named more specifically than "person", and characters)."""
    d = pd.read_csv(HERE / "out" / "private" / "open_renamed_things27" / "categories.csv", index_col=0).domain
    return set(d[d == "people"].index) | {"person"}


def drop_body_parts(cats):
    """Boolean mask over cats: True = keep (not a body part and not a person)."""
    out = body_part_categories() | people_categories()
    return [str(c) not in out for c in cats]
