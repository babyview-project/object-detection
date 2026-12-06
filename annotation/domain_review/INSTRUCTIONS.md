# Domain review: instructions for RAs

## What you are doing

We analyse 182 object categories (airplane, apple, … zebra) found in young children's home videos. Each category needs
to be put into **one domain** (a broad group such as "animals" or "clothing") in **two separate schemes**:

1. **CDI domains**: the noun groups of the MacArthur-Bates Communicative Development Inventory (the parent checklist of
   children's early words).
2. **THINGS-27 domains**: the high-level categories of the THINGS object database (Hebart et al., 2019).

Each row already has a computer-made or provisional **suggestion**. Your job is to check every suggestion and choose
the right domain yourself. The suggestions are often right but not always. Please don't just accept them; decide each
one.

Expect about 1–1.5 hours. You can stop and continue later.

## The file

Open `domain_review.xlsx` and **save a copy as `domain_review_<your first name>.xlsx`**. Work only in your copy. If you
can't use Excel, the same rows are in `domain_review_template.csv`; type the domain names exactly as listed below.

Read these columns:

| Column | What it tells you |
|---|---|
| `category` | the category name |
| `meaning` | the dictionary sense the name was matched with (use this when a word has several meanings) |
| `things_concepts` | THINGS objects that were matched to this category (gives a feel for what is included) |
| `on_cdi_as` | if the word is on the CDI word list: the CDI's own group for it (e.g. "pen" is under *toys* on the CDI) |
| `babyview_boxes` | how often it was found in the children's videos (just for context) |
| `cdi_suggested`, `things27_suggested` | the current suggestion |

Fill in the yellow columns:

| Column | What to enter |
|---|---|
| `cdi_choice` | one CDI domain from the drop-down |
| `things27_choice` | one THINGS-27 domain from the drop-down |
| `unsure` | "yes" if you were not confident about either choice |
| `notes` | a short reason whenever you **disagree with a suggestion**, are unsure, or think two domains fit equally |

Ignore the grey columns at the far right; they are for us.

## General rules (both schemes)

1. **One domain per category.** If two fit, pick the one that describes what the object *is* (its kind), and mention
   the other in `notes`.
2. **Judge the object kind, not the format.** Many objects in the videos are toys, pictures or screens (a toy car, a
   cow in a picture book). Ignore that: "car" is a vehicle and "cow" is an animal, even if most of them were toys.
   Only categories that *are* toys by nature (doll, teddy bear, block, ball) go into a toy domain.
3. **Use the everyday sense in a family home.** If a word is ambiguous, use the `meaning` column. If that sense looks
   wrong for a home (e.g. "keyboard" is most likely a computer keyboard), choose for the everyday home sense and
   write in `notes` which sense you assumed.
4. **"none of these"** is fine when no domain fits. Don't force a category into a poor fit.
5. **Work alone.** Don't discuss answers with the other RA until you have both returned your file. We compare the two
   files afterwards and settle disagreements together.

## CDI domains

| Choose | Covers | Examples |
|---|---|---|
| animals | real or depicted animals, birds, fish, insects | dog, duck, butterfly |
| vehicles | things that carry people or goods | car, bus, airplane, stroller |
| toys | objects made for play; on the CDI also crayon, pen, pencil, glue, bubbles | ball, doll, block, puzzle |
| food & drink | things eaten or drunk | apple, cookie, juice |
| clothing | things worn on the body, incl. shoes and accessories | shirt, shoe, hat, diaper |
| body parts | parts of the body | hand, nose |
| small household items | portable objects used in the home | cup, spoon, book, phone, towel |
| furniture & rooms | furniture, fixtures and parts of rooms | chair, bed, door, window, sink |
| outside things & places | things and places found outdoors | tree, flower, sky, rock, swing, street |
| people | people and person-like characters | baby, man, Santa |
| none of these | | |

When `on_cdi_as` is filled, **use the CDI's own group** unless it clearly doesn't fit what the category means here.
For example, "chicken" and "fish" are on the CDI both as animals and as food; choose by what the `meaning` and
`things_concepts` columns describe (here, the animal). Explain any departure in `notes`.

## THINGS-27 domains

Use these 21 options. THINGS has a few finer labels that we merge into a broader one:

- bird → **animal**;
- fruit, vegetable, dessert → **food**;
- clothing accessory → **clothing**;
- kitchen appliance → **electronic device**;
- kitchen tool → **tool**.

| Choose | Examples |
|---|---|
| animal | dog, bird, fish |
| insect | ant, bee, butterfly |
| plant | plant, flower, tree |
| body part | hand, ear |
| food | apple, bread, cake |
| drink | juice, coffee |
| clothing | shirt, shoe, belt, glasses |
| vehicle | car, boat, airplane |
| part of car | wheel |
| furniture | chair, table, bed, shelf |
| home decor | picture frame, curtain, rug, vase, pillow |
| container | box, bag, basket, bottle, cup, bowl |
| electronic device | television, microwave, toaster |
| office supply | pen, paper, scissors, tape |
| tool | hammer, knife, spoon, brush |
| toy | doll, teddy bear, ball |
| musical instrument | piano, guitar, drum |
| sports equipment | basketball, racket, helmet |
| medical equipment | bandage |
| weapon | gun, sword |
| none of these | (e.g. building, sign, pole) |

THINGS often gives an object several labels. For example, knife is kitchen tool + tool + weapon, and ball is toy + sports
equipment. Choose the one label that best fits the object **as it appears in a home**: a knife at home is a **tool**,
not a weapon. Most examples above are THINGS's own labels.

## When you are done

Check that every row has both `cdi_choice` and `things27_choice` filled. Then send your file to the study lead, by
the usual lab channel. The file holds only category names, no images.
