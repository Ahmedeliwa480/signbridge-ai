# Licence matrix

Two separate questions, answered separately: what we may do with the data, and what a user may
do with our code.

## Our code

Apache-2.0 (see `LICENSE`). Permissive, patent grant included, usable commercially.

## Model weights in this repository

Trained on KArSL-502, which carries no public licence and is described by its authors as
"freely available for researchers". So:

| Use | Allowed |
|---|---|
| Research, teaching, portfolio, benchmark comparison | Yes |
| Commercial product | **No, not without written permission from Hamzah Luqman (hluqman@kfupm.edu.sa)** |

The same restriction passes to any derivative weights.

## Data, per source

| Source | Licence | Attribution required | Commercial | Redistribution |
|---|---|---|---|---|
| KArSL-502 | none public, research access | cite TALLIP 2021 paper | No | No |
| KArSL pose mirror (Kaggle) | CC BY-SA 4.0 on the mirror, conflicts with upstream | yes | No, upstream governs | No |
| ArSL21L | CC BY 4.0 | yes | **Yes** | Yes with attribution |
| Egyptian Sign Language (Metwalli) | CC BY 4.0 | yes | **Yes** | Yes with attribution |
| Arabic words sign language video dataset (Zenodo 8035320) | CC BY 4.0 | yes | **Yes** | Yes with attribution |
| Isharah | custom, non-commercial academic | cite | No | No |
| ArabSign | email request, paper CC BY-NC-SA 4.0 | cite | No | No |
| INCLUDE | CC BY 4.0 | yes | **Yes** | Yes with attribution |
| Arabic SiGML lexicon | "other" | cite | No, ask first | Ask |
| JASigning avatar | free for research use | cite UEA | Check before shipping | No |

## Rules this repository follows

1. No dataset video or frame is committed here. Only code, docs, the label list and our own
   trained weights.
2. Every derived artifact names its source dataset and that dataset's licence.
3. Anything trained on a non-commercial dataset is marked non-commercial in the model card.
4. Commercial release path: retrain on data we own or on CC BY datasets, or obtain written
   permission. Both are on the roadmap.
