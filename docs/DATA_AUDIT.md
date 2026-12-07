# Data audit: every Arabic sign language dataset worth using

Verified 7 December 2026 against each publisher's own page or API, not from memory.
"Commercial" answers whether a company could ship a product trained on it without asking
anyone. Access notes record what actually happened when we tried to download it.

| Dataset | Language / scope | Contents | Size | Licence | Commercial use | Access | Download |
|---|---|---|---|---|---|---|---|
| **KArSL-502** (Sidig et al., TALLIP 2021) | Arabic, isolated words | 502 signs, 3 signers, 50 reps, 75,300 clips; RGB, depth, Kinect skeleton | ~14 MB per clip raw; mirrors are 33.7 GB of frames | No public licence. Site says "freely available for researchers" | **No.** Written permission from Hamzah Luqman needed | Official site now links Google Drive folders; old SharePoint links dead. Two working mirrors on Hugging Face | https://hamzah-luqman.github.io/KArSL/ ; https://huggingface.co/datasets/sondosafify/KArSL-502 ; https://huggingface.co/datasets/FatimahEmadEldin/karsl-502-arabic-sign-language-final |
| **KArSL-502 pose mirror** | Arabic, isolated words | MediaPipe keypoints already extracted, 75,515 clips | 28 GB | Listed CC BY-SA 4.0 on Kaggle; upstream says no licence | **No** (conflict between mirror and upstream; upstream wins) | Kaggle account required | https://www.kaggle.com/datasets/tfmohamedyahia/kars502-pose-75 |
| **ArSL21L** | Arabic fingerspelling | 32 letters, 14,202 images, 50 people | 845,946,425 bytes (data.zip) | CC BY 4.0 | **Yes**, with attribution | Direct download; Cloudflare blocks scripted fetches, browser works | https://data.mendeley.com/datasets/f63xhm286w/1 |
| **Egyptian Sign Language** (Metwalli) | Egyptian, isolated words | Current version 3 publishes **only AGGREGATED_DATA.csv**. The 550 raw videos described on the version 1 page are not in the current file list | 2.9 MB | CC BY 4.0 | Yes for what is published | Direct download via Mendeley API | https://data.mendeley.com/datasets/39tbt2jd7r/1 |
| **Arabic words sign language video dataset** (Egyptian Chinese University) | Egyptian, isolated words | 3,000 videos, 30 signs, 5 volunteers, phone cameras, varied backgrounds | 23.0 MB total (Dataset.rar) | CC BY 4.0 | **Yes**, with attribution | Zenodo blocks our network (403); browser download works | https://zenodo.org/records/8035320 |
| **Isharah** | Saudi, continuous sentences | 30,000 clips, 18 signers (11 deaf), gloss + Arabic sentence annotations, subsets 500/1000/2000 | Not stated publicly | Registration + usage agreement, non-commercial academic only, no redistribution | **No** | Registration form | https://snalyami.github.io/Isharah_CSLR/ |
| **ArabSign** | Arabic, continuous sentences | 9,335 samples, 50 sentences, 6 signers, 95-sign vocabulary, 10h13m, Kinect | Not stated publicly | Email request; paper CC BY-NC-SA 4.0 | **No** | Email hluqman@kfupm.edu.sa | https://hamzah-luqman.github.io/ArabSign/ |
| **INCLUDE** | Indian SL, isolated words | 263 signs, 4,287 videos, 15 categories | Several GB | CC BY 4.0 | **Yes**, with attribution | Zenodo (blocked from our network); metadata + script on HF | https://zenodo.org/records/4010759 |
| **ArabicSL-Net** | Egyptian Arabic, words | 307 words, ~30,000 videos | Not available | Not stated | No | Kaggle dataset is private, "under preparation" | https://zenodo.org/records/7771372 |
| **Arabic SiGML lexicon** | Arabic, avatar notation | 1,197 signs in SiGML/HamNoSys for a 3D signing avatar | Small | "other" on Hugging Face | **No**, needs permission | Direct download | https://huggingface.co/datasets/Ahmed-Alethary/arabic-sign-language-sigml |

## What this means

1. **Commercially clean today:** ArSL21L, the 30-sign Egyptian Zenodo set, INCLUDE, and the
   Metwalli aggregated CSV. That is fingerspelling, thirty signs, Indian Sign Language, and a
   table. None of it is enough for an Egyptian product.
2. **Research-clean but not shippable:** KArSL-502 is the right benchmark and the field's
   standard, and we use it for the first model. Shipping on it needs a signed permission.
3. **Best continuous Arabic data** (Isharah, ArabSign) is non-commercial and gated. Worth
   requesting for research credibility, useless for a product.
4. **There is no Egyptian corpus at usable scale.** The literature's Egyptian work is nine
   words. Every shippable Egyptian feature needs data we record ourselves, which makes the
   collection tool and the gloss annotation workflow product features, not afterthoughts.
   See `COLLECTION.md`.

## Access reality check

- Hugging Face: fast and unauthenticated from our environment (about 100 MB/s).
- Zenodo: 403 "unusual traffic" from our network. Downloads work from a normal browser.
- Mendeley: Cloudflare challenge on file downloads from scripts. Browser works.
- Kaggle: needs an account and API token; 28 GB is out of scope for a free CPU slice.
