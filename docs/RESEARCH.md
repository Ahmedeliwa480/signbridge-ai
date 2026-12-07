# SignBridge AI: the research the product has to stand on

Written 7 December 2026. Every claim below is tied to a source, and every source was
opened while writing this. Where the literature does not answer a question, the text says so.

## 1. What the field can and cannot do

Sign language technology splits into three problems that are often confused with each other.

**Isolated sign recognition.** One sign, one label, whole clip. This is the mature end of the
field. On KArSL-502, the standard Arabic benchmark, pose-based sequence models reach the high
80s to low 90s in accuracy
([KArSL, TALLIP 2021](https://dl.acm.org/doi/fullHtml/10.1145/3423420)).
Our own slice reproduces this shape of result on a held-out signer (see `MODEL_CARD.md`).

**Continuous sign recognition (CSLR).** A whole signed sentence, no pauses, no segmentation.
This is where the field still struggles. On Isharah, the largest Arabic continuous benchmark,
the best published systems sit between roughly 19 and 36 percent word error rate in the
signer-independent setting
([Isharah, arXiv:2506.03615](https://arxiv.org/abs/2506.03615);
[AutoSign, arXiv:2507.19840](https://arxiv.org/html/2507.19840)).
A quarter of the words wrong, on a constrained set of sentences, from professional signers, is
the current ceiling. Free conversation is far beyond it.

**Sign language translation (SLT).** Signed sentence to spoken-language text, without an
intermediate gloss. The best gloss-free systems score around BLEU-4 25.5 on PHOENIX-2014T
(German) and 21.5 on CSL-Daily (Chinese)
([BeyondGloss, arXiv:2507.23575](https://arxiv.org/abs/2507.23575);
[MMSLT, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Kim_Leveraging_the_Power_of_MLLMs_for_Gloss-Free_Sign_Language_Translation_ICCV_2025_paper.pdf)).
BLEU-4 of 25 means the output is recognisably about the right thing and is not publication-quality
translation.

For Arabic specifically, a systematic review of 56 papers between 2014 and 2023 found that the
vast majority work on fingerspelling or isolated words, and very few attempt continuous
sentence recognition
([Alayed, Sensors 24(23):7798, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11644898/)).
That review is the clearest single statement of where Arabic SL research actually stands.

## 2. Gloss-based versus gloss-free

A **gloss** is a written label for a sign, in capitals, in the spoken language's word order. It
is not a translation: Arabic Sign Language has its own grammar, and a gloss sequence is an
annotation artifact.

**Gloss-based** pipelines run video to gloss sequence (often with CTC or an HMM for alignment)
and then gloss to Arabic text. They are easier to supervise because the intermediate label
exists in the datasets, and they fail in a specific way: alignment errors in stage one become
translation errors in stage two, and every stage needs its own training run.

**Gloss-free** pipelines skip the intermediate label and decode text directly from visual
features. They have overtaken gloss-based methods on the standard benchmarks. AutoSign is the
clearest Arabic example: a 1D-CNN pose compressor feeding an AraGPT2 decoder, no CTC, no gloss
bottleneck, 6.1 percent better WER than the best prior system on Isharah-1000
([arXiv:2507.19840](https://arxiv.org/html/2507.19840)).
A 2025 re-implementation study also showed that a large share of reported gloss-free gains come
from backbones, tuning and metric conventions rather than from the method itself, and that
per-character BLEU on CSL-Daily inflates scores
([CVIU 2025, doi:10.1016/j.cviu.2025.104498](https://doi.org/10.1016/j.cviu.2025.104498)).
Read every Arabic SLT number with that in mind.

**Decision for SignBridge:** gloss-free for anything that outputs Arabic text, with glosses kept
as an internal annotation and debugging layer. Gloss labels are still needed for data curation
and for the avatar, which signs one gloss at a time.

## 3. Egyptian Sign Language, specifically

The published Egyptian literature is thin. Two papers, both small:

- ESLDL, an integrated CNN+RNN model with the first Egyptian dataset for emotion words and
  pronouns ([NILES 2021](https://doi.org/10.1109/niles53778.2021.9600492)).
- A CNN and CNN+LSTM study on nine Egyptian words with similar signs, reporting 90 percent and
  72 percent ([arXiv:2107.13647](https://arxiv.org/pdf/2107.13647)).

There is no Egyptian continuous benchmark, no Egyptian sign-to-text translation result, and no
Egyptian dataset large enough to train a product on. Regional variation inside Egypt is itself
documented at roughly 20 percent between regions in the second paper above.

**Consequence for the product:** Egyptian has to be treated as a data collection problem first
and a modelling problem second. See `COLLECTION.md`.

## 4. Signing avatars

The established open route is SiGML, an XML notation built on HamNoSys, played by the JASigning
avatar from the University of East Anglia, free for research use
([JASigning](https://vh.cmp.uea.ac.uk/index.php/JASigning)). There is an Arabic SiGML lexicon of
1,197 signs on Hugging Face, licence marked "other", so commercial use needs permission
([arabic-sign-language-sigml](https://huggingface.co/datasets/Ahmed-Alethary/arabic-sign-language-sigml)).
Mada's Jumla project publishes a 1000+ word Arabic SL dictionary and a grammar framework
([jumla.mada.org.qa](https://jumla.mada.org.qa/?lang=en)).

The ceiling is not rendering quality, it is grammar. An avatar concatenates signs. It has no
facial grammar, no use of signing space for reference, no non-manual marking of questions or
negation. Deaf users consistently describe such output as understandable word by word and wrong
as a sentence. Any honest avatar feature is therefore labelled "sign-by-sign rendering", not
"translation".

## 5. Speech, the other half of the conversation

**Speech to text.** Whisper large-v3 fine-tuned on Arabic reports 12.51 percent WER on Common
Voice 17 ([whisper-large-v3-arabic](https://huggingface.co/Omar10lfc/whisper-large-v3-arabic)).
A weakly supervised Arabic ASR reports 26.68 average WER across six Arabic test sets, and shows
how far dialectal Egyptian drifts from MSA
([arXiv:2504.12254](https://arxiv.org/pdf/2504.12254v2.pdf)).
Egyptian dialect is the weak point of every model here.

**Text to speech.** `edge-tts` gives neural Arabic voices with Egyptian locale
(`ar-EG-SalmaNeural`, `ar-EG-ShakirNeural`) with no API key and no card
([edge-tts](https://github.com/rany2/edge-tts)). It is a hosted Microsoft service behind an
unofficial client, which is fine for a free prototype and a dependency risk for a product.

## 6. What already exists in code

Checked before planning any build, because three public projects already do parts of this:

| Project | Licence | What it does | What it means for us |
|---|---|---|---|
| [yousefelkilany/Word-level-Arabic-Sign-language](https://github.com/yousefelkilany/Word-level-Arabic-Sign-language) | MIT | MediaPipe + ST-Transformer on KArSL-502, ONNX export, 502-entry Arabic/English label list | Do not rebuild isolated word recognition blind. We reuse the label list and treat it as a baseline. |
| [Digital-Fingers-Team/sli-ai](https://github.com/Digital-Fingers-Team/sli-ai) | MIT | Browser Arabic SL interpreter, sign to text to speech, live fingerspelling, on-device letter fine-tuning | Proves the in-browser ONNX route works. We adopt it. |
| [Alaa-Alyy/esl-two-way-translator](https://github.com/Alaa-Alyy/esl-two-way-translator) | none stated | Egyptian SL two-way, sentence level, sign to speech and speech to sign with a three.js avatar, marked in development, created 18 Nov 2026 | Closest existing work to this product. No licence means no reuse. It is also a warning: the idea is being built in public right now. |

## 7. The honest summary

- Isolated Arabic sign recognition: a solved engineering problem with public code.
- Continuous Arabic sign recognition: research-grade, 20 to 36 percent word error rate.
- Arabic sign to text translation: research-grade, roughly BLEU-4 21 to 26.
- Egyptian anything: nine words in the literature, no benchmark, no corpus at scale.
- Avatars: playable today, grammatically wrong by construction.
- Therefore the product's defensible asset is Egyptian data and the workflow that produces it,
  not the model architecture. The model is the part we can copy from the literature.
