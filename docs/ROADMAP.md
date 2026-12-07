# Roadmap

Ordered by the product owner's instruction: data and model first, then backend and AI core,
then design and frontend, then the avatar. Design options are presented before anything
visual is built.

## Phase 0, done (week of 7 December 2026)

- Research and dataset/licence audit, sourced.
- Landmark pipeline, training pipeline, ONNX export.
- First model: 65 KArSL signs, 85.3 percent top-1 on held-out recordings of one signer. Superseded by the 502-sign model.
- Inference API with four routes, tested.

## Toward 80-85 percent signer-independent top-1

The product owner's target is 80 to 85 percent top-1 on a signer never seen in training, with 90
percent as the stretch. Every number below is the held-out figure, measured, not projected.

| Stage | What changed | Held-out top-1 | Held-out top-5 | Status |
|---|---|---|---|---|
| v0.2 | 502 signs, 258 landmarks, signers 01+02, held out 03 | 28.9% | 50.4% | done, superseded |
| v0.3 (A) | + 46 handshape numbers (finger angles, palm normal) | 37.0% | 60.5% | done, shipped |
| A check | same model, held out signer 02 instead, trained 01+03 | 33.1% | 60.4% | done, confirms the number is not one person |
| B (core set) | closed set of 145 curated high-utility signs | 47.7% | 73.3% | done, 32 points under target |
| C | accuracy vs vocabulary size at 45, 86, 145 signs | 51.0% at 85, 47.7% at 145 | | done |
| C2 | 40 epochs with time-warp, rotation, scale and jitter augmentation, two-model ensemble | 51.7% | 78.2% | done on signer 02, but +4 is inside the run-to-run noise and the ensemble did not replicate on signer 03 |
| D | more signers through the recording page, then full 502 | not started | | blocked on signer coverage |

Stage D is the one that closes the gap, and it is now measured rather than assumed. Same
features, same model, same 145 signs, only the number of training signers changed
(`docs/SIGNER_SCALING.md`): one training signer gives 17 to 28 percent top-1 on an unseen person,
two give 39 to 50 percent. Every modelling change tested together, longer training plus
augmentation plus a two-model ensemble, was worth about 4 points; one more training signer was
worth about 20. Training-signer validation accuracy sits at 99 to 100 percent in every run, so
the model is memorising the people it has, not failing to fit them.

There is a second, honest way to meet an accuracy promise today: let the app say "not sure,
repeat that". With the confidence gate shipped in serving, the model answers about 37 percent of
core-vocabulary clips at roughly 80 percent precision, and about 16 percent of full-vocabulary
clips at the same precision (`docs/SELECTIVE.md`). That is a promise a deaf user can rely on while
signer coverage catches up, and it is the reason the interface must never show a sign without a
confidence signal.

Everything structural tried so far, in one place: handshape features (+7 points on the full
vocabulary), vocabulary narrowing (+11), augmentation and ensembling (inside the noise), inference
averaging (nothing), onboarding adaptation (+1), pseudo-labelling (-5), a no-training centroid
classifier (-18), and a contrastive objective (top-1 tie, +2.6 top-5). One extra training signer
is worth about 20.

The recording page is therefore part of the plan, not an afterthought: a plain functional page,
no design decisions, that records a new signer doing the core vocabulary in fixed conditions,
checks the landmarks and the label as it goes, and exports the same clip format the pipeline
trains on (`docs/RECORDING.md`). The projection in `docs/SIGNER_SCALING.md`, labelled as a
projection, is that 80 to 85 percent needs roughly five to eight recorded signers. The first run
that can be tested against it is signers 01 to 04 training, 05 held out.

## Phase 1, weeks 1 to 3: model that deserves the name

- Done: all 502 KArSL signs extracted, 13,557 clips, signers 01 and 02.
- Signer-independent evaluation on signer 03, done: **28.9 percent top-1, 50.4 percent top-5**
  on 316 signs. The target was above 70 percent; it is not met, and closing that gap is the
  next milestone. See `docs/EVAL_SIGNER_INDEPENDENT.md`.
- Add face landmarks and a confidence gate that says "not sure" instead of guessing. A wrong
  confident answer is worse than no answer for a deaf user.
- Replace the GRU with a pose transformer, keep the ONNX contract.
- Publish the model card with real signer-independent numbers.

## Phase 2, weeks 3 to 6: AI core and backend

- Speech to text with Whisper, Arabic, dialect-aware prompting.
- Text to speech with Egyptian voices, queued and interruptible.
- Session service: WebSocket stream of landmarks in, partial hypotheses out, so the app can
  show words as they are signed.
- Sentence assembly: isolated signs become a gloss stream, gloss stream becomes Arabic
  through the translation layer.
- Rate limits, auth, and a free-tier deployment that survives real use.

## Phase 3, weeks 6 to 10: design, app, avatar, with options first

- Present three app design directions and three avatar candidates with links before building
  any of them. The owner picks.
- Flutter app: camera, transcript, conversation mode, offline model.
- Avatar service: SiGML generation from gloss sequences, JASigning or a WebGL character,
  labelled as sign-by-sign rendering.
- Sign Academy: lesson structure, practice mode, progress. This is the part competitors do
  not have.

## Phase 4, weeks 10 to 16: Egyptian data programme

The only phase that creates a moat.

- Recording tool: guided capture, lighting and framing checks, automatic quality rejection.
- Gloss annotation tool: two annotators, disagreement flagging, glossary that grows.
- Recruit deaf signers as paid contributors, with consent and a licence that permits
  commercial use. This is the part that cannot be copied from a paper.
- Target: 300 Egyptian signs, 3 or more signers, 30 repetitions each, then retrain.

## Phase 5, continuous Egyptian signing

- Sentence-level data collection, gloss alignment, gloss-free decoder.
- Accept and state the ceiling: 20 to 36 percent word error rate is where the field is.

## What we will not promise

- Free conversation in Egyptian Sign Language within months.
- An avatar that produces grammatical Egyptian Sign Language rather than gloss-by-gloss
  rendering.
- Commercial use of KArSL, Isharah or ArabSign trained weights without written permission.
