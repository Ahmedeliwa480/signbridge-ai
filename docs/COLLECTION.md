# Data collection and gloss annotation protocol

Egyptian Sign Language has no corpus at usable scale, so this is the part of the product that
has to be built rather than downloaded. It is also the only durable advantage.

## Recording tool

A guided capture screen, phone or laptop, that a contributor can use without training.

1. **Consent and licence first.** Every contributor signs a release that permits commercial
   use of their recordings, names how long they are kept, and can be withdrawn. Deaf
   contributors are paid, not asked for a favour. That is the intent and it is not met yet: the
   project currently has no budget, so what a contributor gets today is credit, the tool itself
   and openly released data. `docs/PARTNERSHIP.md` says this plainly to partners rather than
   hiding it.
2. **Per sign prompt.** The target sign is shown as Arabic text plus a reference video from a
   deaf signer, never as a written description alone.
3. **Automatic checks before accepting a take:** one person in frame, both hands visible for
   at least 90 percent of frames, shoulders inside the frame, face lit, background static,
   clip length 1 to 4 seconds, no other person entering frame.
4. **Diversity by design.** Each sign recorded by at least 3 signers, in 2 settings each
   (home and daylight, home and lamp), with clothing changed between sessions. KArSL's own
   weakness is three male signers in one room, and Egyptian regional variation is documented
   at roughly 20 percent.
5. **Storage.** Landmarks plus video, video encrypted at rest, faces never used for identity.

## Gloss annotation

1. **Two annotators per clip, independently.** One deaf native signer is the reference.
2. **Glossary as a product artifact.** Each gloss gets an ID, Arabic label, English label,
   a written description of handshape, location, movement and orientation, plus a reference
   video. Disagreements create a new gloss entry rather than forcing a merge.
3. **Agreement metric.** Track inter-annotator agreement per gloss; anything below threshold
   goes to a third reviewer, not into training data.
4. **Non-manual features recorded separately.** Facial expression, mouthing, head movement and
   body shift get their own annotation fields, because they carry question and negation
   marking and every dataset that skips them produces models that cannot sign grammar.
5. **Versioned releases.** Every training run names a dataset release, with counts per gloss,
   per signer, per setting.

## Target sizes, in order

| Stage | Signs | Signers | Repetitions | Clips | Purpose |
|---|---|---|---|---|---|
| Pilot | 50 | 3 | 20 | 3,000 | Prove the tool and the annotation loop |
| Alpha | 150 | 4 | 25 | 15,000 | First model that is Egyptian rather than borrowed |
| Beta | 300 | 6 | 30 | 54,000 | Shippable vocabulary for daily conversation topics |
| Sentences | 200 sentences | 4 | 20 | 16,000 | Continuous signing research |

## Cost and time, free-only constraint

Recording and annotation cost money the moment real people are involved. Until there is a
budget, the honest plan is: build the tools, run the pilot with volunteers who consent to
commercial use, and treat paid collection as the first thing the product needs funding for.
