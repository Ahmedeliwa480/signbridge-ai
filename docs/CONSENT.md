# Consent for recorded sign language clips

Version 2, 8 December 2026. This is the statement every contributor sees and accepts on
`web/record.html` before they can record anything. The page will not start the camera, record a
clip, or export a file until the box is ticked, and `ml/import_recordings.py` refuses any export
whose `consent.accepted` is not true.

## Version history

- **v2, 8 December 2026.** The product is called Ishara. The only change from v1 is the product
  name inside the statement; the permissions, the retention and the withdrawal right are
  unchanged. Exports carry the version they were accepted under, so a clip recorded under v1 still
  says v1.
- **v1, 8 December 2026.** First version.

## The statement

> I agree that the clips I record on this page may be used to train Ishara's Egyptian Sign
> Language recognition model, and that the trained model may be published. No clip of me will be
> published. I can ask for my recordings to be deleted at any time by emailing the project, and
> they will be removed from the training set. I am 18 or older, or a parent or guardian agrees on
> my behalf.

## What it covers, and what it does not

Covered: training a recognition model on the clips, publishing the trained model weights, keeping
the clips for as long as the model is trained and retrained.

Not covered: publishing any clip, image or frame from the recording; sharing the raw recordings
with anyone else; using the recordings to advertise anything; identifying the contributor.

## What the export records

Each JSON export carries `consent.accepted`, `consent.statement_version` ("v1"),
`consent.statement_date` ("2026-12-08") and `consent.accepted_at`, so the version a contributor
agreed to travels with their clips and stays checkable later.

## Withdrawal

A contributor who asks to be removed is removed in full: their clips are deleted from the local
data directories, and any model trained on them is retrained without them before the next
release. Nothing is published per-clip, so withdrawal never requires pulling down a published
file.

## Why this exists

The rights gate on this project says consent, retention, reuse and what stays private must be
agreed before any clip is collected. This is that agreement, in the smallest form that still
records the answer.
