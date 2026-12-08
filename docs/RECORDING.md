# Recording page for new signers

`web/record.html` is the tool that turns a new signer into training data. It exists because the
thing that caps accuracy is signer coverage, not code: two training signers per class, 20 to 40
clips each, holds a new person at 33 to 47 percent no matter what the model does.

This is a data collection tool. It is deliberately plain, and it is not a product screen: the app
UI, the avatar and all design decisions still wait for the product owner to choose from options.

## For a volunteer, today

Send them this link: <https://ahmedeliwa480.github.io/signbridge-ai/record/>

It is served over https, so the phone camera works, and nothing has to be installed. They tick
the consent box, enter a signer id, record the core vocabulary, then press **Share clips** and
send the file to whoever invited them through the phone's own share sheet (WhatsApp, email, any
app). If their browser cannot share a file, the button is disabled and they press **Download
clips** instead and send the file themselves. No address is published on the page: the person who
invited the volunteer gives it to them directly.

`docs/PARTNERSHIP.md` and `docs/PARTNERSHIP_AR.md` are the one page brief to send an
organisation that might provide signers.

## Running it locally, for development

It needs a local web server, because browsers block module imports and `fetch` from `file://`:

```
cd /path/to/signbridge-ai
python3 -m http.server 8000
# then open http://localhost:8000/web/record.html
```

The camera needs a secure context: `localhost` counts, a plain `http://` address on the network
does not. Everything stays in the browser until the signer presses Download. There is no upload,
no account and no server component.

## What the signer does

1. Enter a signer id. Use something that cannot collide with KArSL's `01`, `02`, `03`.
2. Pick a sign from the core vocabulary, press Start camera.
3. Stand so both shoulders and both hands are inside the frame, face the camera, keep the whole
   sign inside it. The status line tells you whether the pose is detected and how many hands.
4. Press Record and perform the sign once. Recording runs about 2.4 seconds.
5. Repeat at least five times per sign, varying nothing except the sign itself: same distance,
   same lighting, same background. Variation between repetitions is what teaches the model
   invariance; variation inside one signer's setup is noise.
6. Press Share clips to send the file from the phone, or Download to save it. The file is
   `signbridge-<signer>-<timestamp>.json`.

The page refuses a clip that has no movement or too few frames, and says why, instead of saving a
bad clip that will quietly hurt the model later.

## What it exports

```json
{
  "format": "signbridge-recordings-v1",
  "feature_dim": 258,
  "clip_frames": 8,
  "recorded_by": "04",
  "clips": [{"signer": "04", "sign_id": 101, "frames": [[...258 floats...]], "motion": 0.01}]
}
```

258 numbers per frame, the same base contract as `docs/FEATURES.md`: pose 33 landmarks with
visibility, then 21 landmarks per hand, normalised by the shoulder midpoint and shoulder width.
The handshape block is not stored; `ml/build_features_v2.py` derives it, so there is one place
that owns that derivation.

## Importing into the pipeline

```
python3 ml/import_recordings.py --json signbridge-04-*.json --out /downloads/karsl/recorded
```

It writes one npz per clip with the same fields KArSL clips carry (`features`, `sign_id`,
`signer`, `recording_id`, `source_frames`, `split`), prefixes the signer id with `rec` so recorded
people never collide with KArSL's, and prints every rejection with its reason. A dry run is
`--dry-run`.

## Honest limits

1. **The browser landmarker is not the Python one.** The page runs MediaPipe tasks-vision in the
   browser; the training pipeline uses the Python `mediapipe` package. Versions can differ
   slightly, and a landmark difference at serving time is a silent accuracy loss. Before trusting
   recorded clips, run the same video through both and compare, which is the same contract test
   `docs/FEATURES.md` asks for. If they disagree, record the video and extract with
   `ml/extract_landmarks.py` instead of trusting the browser's landmarks.
2. **One camera, no depth.** z is MediaPipe's estimate, not measured. Signs that differ only in
   depth will be hard.
3. **No label checking.** The page trusts the signer picked the right sign. A second person
   reviewing a sample of clips is what keeps a dataset honest, and it is not built.
4. **It is a first version.** No queue, no resumable sessions, no per-signer progress tracking.
   Those matter once more than one person is recording at a time.
