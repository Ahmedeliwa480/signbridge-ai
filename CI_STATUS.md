# CI status

## Now: running, and it caught a real bug

Workflow runs execute again. Current state of the three jobs on the latest commit:

- `model`: passes. Loads the shipped ONNX, checks 502 classes and the logits shape.
- `gloss`: passes. The text-to-gloss matcher returns the expected signs for its test phrases.
- `api`: passed after the fix below.

The `api` job failed on its first real run with

```
RuntimeError: Form data requires "python-multipart" to be installed.
```

raised while FastAPI builds the routes for the upload endpoints. This was not a test problem: the
workflow's `pip install` line listed `numpy onnxruntime fastapi httpx` and left out
`python-multipart`, which `services/api/requirements.txt` already required. The API would have
failed to start anywhere that installed from the workflow's list, so the fix went into the
workflow line, not into the test.

## Before that: GitHub was not starting runs

Between 19:22 and 19:44 on 7 December 2026 every run ended in `Startup failure` before any job was
created, with GitHub's own error:

> An unexpected error has occurred and we've been automatically notified. Errors are sometimes
> temporary, so please try again. If the problem persists, please check whether the Actions
> service is operating normally at https://githubstatus.com. Should you need to contact Support,
> please visit https://support.github.com/contact and include request ID:
> 041D:37BCAA:105696:204921:6B170545

What was checked at the time:

- githubstatus.com reported Actions as operational.
- The repository's Actions settings allow all actions; Actions was not disabled.
- `.github/workflows/ci.yml` parsed as valid YAML with three jobs.
- The first run on commit `414d8ca` completed successfully, so the setup itself worked.
- The failing runs predated the current workflow file, so the workflow was not the cause.

The startup failures stopped on their own; no change on this side fixed them. The note stays here
because it explains the gap in run history.

## The test scripts also pass locally

```
python3 tests/test_model_smoke.py     # ok: 502 classes, logits (1, 502)
python3 tests/test_text_to_gloss.py   # ok: gloss matcher, 502 vocabulary entries
python3 tests/test_speech_api.py      # ok: full speech chain, heard 'التهاب وتورم وزكام', coverage 100%
```

The speech test runs the whole chain (synthesise Arabic, transcribe it, gloss it) when the speech
dependencies are installed, and skips that part with a clear message when they are not.
