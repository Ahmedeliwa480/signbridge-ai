# CI status: blocked on GitHub's side

As of 7 December 2026, GitHub Actions is not starting workflow runs for this repository. Every
run after the first one ends in `Startup failure` before any job is created, with GitHub's own
error:

> An unexpected error has occurred and we've been automatically notified. Errors are sometimes
> temporary, so please try again. If the problem persists, please check whether the Actions
> service is operating normally at https://githubstatus.com. Should you need to contact Support,
> please visit https://support.github.com/contact and include request ID:
> 041D:37BCAA:105696:204921:6B170545

What was checked:

- githubstatus.com reported Actions as operational at the time.
- The repository's Actions settings allow all actions; Actions is not disabled.
- `.github/workflows/ci.yml` parses as valid YAML with three jobs (`model`, `gloss`, `api`).
- Run #1 on commit `414d8ca` completed successfully, so the setup itself works.
- The first two failing runs used the original single-job workflow, so the failures are not
  caused by the current workflow file.

## The three test scripts pass locally

```
python3 tests/test_model_smoke.py     # ok: 502 classes, logits (1, 502)
python3 tests/test_text_to_gloss.py   # ok: gloss matcher, 502 vocabulary entries
python3 tests/test_speech_api.py      # ok: full speech chain, heard 'التهاب وتورم وزكام', coverage 100%
```

The speech test runs the whole chain (synthesise Arabic, transcribe it, gloss it) when
faster-whisper and edge-tts are installed, and skips those routes when they are not, so CI can
run it without a model download.

This file exists so nobody reads a red badge as a broken build. It should be deleted once the
runs start again.
