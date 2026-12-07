"""Tests for the Arabic text-to-gloss matcher.

Pure standard library, no model, no network: this is the part of the speech pipeline that must
never quietly do the wrong thing, so it runs on every push.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

from text_to_gloss import Glosser, normalize  # noqa: E402


def _by_text(result, text):
    return next(g for g in result["glosses"] if g["text"] == text)


def main():
    g = Glosser()

    # normalisation folds the letters that actually differ between label and typed input
    assert normalize("أحمد") == "احمد"
    assert normalize("مِيزَان") == "ميزان"
    assert normalize("حرارة") == "حراره"
    assert normalize("مستشفى") == "مستشفي"

    # exact multi-word label
    r = g.gloss("تحليل دم")
    assert r["matched"] == 1 and r["glosses"][0]["sign_id"] == 101, r
    assert r["glosses"][0]["method"] == "dictionary"

    # attached conjunction is stripped only when the stem is a real sign
    r = g.gloss("التهاب وتورم وزكام")
    assert [x["sign_id"] for x in r["glosses"]] == [111, 112, 113], r
    assert r["coverage"] == 1.0

    # definite article
    r = g.gloss("المختبر")
    assert r["glosses"][0]["sign_id"] == 109, r

    # speech recognition noise: a trailing letter must not throw the word away
    r = g.gloss("تحليل دمن")
    hit = _by_text(r, "تحليل دمن")
    assert hit["sign_id"] == 101 and hit["method"] == "fuzzy", hit
    assert hit["score"] >= 0.85

    # but an unrelated sentence stays unknown rather than matching something confident and wrong
    r = g.gloss("ذهبت إلى المدرسة")
    assert r["matched"] == 0, r
    assert set(r["unknown"]) == {"ذهبت", "الي", "المدرسه"}

    # nothing is silently dropped: every input word is accounted for
    r = g.gloss("أريد تحليل دم")
    assert r["total"] == len(r["glosses"]) and r["unknown"] == ["اريد"]

    # digits spelled as words reach the numeric labels
    r = g.gloss("واحد")
    assert r["glosses"][0]["sign_id"] is not None, r

    labels = json.load(open(os.path.join(ROOT, "models", "karsl502_labels.json"), encoding="utf-8"))
    assert r["vocabulary"] == len(labels["AR_WORDS"]) == 502

    print("ok: gloss matcher, %d vocabulary entries" % r["vocabulary"])


if __name__ == "__main__":
    main()
