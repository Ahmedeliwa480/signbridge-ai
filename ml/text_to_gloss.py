"""Arabic text to sign gloss: the text-to-sign input side of the pipeline.

This is a dictionary glosser, and it says so. It normalises Arabic, matches the longest phrase
it can against the 502-sign vocabulary the recognition model was trained on, and returns the
sign id for each matched span. Words it cannot match are returned as unknown rather than
silently dropped, because the honest failure is a word the avatar cannot sign yet.

It is not a translation model. Arabic to sign order needs reordering (sign languages are not
Arabic word order), and a real system learns that from parallel data, which does not exist for
Egyptian Sign Language at any usable size. The API keeps the gloss step separate so a learned
model can replace this one without touching anything else.

Two matching modes, both labelled in the output:

  dictionary  exact match on the normalised form, longest phrase first
  fuzzy       near-miss match, used because speech recognition drops or adds a letter often
              enough that exact matching alone throws away words the vocabulary has

Usage:
  python3 ml/text_to_gloss.py "أريد تحليل دم"
  python3 ml/text_to_gloss.py --json "أريد تحليل دم"
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LABELS = os.path.join(ROOT, "models", "karsl502_labels.json")

_TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"

# Arabic letter folding. These are the pairs that actually differ between how a word is written
# in a dataset label and how a person types it.
_FOLD = {
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0649": "\u064A",  # ى -> ي
    "\u0626": "\u064A",  # ئ -> ي
    "\u0624": "\u0648",  # ؤ -> و
    "\u0629": "\u0647",  # ة -> ه
}

_DIGIT_WORDS = {
    "صفر": "0", "واحد": "1", "اثنان": "2", "اثنين": "2", "ثلاثة": "3",
    "اربعة": "4", "خمسة": "5", "ستة": "6", "سبعة": "7", "ثمانية": "8",
    "تسعة": "9", "عشرة": "10",
}

_PREFIXES = "وبلكف"


def normalize(text: str) -> str:
    """Fold Arabic to a comparable form: no diacritics, no tatweel, folded letters."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = "".join(_FOLD.get(ch, ch) for ch in text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_article(word: str) -> str:
    return word[2:] if word.startswith("ال") and len(word) > 3 else word


class Glosser:
    """Longest-phrase dictionary matcher over the model's sign vocabulary."""

    def __init__(self, labels_path: str = DEFAULT_LABELS, max_phrase: int = 4,
                 fuzzy_cutoff: float = 0.85):
        with open(labels_path, encoding="utf-8") as fh:
            data = json.load(fh)
        words = data["AR_WORDS"]
        self.sign_ids = list(range(1, len(words) + 1))
        self.labels: dict[int, str] = {}
        self.index: dict[str, int] = {}
        for sign_id, label in zip(self.sign_ids, words):
            self.labels[sign_id] = str(label)
            # "معمل التحاليل / مختبر" -> index each alternative, split before normalising
            for alt in re.split(r"\s*/\s*", str(label)):
                norm = normalize(alt)
                if norm:
                    self.index.setdefault(norm, sign_id)
        self.max_phrase = max_phrase
        self.fuzzy_cutoff = fuzzy_cutoff
        self.keys = list(self.index)

    def _exact(self, phrase: str) -> int | None:
        if phrase in self.index:
            return self.index[phrase]
        candidates = []
        bare = _strip_article(phrase)
        if bare != phrase:
            candidates.append(bare)
        # Arabic attaches و ب ل ك ف to the front of a word; try the bare stem when it is a sign
        if len(phrase) > 3 and phrase[0] in _PREFIXES:
            stem = phrase[1:]
            candidates.extend([stem, _strip_article(stem)])
        for cand in candidates:
            if cand in self.index:
                return self.index[cand]
        if phrase in _DIGIT_WORDS:
            digits = _DIGIT_WORDS[phrase]
            if digits in self.index:
                return self.index[digits]
        return None

    def _fuzzy(self, phrase: str) -> tuple[int, float] | None:
        """Near-miss match. Kept at a high cutoff and reported with its score, because a
        confident wrong sign is worse than an honest unknown."""
        if self.fuzzy_cutoff <= 0 or len(phrase) < 3:
            return None
        hits = difflib.get_close_matches(phrase, self.keys, n=1, cutoff=self.fuzzy_cutoff)
        if not hits:
            return None
        score = round(difflib.SequenceMatcher(None, phrase, hits[0]).ratio(), 3)
        return self.index[hits[0]], score

    def gloss(self, text: str) -> dict:
        tokens = normalize(text).split()
        out: list[dict] = []
        i = 0
        while i < len(tokens):
            matched = False
            for span in range(min(self.max_phrase, len(tokens) - i), 0, -1):
                phrase = " ".join(tokens[i:i + span])
                sign_id = self._exact(phrase)
                if sign_id is not None:
                    out.append({"text": phrase, "sign_id": sign_id,
                                "label": self.labels[sign_id], "method": "dictionary"})
                    i += span
                    matched = True
                    break
                fuzzy = self._fuzzy(phrase)
                if fuzzy is not None:
                    sign_id, score = fuzzy
                    out.append({"text": phrase, "sign_id": sign_id,
                                "label": self.labels[sign_id], "method": "fuzzy",
                                "score": score})
                    i += span
                    matched = True
                    break
            if not matched:
                out.append({"text": tokens[i], "sign_id": None, "label": None,
                            "method": "unknown"})
                i += 1
        matched_n = sum(1 for g in out if g["sign_id"] is not None)
        return {
            "input": text,
            "normalized": " ".join(tokens),
            "glosses": out,
            "matched": matched_n,
            "total": len(out),
            "coverage": round(matched_n / len(out), 3) if out else 0.0,
            "unknown": [g["text"] for g in out if g["sign_id"] is None],
            "vocabulary": len(self.sign_ids),
            "note": ("Dictionary glossing over the 502-sign recognition vocabulary, with a "
                     "labelled fuzzy fallback for near misses. Unknown words are returned as "
                     "unknown, not dropped. Not a translation model."),
        }


def main():
    ap = argparse.ArgumentParser(description="Arabic text to sign gloss ids")
    ap.add_argument("text", help="Arabic sentence")
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--fuzzy-cutoff", type=float, default=0.85)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    result = Glosser(args.labels, fuzzy_cutoff=args.fuzzy_cutoff).gloss(args.text)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for g in result["glosses"]:
            tag = f"sign {g['sign_id']}" if g["sign_id"] else "unknown"
            if g.get("method") == "fuzzy":
                tag += f" (fuzzy {g['score']})"
            print(f"{g['text']:<24} {tag}")
        print(f"coverage {result['coverage']:.0%} ({result['matched']}/{result['total']})")


if __name__ == "__main__":
    main()
