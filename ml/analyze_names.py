import json
import re
from collections import Counter, defaultdict

names = [n.strip() for n in open('/tmp/names.txt', encoding='utf-8') if n.strip()]
print('total names', len(names))
pats = Counter()
by_pat = defaultdict(list)
for n in names:
    word, _, fn = n.partition('/')
    stem = fn[:-4] if fn.endswith('.mp4') else fn
    if re.fullmatch(r'\d+-\d+', stem):
        p = 'A_signer-rep'
        sid = stem.split('-')[0]
    elif re.fullmatch(r'\d+', stem):
        p = 'B_signer'
        sid = stem
    elif re.fullmatch(r'[A-Za-z]+-\d+ \(\d+\)', stem):
        p = 'C_word-signer(rep)'
        sid = re.search(r'-(\d+) ', stem).group(1)
    elif re.fullmatch(r'[A-Za-z]+-\d+', stem):
        p = 'D_word-signer'
        sid = stem.rsplit('-', 1)[1]
    else:
        p = 'other'
        sid = None
    pats[p] += 1
    by_pat[p].append((word, stem, sid))

print('\npatterns:')
for p, c in pats.most_common():
    print(f'  {p}: {c}')
print('\nexamples of other:')
for w, s, _ in by_pat['other'][:12]:
    print('   ', w + '/' + s)

words = sorted({w for w, _, _ in by_pat['A_signer-rep'] + by_pat['C_word-signer(rep)']})
print('\nwords (A+C):', len(words))
print(words)

# signer coverage using A and C
cov = defaultdict(set)
for w, s, sid in by_pat['A_signer-rep'] + by_pat['C_word-signer(rep)']:
    if sid:
        cov[sid].add(w)
print('\ndistinct signer ids:', len(cov))
rows = sorted(cov.items(), key=lambda kv: -len(kv[1]))
print('top signers by word coverage:')
for sid, ws in rows[:15]:
    print(f'  signer {sid}: {len(ws)} words')
print('bottom:')
for sid, ws in rows[-8:]:
    print(f'  signer {sid}: {len(ws)} words')

full = [sid for sid, ws in cov.items() if len(ws) == len(words)]
print('\nsigners covering every word:', len(full), full[:40])
json.dump({'words': words, 'signers_full': full,
           'counts': {k: len(v) for k, v in cov.items()}},
          open('/downloads/asl20_index.json', 'w'), indent=1)
