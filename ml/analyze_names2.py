import json
import re
from collections import Counter, defaultdict

names = [n.strip() for n in open('/tmp/names.txt', encoding='utf-8') if n.strip()]
words = ['baby', 'eat', 'father', 'finish', 'good', 'happy', 'hear', 'house', 'important',
         'love', 'mall', 'me', 'mosque', 'mother', 'normal', 'sad', 'stop', 'thanks',
         'thinking', 'worry']
wset = set(words)

cov = defaultdict(set)
reps = Counter()
other = []
for n in names:
    word, _, fn = n.partition('/')
    stem = fn[:-4] if fn.endswith('.mp4') else fn
    m = re.fullmatch(r'(.+)_([A-Za-z]+)_(\d+)', stem)
    if m and m.group(2).lower() in wset:
        who = m.group(1).strip()
        cov[who].add(m.group(2).lower())
        reps[who] += 1
    else:
        other.append(n)

print('files parsed as name_word_rep:', sum(reps.values()))
print('distinct volunteers:', len(cov))
print('unparsed:', len(other))
for o in other[:6]:
    print('   ', o)

full = sorted([w for w, s in cov.items() if len(s) == 20])
print('\nvolunteers with all 20 words:', len(full))
for w in full:
    print(f'  {w}: {reps[w]} clips')
print('\nnext best:')
for w, s in sorted(cov.items(), key=lambda kv: -len(kv[1]))[:12]:
    if w not in full:
        print(f'  {w}: {len(s)} words, {reps[w]} clips')
json.dump({'full': full, 'coverage': {k: sorted(v) for k, v in cov.items()}},
          open('/downloads/asl20_volunteers.json', 'w'), indent=1)
