"""Score both corpus metrics on the same saved, index-aligned translations."""
import json
from pathlib import Path
from sacrebleu.metrics import BLEU, CHRF

root = Path(__file__).resolve().parent / 'evaluation'
path = root / 'test_full.json'
data = json.loads(path.read_text(encoding='utf8'))
rows = data.pop('predictions')
assert len(rows) == data['available_pairs'] == data['samples'] == 24742
assert all(r['index'] == i and r['reference'].strip() for i, r in enumerate(rows))
assert sum(not r['ended_with_eos'] for r in rows) == data['length_limit_count']
def score(records, metric):
    return metric.corpus_score([r['prediction'] for r in records],
                               [[r['reference'] for r in records]]).score


def repeated(text):
    words = text.split()
    return any(words[i:i+3] * 3 == words[i:i+9] for i in range(len(words)-8))


data['repeated_trigram_3x'] = sum(repeated(r['prediction']) for r in rows)
data['empty_predictions'] = sum(not r['prediction'].strip() for r in rows)
for name, metric in [('bleu', BLEU(tokenize='13a')), ('chrf2', CHRF())]:
    data[name] = score(rows, metric)
    data[name+'_signature'] = str(metric.get_signature())
report = json.dumps(data, indent=2)
print(report)
(root/'metrics_full.json').write_text(report, encoding='utf8')
