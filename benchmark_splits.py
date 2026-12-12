"""Original synthetic copying benchmark with independent holdout axes."""
import json
from pathlib import Path

TRAIN_TEMPLATES = ('Copy: {}', 'Repeat: {}', 'Return {}')
HELD_TEMPLATE = 'Print the number {}'

def build():
    # Hold out complete numeric strings, not a single digit position.
    train_values = [str(i) for i in range(100) if i % 7 != 0]
    held_values = [str(i) for i in range(100) if i % 7 == 0]
    def rows(templates, values):
        return [{'prompt': t.format(v), 'answer': v} for t in templates for v in values]
    splits = {'train': rows(TRAIN_TEMPLATES, train_values),
              'unseen_value': rows(TRAIN_TEMPLATES, held_values),
              'unseen_template': rows((HELD_TEMPLATE,), train_values),
              'both': rows((HELD_TEMPLATE,), held_values),
              'unseen_length': rows(TRAIN_TEMPLATES, [str(i) for i in range(100, 120)])}
    seen = set()
    for name, examples in splits.items():
        prompts = {r['prompt'] for r in examples}
        if len(prompts) != len(examples) or seen & prompts:
            raise ValueError(f'Prompt contamination in {name}')
        seen.update(prompts)
    return splits

def evaluate_predictions(rows, predictions):
    if len(rows) != len(predictions) or not rows:
        raise ValueError('Expected one prediction per nonempty evaluation row')
    return {'correct': sum(r['answer'] == p for r,p in zip(rows,predictions)), 'total': len(rows)}

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in build().items():
        (out / (name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        print(name, len(rows))
