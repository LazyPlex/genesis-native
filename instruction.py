"""Response-only supervised training and exact-match evaluation, CPU prototype."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from genesis import Genesis, ByteTokenizer

def prefix(tok, prompt):
    return [tok.bos] + tok.encode('User: ' + prompt + '\nAssistant: ')

def example(tok, prompt, answer, context):
    p = prefix(tok, prompt)
    ids = p + tok.encode(answer) + [tok.eos]
    if len(ids) - 1 > context:
        raise ValueError('Example too long; increase context, do not truncate response')
    x = ids[:-1]
    y = [-100] * (len(p) - 1) + ids[len(p):]
    n = context - len(x)
    return x + [0]*n, y + [-100]*n

def load(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    if not rows or any(not isinstance(r.get('prompt'), str) or not isinstance(r.get('answer'), str) or not r['answer'] for r in rows):
        raise ValueError('Expected nonempty prompt/answer JSONL dataset')
    return rows

def tensorize(rows, tok, context):
    pairs = [example(tok,r['prompt'],r['answer'],context) for r in rows]
    return tuple(torch.tensor(z, dtype=torch.long) for z in zip(*pairs))

@torch.no_grad()
def score(model, data):
    model.eval()
    x,y=data
    total=0.0
    count=0
    for a,b in zip(x.split(32),y.split(32)):
        total += F.cross_entropy(model(a).flatten(0,1),b.flatten(),ignore_index=-100,reduction='sum').item()
        count += int((b != -100).sum())
    return total/count

@torch.no_grad()
def answer(model,tok,prompt,max_new=32):
    model.eval()
    ids=prefix(tok,prompt)
    result=[]
    for _ in range(min(max_new,model.config['context']-len(ids)+1)):
        t=int(model(torch.tensor([ids]))[0,-1].argmax())
        if t == tok.eos: break
        ids.append(t)
        result.append(t)
    return tok.decode(result)

def run(train_rows,val_rows,steps=200,seed=42):
    if steps < 1: raise ValueError('steps must be positive')
    if {r['prompt'].strip() for r in train_rows} & {r['prompt'].strip() for r in val_rows}:
        raise ValueError('Train/validation prompt overlap')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tok=ByteTokenizer()
    model=Genesis(context=64,width=48,heads=4,layers=2)
    training=tensorize(train_rows,tok,64)
    validation=tensorize(val_rows,tok,64)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    initial=score(model,validation)
    for _ in range(steps):
        model.train()
        ix=torch.randint(len(train_rows),(8,))
        x,y=(t[ix] for t in training)
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
    results=[dict(prompt=r['prompt'],expected=r['answer'],generated=answer(model,tok,r['prompt'])) for r in val_rows]
    return model,dict(parameters=sum(p.numel() for p in model.parameters()),steps=steps,seed=seed,initial_validation_loss=initial,final_validation_loss=score(model,validation),exact_match=sum(r['expected']==r['generated'] for r in results)/len(results),results=results)

def synthetic():
    rows=[dict(prompt=f'Copy: {i}',answer=str(i)) for i in range(100)]
    return rows[:90],rows[90:]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train'); p.add_argument('--validation')
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if bool(a.train)!=bool(a.validation): p.error('Provide both data paths or neither for synthetic test')
    training,validation=(load(a.train),load(a.validation)) if a.train else synthetic()
    model,metrics=run(training,validation,a.steps)
    root=Path(a.output); root.mkdir(parents=True,exist_ok=False)
    torch.save(dict(config=model.config,weights=model.state_dict(),tokenizer={'kind':'byte'}),root/'genesis.pt')
    (root/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))
