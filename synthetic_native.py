"""Generate original deterministic arithmetic/logic instructions; no teacher model."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TEMPLATES={
    "add": ("What is {a} plus {b}?", "Calculate {a} + {b}."),
    "multiply": ("Multiply {a} by {b}.", "What is {a} times {b}?"),
    "compare": ("Which is larger: {a} or {b}?", "Return the greater of {a} and {b}."),
}
def build(max_value=50):
    if not 10<=max_value<=100: raise ValueError("max_value must be 10..100")
    result={s:[] for s in ("train","validation","test")}
    for a in range(1,max_value+1):
        for b in range(a+1,max_value+1):
            group=f"{a}:{b}"
            bucket=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10
            split="test" if bucket==0 else "validation" if bucket==1 else "train"
            for task, templates in TEMPLATES.items():
                answer=str({"add":a+b,"multiply":a*b,"compare":b}[task])
                for template in templates:
                    result[split].append(dict(prompt=template.format(a=a,b=b),answer=answer,task=task,
                        group_id=group,split=split,source="Genesis deterministic arithmetic generator",
                        license="original-project-material",generator_version=1))
    sets=[{r["group_id"] for r in rows} for rows in result.values()]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--max-value",type=int,default=50)
    a=p.parse_args()
    if not a.output.resolve().is_relative_to(ROOT/"data"): p.error("output must be under ignored data/")
    rows=build(a.max_value); a.output.mkdir(parents=True,exist_ok=False)
    manifest={}
    for split,items in rows.items():
        raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items).encode("utf-8")
        (a.output/f"{split}.jsonl").write_bytes(raw)
        manifest[split]={"rows":len(items),"sha256":hashlib.sha256(raw).hexdigest()}
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))
