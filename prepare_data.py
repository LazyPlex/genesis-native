"""Prepare a provenance-recorded, document-separated UTF-8 corpus.
Input JSONL: {"text": "...", "source": "...", "license": "..."}.
Only explicitly approved licenses are accepted; metadata is not legal verification.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def prepare(source, output, approved, validation_fraction=0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    documents = {}
    duplicates = 0
    for line_number, line in enumerate(Path(source).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("text"), str) or not str(row.get("source", "")).strip() or row.get("license") not in approved:
            raise ValueError(f"Missing metadata or unapproved license at line {line_number}")
        text = row["text"].strip()
        if not text:
            continue
        key = digest(normalize(text))
        if key in documents:
            duplicates += 1
            continue
        documents[key] = {"text": text, "source": row["source"], "license": row["license"], "sha256": key}
    # Stable document order and deterministic assignment independent of input order.
    keys = sorted(documents)
    if len(keys) < 2:
        raise ValueError("At least two distinct documents required")
    cutoff = max(1, min(len(keys)-1, round(len(keys) * validation_fraction)))
    groups = {"validation": keys[:cutoff], "train": keys[cutoff:]}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"input_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                "duplicates_removed": duplicates, "splits": {}}
    for name, group in groups.items():
        text = "\n\n".join(documents[k]["text"] for k in group) + "\n"
        (out / (name + ".txt")).write_text(text, encoding="utf-8")
        manifest["splits"][name] = {"bytes": len(text.encode("utf-8")), "sha256": digest(text),
            "documents": [{k: v for k, v in documents[key].items() if k != "text"} for key in group]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--allow-license", action="append", required=True)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    a = p.parse_args()
    print(json.dumps(prepare(a.input, a.output, set(a.allow_license), a.validation_fraction), indent=2))
