"""Question-only (blind) answering baseline for NExT-GQA multiple choice.

No video, no frames: the model sees only the question and the 5 options.
Writes one JSON line per question so the run is resumable.
"""
import csv, json, os, sys, urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "val"
DATA = os.path.join(os.path.dirname(__file__), "data")
OUT = os.path.join(os.path.dirname(__file__), f"qonly_{MODEL.replace(':','-')}_{SPLIT}.jsonl")

done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        for line in f:
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass

rows = list(csv.DictReader(open(os.path.join(DATA, f"{SPLIT}.csv"))))
print(f"{len(rows)} questions, {len(done)} already done", flush=True)

def ask(prompt):
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 4},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["response"]

with open(OUT, "a") as out:
    for i, row in enumerate(rows):
        key = f"{row['video_id']}_{row['qid']}"
        if key in done:
            continue
        opts = [row[f"a{j}"] for j in range(5)]
        letters = "ABCDE"
        opt_text = "\n".join(f"{letters[j]}. {o}" for j, o in enumerate(opts))
        prompt = (
            "Answer this multiple-choice question about a video you cannot see. "
            "Pick the most plausible option using only the question text. "
            "Reply with a single letter.\n\n"
            f"Question: {row['question']}?\n{opt_text}\n\nAnswer:"
        )
        try:
            resp = ask(prompt).strip().upper()
        except Exception as e:
            print(f"ERR {key}: {e}", flush=True)
            continue
        choice = next((c for c in resp if c in letters), None)
        pred = letters.index(choice) if choice else 0
        correct = opts.index(row["answer"]) if row["answer"] in opts else -1
        out.write(json.dumps({"key": key, "pred": pred, "gt": correct,
                              "type": row["type"], "raw": resp[:10]}) + "\n")
        out.flush()
        if (i + 1) % 200 == 0:
            print(f"{i+1}/{len(rows)}", flush=True)
print("DONE", flush=True)
