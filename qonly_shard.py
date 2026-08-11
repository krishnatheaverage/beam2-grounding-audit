"""Sharded question-only runner: shard rows by index mod NSHARD."""
import csv, json, os, sys, urllib.request, glob
MODEL, SPLIT = "qwen2.5:7b", "test"
SHARD, NSHARD = int(sys.argv[1]), int(sys.argv[2])
DATA = os.path.join(os.path.dirname(__file__), "data")
OUT = os.path.join(os.path.dirname(__file__), f"qonly_qwen2.5-7b_{SPLIT}_s{SHARD}.jsonl")
done = set()
for f in glob.glob(os.path.join(os.path.dirname(__file__), f"qonly_qwen2.5-7b_{SPLIT}*.jsonl")):
    for line in open(f):
        try: done.add(json.loads(line)["key"])
        except Exception: pass
rows = list(csv.DictReader(open(os.path.join(DATA, f"{SPLIT}.csv"))))
mine = [r for i, r in enumerate(rows) if i % NSHARD == SHARD]
print(f"shard {SHARD}: {len(mine)} rows, {len(done)} done globally", flush=True)
def ask(prompt):
    req = urllib.request.Request("http://localhost:11434/api/generate",
        data=json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0, "num_predict": 4}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["response"]
letters = "ABCDE"
with open(OUT, "a") as out:
    for i, row in enumerate(mine):
        key = f"{row['video_id']}_{row['qid']}"
        if key in done: continue
        opts = [row[f"a{j}"] for j in range(5)]
        opt_text = "\n".join(f"{letters[j]}. {o}" for j, o in enumerate(opts))
        prompt = ("Answer this multiple-choice question about a video you cannot see. "
                  "Pick the most plausible option using only the question text. "
                  "Reply with a single letter.\n\n"
                  f"Question: {row['question']}?\n{opt_text}\n\nAnswer:")
        try: resp = ask(prompt).strip().upper()
        except Exception as e:
            print(f"ERR {key}: {e}", flush=True); continue
        choice = next((c for c in resp if c in letters), None)
        pred = letters.index(choice) if choice else 0
        correct = opts.index(row["answer"]) if row["answer"] in opts else -1
        out.write(json.dumps({"key": key, "pred": pred, "gt": correct,
                              "type": row["type"], "raw": resp[:10]}) + "\n")
        out.flush()
        if (i + 1) % 100 == 0: print(f"s{SHARD}: {i+1}/{len(mine)}", flush=True)
print(f"shard {SHARD} DONE", flush=True)
