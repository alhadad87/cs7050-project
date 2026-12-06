# llm/classify_llm.py - zero-shot and few-shot note classification with a local Llama (Ollama)
# Usage: python3 llm/classify_llm.py llama3.2
import os
import sys
import time
import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, ConfusionMatrixDisplay

MODEL = sys.argv[1] if len(sys.argv) > 1 else "llama3.2"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, LLM = os.path.join(ROOT, "results"), os.path.join(ROOT, "llm")
URL = "http://localhost:11434/api/chat"

LABELS = ["new_site", "no_barcode", "damaged_barcode", "unjustified"]
SYSTEM = """You classify a postal truck driver's note explaining why a barcode scan was skipped.
Reply with exactly one label and nothing else:
new_site - the stop is new and no barcode has been installed yet
no_barcode - the barcode label is missing at the site
damaged_barcode - a barcode exists but is torn, faded, wet or unreadable
unjustified - no real reason about the barcode (late, forgot, busy, skipped, blank)"""

train = pd.read_csv(f"{LLM}/train.csv", keep_default_na=False)
SHOTS = []
for lab in LABELS:                                   # 2 examples per class, from TRAIN only
    for note in train[train.note_category == lab].note.sample(2, random_state=1):
        SHOTS += [{"role": "user", "content": note}, {"role": "assistant", "content": lab}]

def classify(note, few_shot):
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        msgs += SHOTS
    msgs.append({"role": "user", "content": note or "(empty)"})
    r = requests.post(URL, json={"model": MODEL, "messages": msgs, "stream": False,
                                 "options": {"temperature": 0, "num_predict": 10}}, timeout=120)
    ans = r.json()["message"]["content"].strip().lower()
    return next((l for l in LABELS if l in ans), "unparsed")

sets = {"in-template test": pd.read_csv(f"{LLM}/test.csv", keep_default_na=False),
        "new phrasings (OOD)": pd.read_csv(f"{LLM}/ood_test.csv", keep_default_na=False)}
rows, preds = [], []
for few in (False, True):
    method = f"{MODEL} {'few-shot' if few else 'zero-shot'}"
    for name, s in sets.items():
        t0 = time.time()
        p = [classify(n, few) for n in s.note]
        secs = (time.time() - t0) / len(s)
        rows.append({"method": method, "test_set": name, "n": len(s),
                     "macro_f1": round(f1_score(s.note_category, p, average="macro", labels=LABELS), 3),
                     "accuracy": round(accuracy_score(s.note_category, p), 3),
                     "unparsed": p.count("unparsed"), "sec_per_note": round(secs, 3)})
        preds.append(s.assign(pred=p, method=method, test_set=name))
        print(rows[-1])

pd.concat(preds).to_csv(f"{RES}/llm_predictions_{MODEL.replace(':', '_')}.csv", index=False)
res_path = f"{RES}/llm_results.csv"
old = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
if len(old):
    old = old[~old.method.str.startswith(MODEL + " ")]
pd.concat([old, pd.DataFrame(rows)]).to_csv(res_path, index=False)

best = pd.concat(preds)
best = best[(best.method == f"{MODEL} few-shot") & (best.test_set == "in-template test")]
ConfusionMatrixDisplay.from_predictions(best.note_category, best.pred, labels=LABELS, xticks_rotation=30)
plt.title(f"{MODEL} few-shot, in-template test")
plt.tight_layout()
plt.savefig(f"{RES}/llm_confusion_{MODEL.replace(':', '_')}.png", dpi=150)

print("\n=== All results ===")
print(pd.read_csv(res_path).to_string(index=False))
