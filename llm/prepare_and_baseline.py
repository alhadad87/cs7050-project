# llm/prepare_and_baseline.py - build note datasets and run the TF-IDF baseline
import os
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report

DB_URL = os.environ.get("SCAN_DW_URL", "postgresql+psycopg2://alhadad@localhost:5432/scan_dw")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, LLM = (os.path.join(ROOT, d) for d in ("data", "results", "llm"))
eng = create_engine(DB_URL)

# ---------- 1. Notes from the warehouse + their true category ----------
notes = pd.read_sql(text("SELECT scan_id, driver_note FROM dw.fact_postal_transit_lifecycle "
                         "WHERE is_physical = 0"), eng)
gt = pd.read_csv(f"{DATA}/gt_notes.csv", keep_default_na=False)
df = notes.merge(gt, on="scan_id")
df["note"] = df.driver_note.fillna("").str.strip().replace("", "(empty)")
print(f"{len(df):,} No MSP notes")

# ---------- 2. Deduplicate BEFORE splitting (prevents leakage) ----------
uniq = df.groupby("note").note_category.agg(lambda s: s.mode()[0]).reset_index()
print(f"{len(uniq):,} unique note texts")
train, test = train_test_split(uniq, test_size=0.3, stratify=uniq.note_category, random_state=42)
train.to_csv(f"{LLM}/train.csv", index=False)
test.to_csv(f"{LLM}/test.csv", index=False)

# ---------- 3. Out-of-template test set: phrasings the generator never used ----------
ood = pd.DataFrame([
    ("this is a brand new account, they havent got a tag up", "new_site"),
    ("stop was only added monday, no msp exists yet", "new_site"),
    ("fresh location on my route, nobody installed a barcode", "new_site"),
    ("first pickup ever at this business, nothing to scan", "new_site"),
    ("newly opened branch no scan point yet", "new_site"),
    ("location onboarding still in progress", "new_site"),
    ("there is no msp anywhere on the building", "no_barcode"),
    ("the barcode plate has been removed", "no_barcode"),
    ("scan point not present at this facility", "no_barcode"),
    ("nothing mounted where the label goes", "no_barcode"),
    ("somebody took the tag off the dock door", "no_barcode"),
    ("no tag to scan, wall is bare", "no_barcode"),
    ("code is scuffed so badly it wont register", "damaged_barcode"),
    ("sticker got soaked and the lines ran", "damaged_barcode"),
    ("barcode is there but unreadable", "damaged_barcode"),
    ("label snapped in half by a forklift", "damaged_barcode"),
    ("glare and scratches, reader fails every time", "damaged_barcode"),
    ("the printed code is smeared", "damaged_barcode"),
    ("didnt feel like walking back", "unjustified"),
    ("lunch break, skipped it", "unjustified"),
    ("line of trucks behind me so i moved on", "unjustified"),
    ("will do it tomorrow", "unjustified"),
    ("eh", "unjustified"),
    ("supervisor wasnt watching", "unjustified"),
], columns=["note", "note_category"])
ood.to_csv(f"{LLM}/ood_test.csv", index=False)

# ---------- 4. Baseline: TF-IDF character n-grams + logistic regression ----------
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
                      LogisticRegression(max_iter=1000))
model.fit(train.note, train.note_category)

rows = []
for name, s in [("in-template test", test), ("new phrasings (OOD)", ood)]:
    pred = model.predict(s.note)
    rows.append({"method": "TF-IDF + LogReg", "test_set": name, "n": len(s),
                 "macro_f1": round(f1_score(s.note_category, pred, average="macro"), 3),
                 "accuracy": round(accuracy_score(s.note_category, pred), 3)})
    print(f"\n=== Baseline on {name} ===")
    print(classification_report(s.note_category, pred, zero_division=0))
pd.DataFrame(rows).to_csv(f"{RES}/llm_results.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
