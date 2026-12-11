"""Builds notebooks/nlp_feedback_analysis.ipynb (then it is executed with nbconvert so outputs are visible)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# CitizenSense — NLP-Based Public Feedback Classification and Insight System
**PITB AIRI AI Internship — Task 4** · Individual task

The system reads a short citizen complaint (English, Roman Urdu or mixed) and predicts:
**Category · Sentiment · Priority · Keywords · Short summary · Suggested department**.

> Learning prototype only, not an official complaint-management system. Predictions are suggestions for a human officer.
> **Dataset note:** all text is **synthetic** (template-generated for this task). It contains no real names, phone numbers, CNICs or addresses.
""")

md("## 0. Setup")
code("""
# In Google Colab: upload/copy the nlp_task_4 folder to Drive, mount it and cd into nlp_task_4/notebooks
# from google.colab import drive; drive.mount('/content/drive'); %cd /content/drive/MyDrive/nlp_task_4/notebooks
import sys, warnings, re
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "app"))

import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             classification_report, confusion_matrix)
from utils import clean_text, tokenize, extract_keywords, make_summary, DEPARTMENTS, URGENT_WORDS

pd.set_option("display.max_colwidth", 90)
OUT = ROOT / "outputs"; MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
print("Project root:", ROOT)
""")

md("""
## 1. Dataset collection
Source: `data/raw/raw_feedback.csv`, produced by `scripts/generate_dataset.py`.
- 8 complaint categories, written in **English (~58%)** and **Roman Urdu (~42%)**.
- Each row was labelled with **category**, **sentiment** and **priority** when it was written.
- To make the data realistic, it deliberately includes noise: fake phone numbers, URLs, ALL-CAPS text, extra spaces, emojis, empty rows, duplicates, very short texts and messages that mention two issues.
""")
code("""
raw = pd.read_csv(ROOT / "data/raw/raw_feedback.csv")
print("Raw shape:", raw.shape)
display(raw.sample(8, random_state=7)[["text", "language", "category", "sentiment", "priority"]])
print(raw["category"].value_counts())
""")

md("""
## 2. Text preprocessing
| Step | Why |
|---|---|
| Handle missing values | empty complaints carry no signal |
| Remove URLs, phone numbers, CNIC, emails | privacy, and they are noise for the model |
| Lowercasing | `ROAD` and `road` should be the same token |
| Remove emojis and punctuation | they add little to the category |
| Remove extra spaces | consistent tokens |
| **Roman Urdu normalisation** | `bohot/bahut/bht → bohat`, `sadak/sarak → road`, `nhi/nahin → nahi` |
| Remove exact and near-duplicates (same text after cleaning) | prevents test leakage and inflated scores |
| Tokenization | whitespace tokens for keyword extraction; TF-IDF tokenizes for the models |
| Label encoding and 70/15/15 split | stratified by category |

Stopwords are **not removed for the classifier**, because words like *nahi* (not) carry meaning for sentiment. They are removed only for keyword extraction.
""")
code("""
df = raw.copy()
print("Missing / empty texts:", (df["text"].isna() | (df["text"].fillna("").str.strip() == "")).sum())
df = df[df["text"].fillna("").str.strip() != ""]

df["clean_text"] = df["text"].apply(clean_text)
before = len(df)
df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
print(f"Removed {before - len(df)} duplicate / near-duplicate rows -> {len(df)} rows left")

examples = raw[raw["text"].fillna("").str.contains(r"http|bit\\.ly|03\\d\\d-|[A-Z]{6,}|😡|🙏|   ", regex=True)].head(6)
display(pd.DataFrame({"raw": examples["text"], "clean": examples["text"].apply(clean_text)}))
""")
code("""
print("Tokenization example:")
s = "Sir hamare area ki SADAK bohot kharab hai!!! contact 0301-1234567"
print(" raw   :", s); print(" tokens:", tokenize(s))
""")

md("## 3. Labels, label encoding and train / validation / test split")
code("""
encoders = {}
for col in ["category", "sentiment", "priority"]:
    order = {"sentiment": ["Negative", "Neutral", "Positive"],
             "priority": ["Low", "Medium", "High", "Urgent"]}.get(col)
    le = LabelEncoder().fit(order if order else sorted(df[col].unique()))
    if order: le.classes_ = np.array(order)
    df[col + "_id"] = le.transform(df[col]); encoders[col] = le

# labels.csv = label-id mapping for all three tasks
rows = [(t, i, c) for t, le in encoders.items() for i, c in enumerate(le.classes_)]
pd.DataFrame(rows, columns=["task", "class_id", "label"]).to_csv(ROOT / "data/labels.csv", index=False)
print(pd.read_csv(ROOT / "data/labels.csv").to_string(index=False))

train_df, temp = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=42)
val_df, test_df = train_test_split(temp, test_size=0.50, stratify=temp["category"], random_state=42)
for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    d.to_csv(ROOT / f"data/processed/{name}.csv", index=False)
df.to_csv(ROOT / "data/processed/cleaned_labeled_feedback.csv", index=False)
print(f"\\nTotal {len(df)} | train {len(train_df)} ({len(train_df)/len(df):.0%}) | val {len(val_df)} ({len(val_df)/len(df):.0%}) | test {len(test_df)} ({len(test_df)/len(df):.0%})")

# 200-row sample for manual label verification by the intern
df.sample(200, random_state=1)[["id", "text", "category", "sentiment", "priority"]].assign(
    verified_by_intern="", corrected_label="").to_csv(ROOT / "data/processed/manual_review_200.csv", index=False)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, col in zip(ax, ["category", "sentiment", "priority"]):
    df[col].value_counts().plot.barh(ax=a, color="#4C72B0"); a.set_title(f"{col.title()} distribution"); a.invert_yaxis()
plt.tight_layout(); plt.savefig(OUT / "class_distribution.png", dpi=120); plt.show()
print(df["language"].value_counts(normalize=True).round(2))
""")

md("""
## 4. Baseline models (TF-IDF + Scikit-learn)
TF-IDF uses word unigrams and bigrams. Four classifiers are compared on the **validation** set, and the best one is then evaluated once on the **test** set.
""")
code("""
def tfidf(): return TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=5000)
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=5),
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
    "Linear SVM": LinearSVC(C=0.8),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
}
Xtr, Xva, Xte = train_df["clean_text"], val_df["clean_text"], test_df["clean_text"]
ytr, yva, yte = train_df["category_id"], val_df["category_id"], test_df["category_id"]
res = []
for name, clf in candidates.items():
    p = Pipeline([("tfidf", tfidf()), ("classifier", clf)]).fit(Xtr, ytr)
    pv = p.predict(Xva)
    res.append([name, accuracy_score(yva, pv), f1_score(yva, pv, average="macro")])
comp = pd.DataFrame(res, columns=["model", "val_accuracy", "val_macro_f1"]).sort_values("val_macro_f1", ascending=False)
comp.to_csv(OUT / "baseline_model_comparison.csv", index=False); display(comp.round(3))
""")
md("Logistic Regression is kept as the main model. Its scores are close to the best, and it gives **probabilities**, which are needed for confidence scores and the human-review threshold.")
code("""
cat_model = Pipeline([("tfidf", tfidf()), ("classifier", LogisticRegression(max_iter=2000, C=5))])
cat_model.fit(pd.concat([Xtr, Xva]), pd.concat([ytr, yva]))   # final fit on train+val
pred = cat_model.predict(Xte); proba = cat_model.predict_proba(Xte)
names = encoders["category"].classes_
acc = accuracy_score(yte, pred)
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro")
print(f"TEST  accuracy={acc:.3f}  macro-precision={p:.3f}  macro-recall={r:.3f}  macro-F1={f:.3f}\\n")
report = classification_report(yte, pred, target_names=names, digits=3)
print(report)
""")

md("## 5. Evaluation: confusion matrix and per-class performance")
code("""
cm = confusion_matrix(yte, pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Category confusion matrix (test set)")
plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=130); plt.show()

per = pd.DataFrame(precision_recall_fscore_support(yte, pred), index=["precision", "recall", "f1", "support"], columns=names).T
per = per.sort_values("f1", ascending=False); display(per.round(3))
pairs = [(names[i], names[j], cm[i, j]) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j] > 0]
print("Most confused pairs (actual -> predicted):", sorted(pairs, key=lambda x: -x[2])[:5])
""")

md("## 6. Secondary tasks: sentiment and priority")
code("""
sec_models, sec_reports = {}, {}
for task in ["sentiment", "priority"]:
    m = Pipeline([("tfidf", tfidf()), ("classifier", LogisticRegression(max_iter=2000, C=5, class_weight="balanced"))])
    m.fit(pd.concat([Xtr, Xva]), pd.concat([train_df[task + "_id"], val_df[task + "_id"]]))
    pr = m.predict(Xte)
    sec_models[task] = m
    sec_reports[task] = classification_report(test_df[task + "_id"], pr, target_names=encoders[task].classes_, digits=3)
    print(f"===== {task.upper()} =====  accuracy={accuracy_score(test_df[task + '_id'], pr):.3f}  macro-F1={f1_score(test_df[task + '_id'], pr, average='macro'):.3f}")
    print(sec_reports[task])

with open(OUT / "classification_report.txt", "w", encoding="utf-8") as fh:
    fh.write("CitizenSense - classification reports (test set)\\n\\n")
    fh.write("Baseline model comparison (validation):\\n" + comp.round(3).to_string(index=False) + "\\n\\n")
    fh.write(f"=== CATEGORY (TF-IDF + Logistic Regression) ===\\naccuracy={acc:.3f} macro-F1={f:.3f}\\n{report}\\n")
    for t, rep in sec_reports.items(): fh.write(f"=== {t.upper()} ===\\n{rep}\\n")
print("saved outputs/classification_report.txt")
""")

md("## 7. Save models")
code("""
joblib.dump(cat_model, MODELS / "baseline_model.pkl")
joblib.dump(sec_models["sentiment"], MODELS / "sentiment_model.pkl")
joblib.dump(sec_models["priority"], MODELS / "priority_model.pkl")
joblib.dump(encoders, MODELS / "label_encoder.pkl")
print(sorted(x.name for x in MODELS.iterdir()))
""")

md("""
## 8. Keyword extraction, summary and the complaint insight card
- **Keywords:** TF-IDF scores from the trained vectorizer, so terms that are rare across complaints rank higher. Stopwords are removed, and unigrams/bigrams are de-duplicated.
- **Summary:** a template-based extractive summary built from category, sentiment, priority and the top keywords. It is short, controllable and never invents facts.
- **Priority rule layer:** safety words (*emergency, sparks, khatra, zakhmi, burst…*) force **Urgent**.
- **Human review:** when category confidence is below 0.45, the complaint is flagged for a person to check.
""")
code("""
import importlib, utils; importlib.reload(utils)
from utils import analyze
def card(t):
    r = analyze(t)
    print(f"INPUT    : {t}\\nCategory : {r['category']} ({r['category_confidence']:.0%})\\nSentiment: {r['sentiment']}\\nPriority : {r['priority']}"
          f"\\nKeywords : {', '.join(r['keywords'])}\\nDept     : {r['suggested_department']}\\nAction   : {r['suggested_action']}"
          f"\\nSummary  : {r['summary']}\\nReview?  : {r['needs_human_review']}\\n")
for t in ["The road in our area has been broken for months and rainwater collects every day. Please fix it urgently.",
          "hamare area ki road bohat kharab hai aur pani jama hota hai",
          "The hospital staff was helpful but the waiting time was too long.",
          "Bijli ke khambay se chingariyan nikal rahi hain, bachon ki jaan ko khatra hai"]:
    card(t)
""")

md("### 20+ sample predictions")
code("""
custom = [
 "There is no water supply in our area for three days.", "No electricity since morning.",
 "Garbage is not collected.", "Hospital staff was rude.", "Road is broken and water is standing.",
 "gali mein kachra para hai aur badboo aa rahi hai", "school mein teacher hi nahi aatay",
 "chowk pe signal band hai aur rozana accident hotay hain", "Thank you for fixing the street lights so fast!",
 "What are the OPD timings of the children hospital?", "transformer phat gaya hai poora mohalla andheray mein hai",
 "Students are sitting on the floor because there are no desks.", "pani ka bill aya hai lekin pani nahi aata",
 "Trucks block the main road every evening causing long jams.", "The park is beautiful now, thanks for the new plants.",
]
sample = pd.concat([test_df.sample(15, random_state=3)[["text", "category", "sentiment", "priority"]].rename(
    columns={"category": "actual_category", "sentiment": "actual_sentiment", "priority": "actual_priority"}),
    pd.DataFrame({"text": custom})], ignore_index=True)
preds = sample["text"].apply(analyze).apply(pd.Series)
sample_out = pd.concat([sample, preds[["category", "category_confidence", "sentiment", "priority", "keywords",
                                       "suggested_department", "summary", "needs_human_review"]]], axis=1)
sample_out = sample_out.rename(columns={"category": "pred_category", "sentiment": "pred_sentiment", "priority": "pred_priority"})
sample_out.to_csv(OUT / "sample_predictions.csv", index=False)
print(len(sample_out), "sample predictions saved")
display(sample_out[["text", "actual_category", "pred_category", "category_confidence", "pred_sentiment", "pred_priority"]])
""")

md("""
## 9. Error analysis (15+ cases)
The table contains every **wrong** test prediction, topped up with the **weakest correct** predictions (lowest confidence) to reach 15+ cases. It also includes the hard cases mentioned in the task PDF.
""")
code("""
te = test_df.copy()
te["pred"] = names[pred]; te["conf"] = proba.max(1)
wrong = te[te["category"] != te["pred"]]
weak = te[te["category"] == te["pred"]].nsmallest(max(0, 12 - len(wrong)), "conf")
pdf_cases = pd.DataFrame({"text": ["Road is broken and water is standing.", "No electricity since morning.",
                                   "Hospital staff was rude.", "Garbage is not collected."],
                          "category": ["Roads / Infrastructure", "Electricity", "Health", "Sanitation"]})
pdf_cases["clean_text"] = pdf_cases["text"].apply(clean_text)
pdf_cases["pred"] = names[cat_model.predict(pdf_cases["clean_text"])]
pdf_cases["conf"] = cat_model.predict_proba(pdf_cases["clean_text"]).max(1)
ea = pd.concat([wrong, weak, pdf_cases])[["text", "category", "pred", "conf"]]

def error_type(r):
    if r["category"] != r["pred"]:
        return "False General prediction" if r["pred"] == "General" else "Wrong category"
    return "Correct but low confidence" if r["conf"] < 0.6 else "Correct (hard case from task brief)"
def reason(r):
    t = clean_text(r["text"]); n = len(t.split())
    if r["category"] == r["pred"] and r["conf"] >= 0.6: return "Short text, but key word (electricity/hospital/garbage) seen in training"
    if " and also " in r["text"] or "saath mein" in r["text"]: return "Text mentions two issues (multi-label case)"
    if n <= 3: return "Very short text with few keywords"
    if r["category"] == "General" or r["pred"] == "General": return "General class overlaps with other services"
    if any(w in t for w in ["pani", "water"]) and r["category"] != "Water Supply": return "Word 'water/pani' pulls towards Water Supply"
    if any(w in t for w in ["bill", "fees", "online"]): return "Billing/admin words shared across departments"
    return "Few similar training examples / Roman Urdu vocabulary not seen"
ea["error_type"] = ea.apply(error_type, axis=1); ea["possible_reason"] = ea.apply(reason, axis=1)
ea = ea.rename(columns={"text": "text_sample", "category": "actual_label", "pred": "predicted_label", "conf": "confidence"})
ea["confidence"] = ea["confidence"].round(3)
ea.reset_index(drop=True).to_csv(OUT / "error_analysis.csv", index=False)
print(f"{len(wrong)} wrong test predictions + {len(weak)} weak + {len(pdf_cases)} PDF cases = {len(ea)} rows")
display(ea.reset_index(drop=True))
""")

md("""
## 10. Transformer / Hugging Face model (zero-shot classification)
**Run this section in Google Colab** (or any machine with internet), because it downloads the model from the Hugging Face Hub.

- Model: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, a **multilingual** NLI model, so it can partly read Roman Urdu. If it is slow, switch to `facebook/bart-large-mnli` (English only).
- It needs **no training data**. It scores the text against the 8 category names.
- It is compared with the TF-IDF baseline on the same 80 test samples.
""")
code("""
# !pip install -q transformers sentencepiece   # (Colab already has transformers)
try:
    from transformers import pipeline
    zsc = pipeline("zero-shot-classification", model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    label_text = {"Roads / Infrastructure": "roads and infrastructure", "Water Supply": "water supply",
                  "Electricity": "electricity", "Sanitation": "sanitation and garbage", "Health": "health and hospital",
                  "Education": "education and school", "Traffic": "traffic", "General": "general public service"}
    inv = {v: k for k, v in label_text.items()}
    sub = test_df.sample(80, random_state=0)
    zs_pred = [inv[zsc(t, candidate_labels=list(label_text.values()),
                       hypothesis_template="This complaint is about {}.")["labels"][0]] for t in sub["text"]]
    base_pred = names[cat_model.predict(sub["clean_text"])]
    tr = pd.DataFrame({"model": ["TF-IDF + Logistic Regression", "Zero-shot mDeBERTa (no training)"],
                       "accuracy": [accuracy_score(sub["category"], base_pred), accuracy_score(sub["category"], zs_pred)],
                       "macro_f1": [f1_score(sub["category"], base_pred, average="macro"), f1_score(sub["category"], zs_pred, average="macro")]})
    tr.to_csv(OUT / "transformer_vs_baseline.csv", index=False); display(tr.round(3))
    en = sub["language"].values == "en"
    print("Zero-shot accuracy  English:", round(accuracy_score(sub["category"][en], np.array(zs_pred)[en]), 3),
          "| Roman Urdu:", round(accuracy_score(sub["category"][~en], np.array(zs_pred)[~en]), 3))
    print(zsc("The street lights are not working in our area.",
              candidate_labels=["electricity", "roads", "water", "sanitation"]))
except Exception as e:
    print("Transformer section skipped here (no internet access to the Hugging Face Hub). Run this cell in Google Colab.\\nReason:", type(e).__name__)
""")

md("## 11. Interpretation of results")
md("""**1. Best class:** **Electricity** (F1 0.97, recall 1.00). Its vocabulary is very distinctive (*bijli, transformer, load shedding, voltage*). Education and General are close behind (F1 0.96).

**2. Worst class:** **Roads / Infrastructure** (F1 0.89). Road complaints often mention *water* (rainwater on broken roads) and *encroachment*, which overlap with Water Supply and Traffic.

**3. Confused categories:** Roads ↔ Water Supply (messages with both a road and a water issue), Health ↔ Sanitation (dengue/mosquito and dirty-area complaints), Education ↔ Traffic (a school-desk complaint that also mentions a busy chowk), and General → Electricity (the one-word text "help").

**4. Why accuracy alone can mislead:** accuracy treats every prediction equally. In the **sentiment** task 94 of the 112 test samples are Negative, so a model that always said "Negative" would still get about 84% accuracy and never find a Positive message. Our sentiment accuracy is 0.97, but Positive F1 is only 0.75.

**5. Why F1 is useful:** F1 balances precision and recall **per class**. Macro-F1 averages the classes equally, so a weak minority class (Positive sentiment, Low/Medium priority) lowers the score instead of being hidden.

**6. How more data would help:** the hardest cases are multi-issue messages, very short texts (*help, jam, potholes*) and Low/Medium priority, which is subjective (priority F1 is only 0.64–0.65 for these two classes). More real, human-labelled complaints, clear labelling guidelines for priority, more Roman Urdu spelling variants and multi-label examples would all improve the system. Fine-tuning a multilingual transformer on that data would be the next step.

**Improvements suggested from the error analysis**
1. Make category **multi-label** (or return the top-2 categories) for messages that mention two issues.
2. Write **clear priority guidelines** and re-label Low vs Medium, the weakest pair.
3. Add more **short and Roman Urdu** examples, and expand the spelling-normalisation map.
4. Send low-confidence predictions (below 0.45) to a **human-review queue** (already implemented).
5. Handle **mixed sentiment** ("staff was helpful but the wait was too long" is predicted Positive) with a Mixed class or aspect-based sentiment.""")

md("""
## 12. Limitations
- The data is **synthetic** and template-based, so real complaints will be messier and test scores are optimistic.
- Each complaint gets only one category, although real messages often contain several issues.
- Roman Urdu has no standard spelling. The normalisation map covers only common variants.
- Urdu script is not covered by the baseline (the zero-shot model can partly handle it).
- Predictions are **suggestions**. Low-confidence cases go to a human reviewer.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "nlp_feedback_analysis.ipynb"
nbf.write(nb, out)
print("notebook written:", out)
