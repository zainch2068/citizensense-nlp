# CitizenSense — NLP-Based Public Feedback Classification and Insight System

PITB AIRI AI Internship, Task 4 (individual). Learning prototype, **not** an official complaint system.

CitizenSense reads a short citizen complaint in **English or Roman Urdu** and returns:

```text
Category:  Roads / Infrastructure (80%)
Sentiment: Negative
Priority:  High
Keywords:  rainwater, broken, months, urgently
Department: Municipal Corporation / Works Department
Summary:   Citizen reports a damaged road or public structure (rainwater, broken, months) and requests quick repair.
```

## Results (test set, 112 samples)

| Task | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| Category (8 classes) | TF-IDF + Logistic Regression | 0.938 | 0.938 |
| Sentiment (3 classes) | TF-IDF + Logistic Regression | 0.973 | 0.900 |
| Priority (4 classes) | TF-IDF + Logistic Regression + safety rule | 0.777 | 0.787 |
| Category | Zero-shot mDeBERTa (Hugging Face, no training) | 0.500 | 0.449 |

## Dataset
- 911 raw rows → **743 after cleaning**. English 56%, Roman Urdu 44%.
- **Synthetic**: template-generated for this task (`scripts/generate_dataset.py`). No real personal data.
- Labels: 8 categories, 3 sentiments, 4 priority levels (`data/labels.csv`).
- 200-row manual review sample: `data/processed/manual_review_200.csv`.
- Split 70 / 15 / 15, stratified by category.

## Pipeline
1. Cleaning: remove empty rows, URLs, phone/CNIC/email, emojis and punctuation; lowercase; Roman Urdu spelling normalisation; duplicate removal.
2. Baselines: TF-IDF with Logistic Regression, Naive Bayes, Linear SVM and Random Forest, compared on validation.
3. Transformer: Hugging Face zero-shot classification (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`).
4. Insight: TF-IDF keywords, template summary, department routing, safety-word urgency rule, human-review flag when confidence < 0.45.
5. Evaluation: accuracy, precision, recall, F1, confusion matrix, per-class scores, 16-case error analysis.

## Project structure
```text
nlp_task_4/
├── data/  raw/raw_feedback.csv · processed/(cleaned, train, val, test, manual_review_200) · labels.csv
├── notebooks/nlp_feedback_analysis.ipynb
├── app/   demo.py (CLI) · streamlit_app.py · api.py (FastAPI) · utils.py
├── models/ baseline_model.pkl · sentiment_model.pkl · priority_model.pkl · label_encoder.pkl
├── outputs/ confusion_matrix.png · classification_report.txt · sample_predictions.csv · error_analysis.csv · ...
├── screenshots/ · report/final_report.pdf · scripts/ (dataset + notebook builders)
├── README.md · LINKEDIN_POST.md · requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
python app/demo.py                      # CLI
streamlit run app/streamlit_app.py      # Streamlit (single + batch CSV)
uvicorn app.api:app --reload            # FastAPI -> http://127.0.0.1:8000/docs  (POST /analyze-feedback)
```
Notebook: open `notebooks/nlp_feedback_analysis.ipynb` (run the transformer section in Google Colab).

## Limitations
Synthetic data (real complaints will be messier) · one category per message · Roman Urdu spelling varies · Urdu script not handled by the baseline · priority is subjective · predictions are suggestions only.
