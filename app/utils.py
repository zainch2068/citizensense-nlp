"""Shared helpers for CitizenSense: cleaning, keywords, summary, routing and the insight card."""
import re
import string
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# ------------------------------------------------------------------ cleaning
URL_RE = re.compile(r"(https?://\S+|www\.\S+|bit\.ly/\S+)")
PHONE_RE = re.compile(r"(\+?92[\s-]?|0)3\d{2}[\s-]?\d{7}")
CNIC_RE = re.compile(r"\b\d{5}-?\d{7}-?\d\b")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]+")

# Roman Urdu spelling normalisation (same word, many spellings)
ROMAN_URDU_MAP = {
    "bohot": "bohat", "bahut": "bohat", "bht": "bohat", "boht": "bohat",
    "nai": "nahi", "nhi": "nahi", "nahin": "nahi",
    "pani": "pani", "paani": "pani",
    "bijlee": "bijli", "bijly": "bijli",
    "sarak": "road", "sadak": "road", "sarrak": "road",
    "kachra": "kachra", "kachrah": "kachra", "koora": "kachra",
    "theek": "theek", "thik": "theek", "tik": "theek",
    "hy": "hai", "hae": "hai",
    "khrab": "kharab", "kharaab": "kharab",
}

STOPWORDS = set("""
a an the is are was were be been am i we our us you your it its this that there their they them of in on at to for
from by with and or but so if as not no do does did has have had will would can could should please kindly sir dear
respected officer hello note want report also since very too much many every day days today yesterday now
hai hain ka ki ke ko se mein main pe par aur bhi ye yeh woh wo hamare hamari hamara kar karein raha rahi rahe
hota hoti hotay gaya gayi gaye tha thi thay janab guzarish mohtaram shikayat ab sirf saath jaldi meharbani
""".split())


def clean_text(text: str) -> str:
    """Remove private info, URLs, emojis and extra punctuation/spaces; lowercase; normalise Roman Urdu."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = CNIC_RE.sub(" ", t)
    t = PHONE_RE.sub(" ", t)
    t = re.sub(r"\bcontact\b\s*$", " ", t.strip())
    t = re.sub(r"\bsee photo\b", " ", t)
    t = EMOJI_RE.sub(" ", t)
    t = t.translate(str.maketrans({c: " " for c in string.punctuation}))
    t = re.sub(r"\s+", " ", t).strip()
    t = " ".join(ROMAN_URDU_MAP.get(w, w) for w in t.split())
    return t


def tokenize(text: str):
    return clean_text(text).split()


# ------------------------------------------------------------------ insight helpers
DEPARTMENTS = {
    "Roads / Infrastructure": ("Municipal Corporation / Works Department", "Inspect and repair the damaged road or structure."),
    "Water Supply": ("WASA / Water Supply Department", "Check the pipeline and restore clean water supply."),
    "Electricity": ("Electric Supply Company (DISCO)", "Send a line team to inspect the fault and restore power."),
    "Sanitation": ("Waste Management Company / Sanitation", "Schedule garbage pickup and drain cleaning."),
    "Health": ("District Health Authority", "Review staffing, medicine stock and patient queue management."),
    "Education": ("District Education Authority", "Forward to school administration for teacher and facility review."),
    "Traffic": ("City Traffic Police", "Deploy wardens and check signal / parking enforcement."),
    "General": ("Citizen Facilitation Desk", "Respond to the citizen and route to the right office if needed."),
}

URGENT_WORDS = {"emergency", "danger", "dangerous", "khatra", "khatarnak", "fori", "immediately", "sparks",
                "chingariyan", "hanging", "latak", "burst", "phat", "hurt", "zakhmi", "fallen", "jaan", "dengue"}

SUMMARY_ISSUE = {
    "Roads / Infrastructure": "a damaged road or public structure", "Water Supply": "a water supply problem",
    "Electricity": "an electricity problem", "Sanitation": "a sanitation / garbage problem",
    "Health": "a health service issue", "Education": "a school / education issue",
    "Traffic": "a traffic problem", "General": "a general civic matter",
}


def extract_keywords(text: str, vectorizer=None, top_k: int = 5):
    """TF-IDF keywords (uses the trained vectorizer's IDF), falls back to frequency keywords."""
    clean = clean_text(text)
    if vectorizer is not None:
        vec = vectorizer.transform([clean])
        if vec.nnz:
            names = vectorizer.get_feature_names_out()
            idx = vec.indices[np.argsort(-vec.data)]
            out = []
            for i in idx:
                term = names[i]
                words = term.split()
                if any(w in STOPWORDS or len(w) < 3 for w in words):
                    continue
                if any(term in o or o in term for o in out):
                    continue
                out.append(term)
                if len(out) == top_k:
                    break
            if out:
                return out
    words = [w for w in clean.split() if w not in STOPWORDS and len(w) > 2]
    seen = []
    for w in words:
        if w not in seen:
            seen.append(w)
    return seen[:top_k]


def make_summary(category, sentiment, priority, keywords):
    kw = ", ".join(keywords[:3]) if keywords else "no clear keywords"
    if sentiment == "Positive":
        return f"Citizen gives positive feedback about {category} services ({kw})."
    if sentiment == "Neutral":
        return f"Citizen asks for information about {category} services ({kw})."
    urgency = {"Urgent": " and needs immediate action", "High": " and requests quick repair",
               "Medium": "", "Low": ""}[priority]
    return f"Citizen reports {SUMMARY_ISSUE[category]} ({kw}){urgency}."


# ------------------------------------------------------------------ model loading + analyse
_cache = {}


def load_models():
    if not _cache:
        _cache["category"] = joblib.load(MODELS / "baseline_model.pkl")
        _cache["sentiment"] = joblib.load(MODELS / "sentiment_model.pkl")
        _cache["priority"] = joblib.load(MODELS / "priority_model.pkl")
        _cache["encoders"] = joblib.load(MODELS / "label_encoder.pkl")
    return _cache


def _predict(pipe, encoder, text):
    proba = pipe.predict_proba([text])[0]
    i = int(np.argmax(proba))
    return encoder.inverse_transform([i])[0], float(proba[i])


def analyze(text: str, review_threshold: float = 0.45):
    m = load_models()
    enc = m["encoders"]
    clean = clean_text(text)
    category, c_conf = _predict(m["category"], enc["category"], clean)
    sentiment, s_conf = _predict(m["sentiment"], enc["sentiment"], clean)
    priority, p_conf = _predict(m["priority"], enc["priority"], clean)
    # rule layer: safety words always raise priority to Urgent
    if sentiment == "Negative" and URGENT_WORDS & set(clean.split()):
        priority = "Urgent"
    if sentiment == "Positive":
        priority = "Low"
    keywords = extract_keywords(text, m["category"].named_steps["tfidf"])
    dept, action = DEPARTMENTS[category]
    return {
        "category": category, "category_confidence": round(c_conf, 3),
        "sentiment": sentiment, "sentiment_confidence": round(s_conf, 3),
        "priority": priority, "priority_confidence": round(p_conf, 3),
        "keywords": keywords,
        "summary": make_summary(category, sentiment, priority, keywords),
        "suggested_department": dept,
        "suggested_action": action,
        "needs_human_review": c_conf < review_threshold,
        "clean_text": clean,
    }
