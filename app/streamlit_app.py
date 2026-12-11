"""CitizenSense Streamlit demo.  Run from the project root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import streamlit as st
from utils import analyze

st.set_page_config(page_title="CitizenSense", page_icon="📝", layout="wide")
st.title("CitizenSense")
st.caption("NLP-based public feedback classification and insight system · English + Roman Urdu · learning prototype")

tab1, tab2 = st.tabs(["Single complaint", "Batch CSV upload"])

EXAMPLES = [
    "The road in our area has been broken for months and rainwater collects every day. Please fix it urgently.",
    "hamare area ki road bohat kharab hai aur pani jama hota hai",
    "Bijli ke khambay se chingariyan nikal rahi hain, bachon ki jaan ko khatra hai",
    "The hospital staff was helpful but the waiting time was too long.",
    "Thank you for fixing the street lights so fast!",
]

with tab1:
    ex = st.selectbox("Try an example (or type your own below)", [""] + EXAMPLES)
    text = st.text_area("Enter feedback text", value=ex, height=120)
    if st.button("Predict", type="primary") and text.strip():
        r = analyze(text)
        c1, c2, c3 = st.columns(3)
        c1.metric("Category", r["category"], f"{r['category_confidence']:.0%} confidence", delta_color="off")
        c2.metric("Sentiment", r["sentiment"], f"{r['sentiment_confidence']:.0%} confidence", delta_color="off")
        c3.metric("Priority", r["priority"])
        st.markdown(f"**Keywords:** {', '.join(f'`{k}`' for k in r['keywords'])}")
        st.markdown(f"**Summary:** {r['summary']}")
        st.markdown(f"**Suggested department:** {r['suggested_department']}")
        st.markdown(f"**Suggested action:** {r['suggested_action']}")
        if r["needs_human_review"]:
            st.warning("Low confidence. This complaint should be checked by a human reviewer.")
        else:
            st.success("Confidence is above the review threshold.")
        with st.expander("Cleaned text sent to the model"):
            st.code(r["clean_text"])

with tab2:
    st.write("Upload a CSV with a **text** column.")
    f = st.file_uploader("CSV file", type="csv")
    if f is not None:
        df = pd.read_csv(f)
        if "text" not in df.columns:
            st.error("The CSV needs a column named 'text'.")
        else:
            res = df["text"].astype(str).apply(analyze).apply(pd.Series)
            out = pd.concat([df[["text"]], res[["category", "category_confidence", "sentiment", "priority",
                                                  "suggested_department", "summary", "needs_human_review"]]], axis=1)
            a, b = st.columns(2)
            a.bar_chart(out["category"].value_counts())
            b.bar_chart(out["priority"].value_counts())
            st.dataframe(out, use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False), "citizensense_results.csv")

st.divider()
st.caption("Predictions are suggestions, not final decisions. The training data is synthetic.")
