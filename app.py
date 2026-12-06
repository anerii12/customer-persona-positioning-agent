import os, json
from datetime import datetime
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()
st.set_page_config(page_title="Customer Persona & Positioning Agent", page_icon="👥", layout="wide")
st.title("👥 Customer Persona & Positioning Agent")
st.caption("Analyse customer feedback, discover behavioural themes, build personas and recommend positioning.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("OpenAI API key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
    model = st.selectbox("AI model", ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini"])
    st.caption("Feedback text is sent to OpenAI when you generate the persona report. Use anonymised data.")

sample = pd.DataFrame({
    "review": [
        "Love how lightweight this sunscreen feels. No white cast and works well under makeup.",
        "Great sun protection but the bottle is too small for the price.",
        "Finally a sunscreen that does not feel greasy in humid weather.",
        "My skin is sensitive and this caused irritation after two days.",
        "Easy to carry and reapply during office hours. Wish it came in a bigger size.",
        "Too expensive compared with pharmacy brands, although the texture is nice.",
        "The fragrance is strong and I would prefer a fragrance-free version.",
        "Absorbs quickly and leaves no white residue. Buying again.",
        "I need clearer ingredient information before trusting a new skincare brand.",
        "Good for daily use, but the packaging leaks in my bag.",
        "I like the matte finish, especially before going out.",
        "The product pilled under my foundation, so it did not work for me.",
        "The pump is convenient and keeps the product hygienic.",
        "I wish the brand explained how much sunscreen to apply.",
        "Works nicely in hot weather and does not leave my face sticky."
    ],
    "rating": [5,3,5,1,4,3,2,5,3,2,4,2,4,3,5],
    "source": ["website","marketplace","social","website","marketplace","marketplace","social","website","social","marketplace","website","social","website","social","marketplace"]
})
st.download_button("Download sample CSV", sample.to_csv(index=False).encode(), "sample_reviews.csv", "text/csv")

uploaded = st.file_uploader("Upload customer feedback CSV", type=["csv"])
if uploaded:
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()
    if df.empty:
        st.error("The CSV is empty.")
        st.stop()

    st.subheader("1. Configure your analysis")
    c1,c2,c3 = st.columns(3)
    with c1:
        text_col = st.selectbox("Review text column", df.columns.tolist())
    with c2:
        rating_col = st.selectbox("Rating column (optional)", ["None"] + df.columns.tolist())
    with c3:
        source_col = st.selectbox("Source column (optional)", ["None"] + df.columns.tolist())

    brand = st.text_input("Brand / product", placeholder="e.g. GlowUp daily sunscreen")
    category = st.text_input("Category and market", placeholder="e.g. Skincare, India")
    objective = st.selectbox("Business objective", ["Understand customer needs", "Improve product experience", "Refine brand positioning", "Find underserved segments", "Support a product launch"])
    k = st.slider("Number of exploratory segments", 2, 6, 3)
    if st.button("Analyse customer feedback", type="primary", use_container_width=True):
        work = df.copy()
        work["_review"] = work[text_col].fillna("").astype(str).str.strip()
        work = work[work["_review"].str.len() >= 8].copy()
        if len(work) < 6:
            st.error("Please provide at least 6 non-empty reviews.")
            st.stop()
        analyzer = SentimentIntensityAnalyzer()
        work["sentiment_score"] = work["_review"].apply(lambda x: analyzer.polarity_scores(x)["compound"])
        work["sentiment"] = work["sentiment_score"].apply(lambda x: "Positive" if x >= .05 else ("Negative" if x <= -.05 else "Neutral"))
        vectorizer = TfidfVectorizer(stop_words="english", max_features=1200, ngram_range=(1,2))
        X = vectorizer.fit_transform(work["_review"])
        clusters = min(k, len(work)-1)
        work["segment"] = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(X)
        terms = vectorizer.get_feature_names_out()
        evidence = []
        for cid in sorted(work["segment"].unique()):
            subset = work[work.segment == cid]
            matrix = X[work.segment.values == cid]
            avg = matrix.mean(axis=0).A1
            top = [terms[i] for i in avg.argsort()[::-1][:10] if avg[i] > 0]
            evidence.append({
                "segment_id": int(cid)+1, "review_count": int(len(subset)),
                "themes": top, "sentiment_mix": subset.sentiment.value_counts().to_dict(),
                "mean_sentiment": round(float(subset.sentiment_score.mean()), 3),
                "examples": subset["_review"].head(5).tolist()
            })
        data = {
            "brand": brand or "Not specified", "category": category or "Not specified",
            "objective": objective, "review_count": len(work),
            "sentiment": work.sentiment.value_counts().to_dict(), "segments": evidence
        }
        if rating_col != "None":
            ratings = pd.to_numeric(work[rating_col], errors="coerce")
            if ratings.notna().any():
                data["average_rating"] = round(float(ratings.mean()), 2)
        if source_col != "None":
            data["sources"] = work[source_col].fillna("Unknown").astype(str).value_counts().head(10).to_dict()
        st.session_state["persona_data"] = data
        st.session_state["labelled_reviews"] = work

    if st.session_state.get("persona_data"):
        data = st.session_state["persona_data"]
        work = st.session_state["labelled_reviews"]
        st.divider()
        st.subheader("2. Feedback overview")
        a,b,c,d = st.columns(4)
        a.metric("Reviews analysed", data["review_count"])
        b.metric("Positive", data["sentiment"].get("Positive", 0))
        c.metric("Neutral", data["sentiment"].get("Neutral", 0))
        d.metric("Negative", data["sentiment"].get("Negative", 0))
        if "average_rating" in data:
            st.caption(f"Average supplied rating: {data['average_rating']}")
        st.bar_chart(pd.Series(data["sentiment"], name="Reviews"))

        st.subheader("3. Exploratory behavioural segments")
        summary = pd.DataFrame([{
            "Segment": f"Segment {s['segment_id']}", "Reviews": s["review_count"],
            "Themes": ", ".join(s["themes"][:7]), "Mean sentiment": s["mean_sentiment"]
        } for s in data["segments"]])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.caption("Text clusters are exploratory patterns, not validated customer segments or market-share estimates.")

        if st.button("Generate AI personas & positioning", type="primary", use_container_width=True):
            if not api_key:
                st.error("Add your OpenAI API key in the sidebar.")
                st.stop()
            prompt = f"""
Act as a rigorous consumer insights and product marketing strategist. Interpret this customer review analysis.
Do not invent demographic attributes, market sizes, willingness-to-pay or causal claims.
Treat clusters as exploratory themes, not proven customer types. Personas must be behavioural and evidence-led.
Separate observed evidence, interpretation and hypotheses. Do not infer age, gender, income or location unless data supports it.

Brand/product: {data['brand']}
Category/market: {data['category']}
Objective: {data['objective']}
Reviews analysed: {data['review_count']}
Sentiment distribution: {json.dumps(data['sentiment'])}
Average rating if available: {data.get('average_rating', 'Not supplied')}
Source mix if available: {json.dumps(data.get('sources', {}))}
Cluster evidence: {json.dumps(data['segments'], ensure_ascii=False)}

Produce:
1. Executive insights.
2. Voice-of-customer themes: needs, pain points, purchase drivers, delight factors.
3. Behavioural personas. For each: label, jobs-to-be-done, goals, needs, frustrations, triggers, objections, decision criteria, representative language, confidence and evidence.
4. Segment prioritisation. Do not treat review counts as population prevalence.
5. Two or three positioning territories: target segment, customer tension, value proposition, reasons-to-believe needed and risks.
6. Messaging guide: pillars, sample headline, proof points and claims to avoid.
7. Product and experience opportunities prioritised by customer pain point.
8. Research gaps, interview questions and validation plan.
"""
            with st.spinner("Generating personas and positioning..."):
                try:
                    client = OpenAI(api_key=api_key)
                    response = client.chat.completions.create(model=model, temperature=.3, messages=[
                        {"role":"system","content":"You are a rigorous consumer insights analyst. Never fabricate demographic or market facts."},
                        {"role":"user","content":prompt}
                    ])
                    st.session_state["persona_report"] = response.choices[0].message.content
                except Exception as e:
                    st.error(f"Could not generate report: {e}")

        if st.session_state.get("persona_report"):
            st.subheader("4. Persona & positioning report")
            st.markdown(st.session_state["persona_report"])
            st.download_button("Download persona report (.md)", st.session_state["persona_report"],
                f"persona_positioning_{datetime.now():%Y%m%d_%H%M}.md", "text/markdown")
        with st.expander("Inspect labelled reviews"):
            cols = [text_col, "sentiment_score", "sentiment", "segment"]
            if rating_col != "None":
                cols.insert(1, rating_col)
            st.dataframe(work[cols], use_container_width=True, hide_index=True)
            st.download_button("Download analysed reviews (.csv)", work.to_csv(index=False).encode(),
                "analysed_customer_reviews.csv", "text/csv")
else:
    st.markdown("### How it works")
    st.write("1. Upload a CSV with one customer review per row.")
    st.write("2. Select the review text column and optional rating/source columns.")
    st.write("3. Run sentiment analysis and exploratory text clustering.")
    st.write("4. Generate AI personas, pain points and positioning recommendations.")
