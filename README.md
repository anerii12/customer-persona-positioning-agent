# Customer Persona & Positioning Agent

A Streamlit app for customer review analysis, exploratory behavioural clustering, evidence-led persona generation and product positioning.

## Features
- Upload a CSV of customer feedback
- Map review text, optional rating and source columns
- VADER sentiment analysis
- TF-IDF + K-means exploratory text clustering
- Cluster themes, example reviews and sentiment summaries
- AI-generated behavioural personas, customer needs and pain points
- Segment prioritisation, positioning territories and messaging guidance
- Product opportunities and customer research validation questions
- Download persona report and labelled review data

## Deploy online (no local installation)
1. Create a GitHub repository, e.g. `customer-persona-positioning-agent`.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.env.example`.
3. Visit https://share.streamlit.io/ and sign in with GitHub.
4. Create an app; select your repository, `main` branch and `app.py`.
5. In Advanced settings -> Secrets, add:
   `OPENAI_API_KEY = "your_openai_api_key"`
6. Deploy.

Get an API key at https://platform.openai.com/api-keys. API usage is billed separately from a ChatGPT subscription. Never commit API keys to GitHub.

## CSV format
One review per row. Recommended columns:
- `review` (required): customer feedback text
- `rating` (optional): numeric rating, e.g. 1-5
- `source` (optional): website, marketplace, social, etc.

A sample CSV is available from the app itself.

## Methodology and limitations
- VADER is a lightweight lexicon-based sentiment method; sarcasm and domain-specific language can reduce accuracy.
- TF-IDF + K-means discovers exploratory text similarity clusters, not verified customer segments.
- Review frequency is not market size or overall segment prevalence.
- Personas are behavioural hypotheses. Do not infer demographics unless the dataset supports them.
- Validate outputs with representative surveys, interviews and behavioural data.
- Upload anonymised data only; do not include names, emails, phone numbers or sensitive personal information.
