import os
import re
import nltk
import gradio as gr
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt

from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()

def clean_text(text):
    return re.sub(r"[^a-zA-Z\s]", "", str(text)).lower()

def analyze_sentiment(text):
    scores = sia.polarity_scores(str(text))
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    strength = round(abs(compound) * 100, 2)
    return sentiment, strength, scores

def generate_insights(data):
    counts = data["Sentiment"].value_counts()
    total = len(data)
    positive = counts.get("Positive", 0)
    negative = counts.get("Negative", 0)
    neutral = counts.get("Neutral", 0)

    return f"""
### Business Insights

- Total reviews: **{total}**
- Positive reviews: **{positive}**
- Negative reviews: **{negative}**
- Neutral reviews: **{neutral}**

**Recommendation:** Review negative feedback to identify service
or product issues. Continue the practices receiving positive feedback.
"""

def single_analysis(text):
    if not text or not text.strip():
        return "Please enter feedback.", 0, ""

    sentiment, strength, scores = analyze_sentiment(text)
    details = (
        f"Positive: {scores['pos']}\n"
        f"Negative: {scores['neg']}\n"
        f"Neutral: {scores['neu']}\n"
        f"Compound: {scores['compound']}"
    )
    return sentiment, strength, details

def batch_analysis(file):
    if file is None:
        raise gr.Error("Please upload a CSV file.")

    data = pd.read_csv(file)

    if "feedback" not in data.columns:
        raise gr.Error("CSV must contain a column named feedback.")

    data["Sentiment"] = data["feedback"].fillna("").apply(
        lambda x: analyze_sentiment(x)[0]
    )
    data["Strength (%)"] = data["feedback"].fillna("").apply(
        lambda x: analyze_sentiment(x)[1]
    )

    counts = data["Sentiment"].value_counts()
    chart = px.pie(
        names=counts.index,
        values=counts.values,
        title="Customer Sentiment Distribution",
        hole=0.45
    )

    words = " ".join(data["feedback"].astype(str).apply(clean_text))
    fig = None

    if words.strip():
        wc = WordCloud(
            width=900, height=400, background_color="white"
        ).generate(words)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")

    report = "Customer_Feedback_Analysis_Report.csv"
    data.to_csv(report, index=False)

    return data, chart, generate_insights(data), fig, report

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="AI Customer Feedback Analyzer"
) as demo:

    gr.Markdown("""
    # AI-Powered Customer Feedback Analyzer
    ### Customer Sentiment Analysis & Business Insights Dashboard

    Analyze customer reviews using Natural Language Processing.
    """)

    with gr.Tab("Single Feedback Analysis"):
        feedback = gr.Textbox(
            label="Enter Customer Feedback",
            lines=4,
            placeholder="Type customer feedback here..."
        )
        analyze_btn = gr.Button("Analyze Feedback", variant="primary")
        sentiment_output = gr.Textbox(label="Predicted Sentiment")
        strength_output = gr.Number(label="Sentiment Strength (%)")
        details_output = gr.Textbox(label="Detailed Analysis", lines=5)

        analyze_btn.click(
            single_analysis,
            inputs=feedback,
            outputs=[sentiment_output, strength_output, details_output]
        )

    with gr.Tab("Bulk Feedback Dashboard"):
        csv_file = gr.File(
            label="Upload Customer CSV",
            file_types=[".csv"],
            type="filepath"
        )
        bulk_btn = gr.Button("Analyze All Reviews", variant="primary")
        table_output = gr.Dataframe(label="Analysis Results")
        chart_output = gr.Plot(label="Sentiment Distribution")
        insights_output = gr.Markdown()
        wordcloud_output = gr.Plot(label="Keyword Analysis")
        report_output = gr.File(label="Download Analysis Report")

        bulk_btn.click(
            batch_analysis,
            inputs=csv_file,
            outputs=[
                table_output, chart_output, insights_output,
                wordcloud_output, report_output
            ]
        )

    gr.Markdown(
        "---\nDeveloped using Python | NLTK | Pandas | Plotly | Gradio"
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
