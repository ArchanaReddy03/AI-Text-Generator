# AI Text Generator — Project

**Description**

This repository builds an AI text generator that: detects the **sentiment** of an input prompt and then **generates** a paragraph/essay aligned to that sentiment (positive / negative / neutral). It includes a Python backend using Hugging Face `transformers`, a Streamlit frontend for interactive use, and documentation explaining methodology, datasets, and challenges.

---

## Project structure

```
ai-text-generator/
├── app.py                # Streamlit frontend
├── model_utils.py        # sentiment + generation helper functions
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Quick setup

1. Create a virtual environment and activate it (recommended):

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate     # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app locally:

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Files & code

> **Note:** code blocks below are the exact files included in this project.

### requirements.txt

```text
streamlit>=1.25.0
transformers>=4.30.0
torch>=1.13.0
sentencepiece
accelerate
```

### model_utils.py

```python
# model_utils.py
from transformers import pipeline
from typing import Tuple

# We cache pipelines to avoid re-loading on every call.
_cache = {}


def get_sentiment_pipeline():
    """Return a sentiment-analysis pipeline (binary positive/negative)."""
    if "sentiment" not in _cache:
        _cache["sentiment"] = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
    return _cache["sentiment"]


def get_generation_pipeline():
    """Return a text-generation pipeline (GPT-2 by default)."""
    if "gen" not in _cache:
        _cache["gen"] = pipeline(
            "text-generation",
            model="gpt2",
            device=-1,  # CPU by default; change to 0 for GPU
        )
    return _cache["gen"]


def detect_sentiment(prompt: str, neutral_threshold: float = 0.60) -> Tuple[str, float]:
    """Detect sentiment from the prompt.

    Uses a binary sentiment model (POSITIVE / NEGATIVE) and maps to one of:
    - "positive"
    - "negative"
    - "neutral" (if model is unsure; score < neutral_threshold)

    Returns: (sentiment_label, confidence_score)
    """
    sentiment = get_sentiment_pipeline()
    res = sentiment(prompt[:512])[0]
    label = res["label"].lower()  # 'POSITIVE' or 'NEGATIVE'
    score = float(res["score"])  # confidence

    # If classifier is not confident, treat as neutral.
    if score < neutral_threshold:
        return "neutral", score
    return ("positive" if label == "positive" else "negative"), score


def generate_text(prompt: str, sentiment: str, length: int = 120,
                  temperature: float = 0.7, top_k: int = 50, top_p: float = 0.95,
                  num_return_sequences: int = 1) -> str:
    """Generate text aligned to a target sentiment.

    Strategy:
      - We prepend a short steering phrase matching the sentiment.
      - Then pass to GPT-2 for generation with sampling parameters.

    Note: For stronger sentiment alignment, consider fine-tuning a conditional model or
    using a larger instruction-tuned model (e.g., GPT-3/4 via API) or controlled generation
    techniques (PPLM, CTRL, or classifier-guided decoding).
    """
    gen = get_generation_pipeline()

    # Simple steering prefixes
    steering = {
        "positive": "Write a positive, uplifting paragraph:\n",
        "negative": "Write a critical, negative paragraph:\n",
        "neutral":  "Write an objective, neutral paragraph:\n",
    }

    steer = steering.get(sentiment, steering["neutral"]) + "\nPrompt: " + prompt + "\n\n"

    # Transformer pipeline expects `max_length` as total tokens; tune conservatively.
    max_length = length

    outputs = gen(steer,
                  max_length=max_length,
                  do_sample=True,
                  temperature=temperature,
                  top_k=top_k,
                  top_p=top_p,
                  num_return_sequences=num_return_sequences)

    # Pipeline returns list of dicts with 'generated_text'
    return outputs[0]["generated_text"].strip()
```

### app.py (Streamlit frontend)

```python
# app.py
import streamlit as st
from model_utils import detect_sentiment, generate_text

st.set_page_config(page_title="AI Sentiment Text Generator", layout="centered")

st.title("AI Text Generator — Sentiment-aligned")
st.write("Enter a prompt and the app will detect sentiment and generate a paragraph aligned to that sentiment.")

# Input area
prompt = st.text_area("Enter prompt", value="Describe the impact of technology on education.", height=140)

col1, col2 = st.columns(2)
with col1:
    manual_sentiment = st.selectbox("Manual sentiment (optional)", ["Auto-detect", "positive", "neutral", "negative"])
with col2:
    length = st.slider("Max tokens / length", min_value=40, max_value=400, value=120)

temperature = st.slider("Sampling temperature", 0.1, 1.2, 0.7)
top_k = st.slider("top_k", 0, 200, 50)
top_p = st.slider("top_p (nucleus)", 0.1, 1.0, 0.95)

if st.button("Generate"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Detecting sentiment and generating text..."):
            if manual_sentiment == "Auto-detect":
                sentiment, conf = detect_sentiment(prompt)
                st.info(f"Auto-detected sentiment: **{sentiment}** (confidence={conf:.2f})")
            else:
                sentiment = manual_sentiment
                st.info(f"Using manual sentiment: **{sentiment}**")

            generated = generate_text(prompt, sentiment, length=length,
                                      temperature=temperature, top_k=top_k, top_p=top_p)

            st.subheader("Generated text")
            st.write(generated)

            st.markdown("---")
            st.caption("Tip: try toggling manual sentiment to compare outputs. For stronger alignment, use larger or fine-tuned models.")
```

---

## Methodology

1. **Sentiment detection**: uses a pre-trained DistilBERT model fine-tuned on SST-2 via Hugging Face `pipeline('sentiment-analysis')`. This returns `POSITIVE`/`NEGATIVE` with a confidence score. We use a `neutral_threshold` (default 0.60) to map low-confidence predictions to `neutral`.

2. **Text generation**: uses GPT-2 via `pipeline('text-generation')` and a short *steering prefix* depending on the target sentiment. Sampling parameters (`temperature`, `top_k`, `top_p`) are exposed to the user for control. This is a simple, effective approach but not the strongest for strict sentiment control.

3. **Frontend**: Streamlit app for quick local interaction; optional to port to Flask + React for production.

## Datasets & Data

* **Sentiment model**: pre-trained on SST-2 (Stanford Sentiment Treebank) via Hugging Face. No additional labeled data required for detection in the basic demo.

* **Optional fine-tuning**: If stronger alignment is required, fine-tune a conditional generation model (e.g., GPT-2) on a curated dataset where each training example contains a sentiment label + text. Public datasets: IMDB reviews, SST, Yelp reviews could be repurposed by grouping by sentiment.

## Challenges & Notes

* **Alignment strength**: Steering prefixes + sampling do not guarantee strict sentiment alignment. For strong control, consider:

  * Fine-tuning generation models conditioned on sentiment labels.
  * Classifier-guided decoding (e.g., plug-and-play LM or iterative rejection sampling).
  * Prompt engineering with instruction-tuned LLMs (GPT-3.5/4) or safety-safe APIs.

* **Neutral detection**: Using a binary classifier plus a threshold to detect neutral is a heuristic. A 3-class model (negative/neutral/positive) is preferable for production.

* **Resource usage**: GPT-2 and DistilBERT are CPU-friendly but slow. For faster responses, use GPU or hosted LLM APIs.

## Optional Enhancements

* Add **manual sentiment selection** (already included in the UI).
* Add **multiple output variants** and a ranking classifier to choose the best-aligned output.
* Fine-tune the generator on a sentiment-labeled corpus for stronger alignment.
* Use larger, instruction-tuned models (via API) for higher quality.
* Add user authentication, usage tracking, and rate-limiting for deployment.

## README & Deployment

Full README contents are included in this document. For a simple free deployment: use [Streamlit Community Cloud] to deploy `app.py` (push the repo to GitHub and connect). For Dockerization, add a `Dockerfile` and `Procfile` for Heroku-like services.

---

## License

MIT License

---

If you'd like, I can:

* Provide a ready-to-run GitHub repo zip file.
* Convert the Streamlit UI to a Flask + React app (single-file React component included).
* Add an example of how to fine-tune GPT-2 on a sentiment-labeled dataset.

Tell me which next step you prefer and I'll produce it here.

