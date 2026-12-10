# 🎬 TFI ChitraVaani

A RAG-based Tollywood movie knowledge assistant. Hackathon-2 project.

## 🔗 Live Demo

**[Open TFI ChitraVaani](https://tfi-chitravaani-laxman.streamlit.app/)**

The app may take a moment to wake up if it hasn't been used recently.

## 📌 Problem

General AI chatbots can give wrong facts about specific topics such as regional cinema, often without showing a source.

## 💡 Solution

TFI ChitraVaani answers questions using a curated Tollywood movie dataset. It retrieves the relevant movie, answers from that content, and declines when the information is not in the dataset.

## 🎯 Features

- Semantic search with sentence-transformers
- Answers using a local Hugging Face model (FLAN-T5 small), with no paid LLM API
- Checks that reduce made-up answers
- Source display
- Simple Streamlit interface

## 🧠 How It Works

```text
User question
    ↓
Semantic retrieval (sentence-transformers)
    ↓
Relevant movie details
    ↓
Prompt and validation
    ↓
Answer, or "not available"
```

## 📊 Dataset

Movie records include name, director, producer, music director, lyricist, cast, release year, songs, awards, IMDb rating, interesting facts and Wikipedia links.

## 🧪 Example Questions

- Who directed Baahubali: The Beginning?
- List songs from Baahubali: The Beginning
- Who composed the music for Baahubali: The Beginning?

For a question outside the dataset, such as "Who directed Titanic?", the expected reply is:

> The requested information is not available in the provided dataset.

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12 |
| UI | Streamlit |
| Embeddings | sentence-transformers |
| LLM | FLAN-T5 small (Hugging Face Transformers) |
| Hosting | Streamlit Community Cloud |

## 🗂️ Project Structure

```text
tfi-chitravaani/
├── app.py                  # Streamlit UI
├── data/
│   └── movies.json         # Movie dataset
├── rag/
│   └── rag_pipeline.py     # Retrieval and answer generation
├── scripts/
│   └── scrape_wikipedia.py # Data collection
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

```bash
git clone -b v2 https://github.com/laxmanreddy15/tfi-chitravaani.git
cd tfi-chitravaani
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The first run downloads the models.

## 🚀 Future Improvements

- Add more Tollywood movies
- Telugu language support
- Movie cards with posters
- Confidence scores for answers

## 🙌 Team

Lakshman Reddy Patlolla and Bhavitha, B.Tech CSE
