# Wikipedia NLP Text Preprocessing & TF-IDF Feature Engineering Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK-green)](https://www.nltk.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![BeautifulSoup](https://img.shields.io/badge/Scraping-BeautifulSoup4-lightgrey)](https://www.crummy.com/software/BeautifulSoup/)

An end-to-end, modular Natural Language Processing (NLP) pipeline built in Python to scrape multi-category Wikipedia articles, sanitize noisy web markup, execute linguistic normalization, and transform raw text into leak-free TF-IDF feature matrices ready for downstream machine learning classification.

---

## 1. Problem Statement & Motivation

Unstructured text collected from the web is inherently noisy—containing HTML tags, inline citation markers (`[1]`, `[a]`), punctuation, inconsistent casing, and high-frequency grammatical stopwords. Feeding raw web text directly into machine learning models inflates vocabulary dimensionality and dilutes predictive signals.

This project demonstrates a **reproducible, 4-stage NLP data engineering workflow** that systematically converts 60 raw Wikipedia articles across four distinct knowledge domains into clean, interpretable numerical representations while strictly preventing train-test data leakage.

---

## 2. Pipeline Architecture

```text
[Wikipedia Web Pages (60 URLs across 4 Categories)]
                       │
                       ▼  01_data_collection.ipynb (requests + BeautifulSoup + 1s delay)
           [Data/raw_dataset.csv]
                       │
                       ▼  02_text_cleaning.ipynb (Modular Regex Sanitization)
         [Data/cleaned_dataset.csv]
                       │
                       ▼  03_nlp_preprocessing.ipynb (Tokenization + Stopwords + Lemmatization)
      [Data/nlp_processed_dataset.csv]
                       │
                       ▼  04_tfidf_and_analysis.ipynb (80/20 Stratified Split + TF-IDF + EDA)
          [Data/final_dataset.csv]
```
---

## 3. Dataset Design & Ethical Scraping (`01_data_collection.ipynb`)

* **Data Source:** [English Wikipedia](https://en.wikipedia.org/)
* **Dataset Size:** **60 articles** balanced equally across **4 domains** (15 articles per class):
  * **`AI` (Artificial Intelligence):** Machine learning, neural networks, computer vision, natural language processing, robotics, etc.
  * **`Space` (Space Exploration):** Orbital mechanics, spacecraft, planetary missions, cosmology, launch vehicles, etc.
  * **`Climate` (Climate Change):** Global warming, greenhouse gases, renewable energy, atmospheric science, carbon cycle, etc.
  * **`Civilisations` (Ancient Civilisations):** Indus Valley, Mesopotamia, Ancient Egypt, Roman Empire, Maya civilization, etc.
* **Ethical Scraping Practices:**
  * Configured a descriptive custom `User-Agent` HTTP header (`StudentNLPProject/1.0`) per Wikimedia's User-Agent policy.
  * Enforced a `time.sleep(1)` rate limit between consecutive HTTP GET requests to avoid server load.
  * Extracted only main body `<p>` paragraph elements via `BeautifulSoup("html.parser")`, filtering out navigation sidebars, infoboxes, and reference footers.

---

## 4. Methodology & Key Results

### Stage 1: Regex Text Cleaning (`02_text_cleaning.ipynb`)
Applied five modular functions sequentially across all 60 articles:
1. `remove_tags()` — strips residual HTML tags (`<[^>]+>`)
2. `remove_citation()` — removes Wikipedia footnote brackets (`\[[^\]]*\]`)
3. `remove_special_character()` — replaces punctuation and digits with spaces (`[^a-zA-Z\s]`)
4. `remove_space()` — collapses extra whitespace (`\s+`)
5. `lowering_text()` — normalizes text to lowercase

> **Example:** `"Artificial intelligence (AI) achieves defined goals.[1]"` $\rightarrow$ `"artificial intelligence ai achieves defined goals"`

---

### Stage 2: Linguistic Preprocessing (`03_nlp_preprocessing.ipynb`)
- **Tokenization & Stopwords:** Tokenized text with `nltk.word_tokenize()` and removed English stopwords, cutting noise by **~2,950 tokens per article** (~38–40% volume reduction).
- **Stemming vs. Lemmatization:** Compared `PorterStemmer` vs. `WordNetLemmatizer` (`studies` $\rightarrow$ `studi` vs. `study`; `universities` $\rightarrow$ `univers` vs. `university`). Selected **Lemmatization** to preserve dictionary-valid, interpretable keywords.

---

### Stage 3: Leak-Free TF-IDF & Analysis (`04_tfidf_and_analysis.ipynb`)
- **80/20 Stratified Split:** Split data into **48 train / 12 test** articles (`stratify=y`) to keep all 4 categories balanced.
- **TF-IDF Vectorization:** Fitted `TfidfVectorizer(max_features=5000)` **strictly on `X_train`** before transforming `X_test` to prevent data leakage, surfacing distinct top 15 keywords per category with zero overlap.
- **EDA & Export:** Visualized category word counts and raw-vs-clean distributions, saving the final dataset (`clean_text`, `Label`, and word/character counts) to `Data/final_dataset.csv`.

## 5. Repository Structure

```text
wikipedia-nlp-preprocessing-pipeline/
├── Notebooks/
│   ├── 01_data_collection.ipynb       # Wikipedia web scraping & raw_dataset.csv export
│   ├── 02_text_cleaning.ipynb         # 5-step modular regex cleaning & cleaned_dataset.csv
│   ├── 03_nlp_preprocessing.ipynb     # Tokenization, stopword stats, Stemming vs. Lemmatization
│   └── 04_tfidf_and_analysis.ipynb    # Stratified 80/20 split, TF-IDF, top keywords & EDA plots
├── Data/                              # Local CSV storage (ignored in Git via .gitignore)
├── requirements.txt                   # Pinned Python dependencies
├── .gitignore                         # Excludes venv/, .ipynb_checkpoints/, and Data/*.csv
└── README.md                          # Project documentation & technical summary
```
## 6. Local Setup & Execution Guide

### Prerequisites
- Python 3.10 or higher
- Git

### Installation
```bash
# 1. Clone the repository
git clone https://github.com/pranavcpatil05/wikipedia-nlp-preprocessing-pipeline.git
cd wikipedia-nlp-preprocessing-pipeline

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline
*(Note: CSV datasets inside `Data/` are excluded from Git tracking via `.gitignore` to keep the repository lightweight. Running the notebooks sequentially regenerates every intermediate and final CSV file automatically.)*

1. Open `Notebooks/01_data_collection.ipynb` and run all cells $\rightarrow$ generates `Data/raw_dataset.csv`
2. Open `Notebooks/02_text_cleaning.ipynb` and run all cells $\rightarrow$ generates `Data/cleaned_dataset.csv`
3. Open `Notebooks/03_nlp_preprocessing.ipynb` and run all cells $\rightarrow$ generates `Data/nlp_processed_dataset.csv`
4. Open `Notebooks/04_tfidf_and_analysis.ipynb` and run all cells $\rightarrow$ generates `Data/final_dataset.csv`
```
---

## 7. Project Write-Up (Executive & LinkedIn Summary)

Web data is messy—HTML tags, citations, punctuation, and filler words can overwhelm NLP models before training even begins. To tackle this, I built a modular 4-stage NLP preprocessing pipeline in Python that scrapes 60 Wikipedia articles across four domains (AI, Space, Climate, and Ancient Civilisations) and transforms them into leak-free TF-IDF feature matrices.

Key takeaways from the build:
- **Signal over noise:** Removing English stopwords stripped ~2,950 words per article (~40% reduction) while keeping core domain terms intact—the top 15 TF-IDF keywords separated every category with zero overlap.
- **Lemmatization wins on clarity:** Unlike `PorterStemmer`, which chops words into fragments (*studies* → *studi*), `WordNetLemmatizer` preserved valid dictionary roots, making feature inspection far more interpretable.

Thoughtful preprocessing often matters just as much as the model itself.