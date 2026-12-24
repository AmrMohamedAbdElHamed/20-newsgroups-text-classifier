# 📰 20 Newsgroups Multi-Class Text Classification

An end-to-end **Natural Language Processing (NLP)** pipeline and interactive **Streamlit** web application that classifies news articles, Usenet posts, and emails into **20 topical categories** using **TF-IDF vectorization** paired with **Linear SVM** and **Multinomial Naive Bayes**.

---

## 🎯 Problem Statement & Motivation

Classifying unstructured text across 20 closely related domains (e.g., `comp.graphics`, `sci.space`, `rec.sport.hockey`, `talk.politics.guns`) requires leak-free preprocessing so models learn genuine topical semantics rather than metadata shortcuts.

### Key Engineering Highlights

- **Leakage-Free Text Preprocessing (`src/preprocess.py`):** Strips Usenet email headers (`From:`, `Organization:`, `NNTP-Posting-Host:`), email addresses, URLs, numbers, and punctuation via Regular Expressions (`re`) so classifiers cannot overfit on sender domains or institutional names.
- **Unified Scikit-Learn Pipelines:** Bundles `TfidfVectorizer` (1–2 n-grams, English stop-word removal, sublinear TF scaling, 125k features) directly with the classifier inside a single serialized `.joblib` artifact to guarantee identical inference transformations.
- **Model Comparison:** Evaluates **Linear SVM (`C=2.0`)** against **Multinomial Naive Bayes (`alpha=0.01`)** on the standard `20news-bydate` split (`11,314` train / `7,532` test documents).
- **Interactive Web Demo (`app.py`):** Real-time topic prediction with model switching, Top-3 confidence visualization, and extracted TF-IDF keyword weights.

---

## 📊 Model Evaluation (Confusion Matrix)

![Linear SVM Confusion Matrix](assets/confusion_matrix.png)

## 📁 Repository Structure

```text
├── app.py                              # Interactive Streamlit classification UI
├── models/
│   └── newsgroup_classifier.joblib     # Serialized TF-IDF + SVM & Naive Bayes pipelines
├── notebooks/
│   └── experiments.ipynb               # EDA, regex cleaning, training & evaluation
├── src/
│   ├── __init__.py
│   └── preprocess.py                   # Reusable text cleaning module
├── .gitignore
├── requirements.txt
└── README.md
```
