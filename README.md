<div align="center">

![Project Banner](assets/banner.png)

# Gojek Play Store Sentiment Classification

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

Indonesian review polarity modeling comparing n-gram linear baselines against LSTM networks on 10,000 Play Store entries.

</div>

---

## Why Accuracy Alone Misleads Here

Star ratings on Google Play (`com.gojek.app`) skew heavily toward extremes. Inside the 9,897 non-empty cleaned reviews in [dataset_gojek.csv](dataset_gojek.csv), three-star neutral reviews account for only 376 entries (3.8%):

| Sentiment Class (CSV Label) | Rating Rule | Raw Count | Cleaned Count | Share (Cleaned) |
| :--- | :---: | :---: | :---: | :---: |
| Positive (`positif`) | 4 to 5 | 7,039 | 6,940 | 70.1% |
| Negative (`negatif`) | 1 to 2 | 2,584 | 2,581 | 26.1% |
| Neutral (`netral`) | 3 | 377 | 376 | 3.8% |

A neural classifier can reach nearly 89% accuracy while predicting zero neutral samples. Selecting by Macro F1 instead of headline accuracy keeps minority-class behavior visible.

---

## Benchmark Results (Held-Out Test Split, n = 1,980)

| Scheme | Classifier | Test Accuracy | Macro F1 | Weighted F1 | Neutral F1 (n = 75) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | TF-IDF (1-2 gram, 15k features) + Balanced Logistic Regression (C=1.5) | 0.8677 | **0.6349** | 0.8729 | **0.16** (P=0.15, R=0.17) |
| 2 | LSTM (Embedding 64, layers 64 -> 32) + Weighted Loss | 0.8778 | 0.6016 | 0.8691 | 0.06 (P=0.14, R=0.04) |
| 3 | BiLSTM (Embedding 64, layers 64 -> 32) + Weighted Loss | **0.8854** | 0.5845 | 0.8710 | 0.00 (P=0.00, R=0.00) |

TF-IDF + Logistic Regression trades 1.77 percentage points of accuracy against BiLSTM to achieve the top Macro F1 (0.6349) and retains signal across all three labels (negative F1 0.81, positive F1 0.93, neutral F1 0.16). Both recurrent networks still collapse toward dominant sentiment classes when three-star phrasing overlaps with service complaints.

<div align="center">

![Confusion Matrix](assets/confusion-matrix.png)

![LSTM Training Curve](assets/training-history.png)

</div>

---

## Preprocessing & Leakage Fixes

In `clean_text()`, punctuation is replaced with spaces before collapsing whitespace. Stripping punctuation with empty strings previously glued comma-separated Indonesian tokens together (for example turning "membantu,cepat" into "membantucepat") and producing artificial out-of-vocabulary strings.

Stratified data splitting runs prior to all text vectorization (6,333 train / 1,584 validation / 1,980 test via 64 / 16 / 20 partition). Both the TF-IDF vectorizer and Keras `Tokenizer` fit strictly on `X_train_text`. Early stopping (patience 3 on validation loss) monitors the validation slice, leaving test sequences isolated until final evaluation.

For recurrent networks, smoothed inverse-square-root class weights (negative 1.13, neutral 2.96, positive 0.69) derived from training class counts replace extreme balanced weights that destabilize mini-batch gradients.

---

## Observed Sample Inference Limits

Evaluating `predict_sentiment()` with the TF-IDF + Logistic Regression model returns:

| Sample Indonesian Review | Predicted Class |
| :--- | :---: |
| "aplikasi gojek sangat membantu dan mudah digunakan" | positif |
| "driver nya tidak sopan dan sering cancel orderan" | negatif |
| "biasa aja sih aplikasinya, tidak ada yang spesial" | negatif |

The third example shows a practical boundary of rating-derived neutral labels. Three-star Play Store reviews mix mild praise with operational complaints, so lukewarm Indonesian phrasing ("nothing special") sits close to negative training vocabulary.

---

## Repository Files & Reproducibility

```text
sentiment-analysis-gojek/
├── assets/
│   ├── banner.png               # Repository header image
│   ├── confusion-matrix.png     # Test confusion matrix for best Macro-F1 model
│   └── training-history.png     # Train vs validation accuracy and loss curves
├── dataset_gojek.csv            # Frozen 10,000-review Indonesian Play Store snapshot
├── scraping.ipynb               # Data collection notebook using google-play-scraper
├── sentiment_analysis.ipynb     # Full cleaning, split, TF-IDF vs LSTM/BiLSTM benchmark
├── requirements.txt
└── LICENSE
```

Model training reads the frozen [dataset_gojek.csv](dataset_gojek.csv) snapshot collected via [scraping.ipynb](scraping.ipynb) so splits and reported numbers stay reproducible locally without live Play Store drift.

```bash
pip install -r requirements.txt
jupyter notebook sentiment_analysis.ipynb
```

LICENSE: [MIT](LICENSE)
