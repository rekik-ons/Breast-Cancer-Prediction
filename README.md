# 🩺 Breast Cancer Prediction

A machine learning project that predicts whether a breast tumor is **malignant** or **benign** from measurements of cell nuclei. It includes a full analysis notebook and an interactive Streamlit app.

> ⚠️ **Educational project only. Not a medical tool and not for diagnosis.**

## Demo

| Benign example | Malignant example |
|---|---|
| ![benign](images/app_benign.png) | ![malignant](images/app_malignant.png) |

## Why recall matters

In cancer detection, telling a sick patient that they are healthy is much worse than sending a healthy patient for an extra check. Besides accuracy, this project focuses on **recall for the malignant class**: out of all malignant tumors, how many does the model catch?

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**, included in scikit-learn.
- 569 patients (212 malignant, 357 benign)
- 30 numeric features describing the cell nuclei (radius, texture, smoothness, concavity, ...)
- No missing values

## What the project covers

- Exploratory data analysis with charts
- Stratified train/test split
- Models: KNN, Logistic Regression, Random Forest
- 5-fold cross-validation
- Confusion matrix, recall, precision, ROC-AUC
- Decision threshold tuning
- KMeans clustering and PCA visualization
- Explainability: coefficients, permutation importance, single-patient explanations
- Streamlit app

## Results (test set, 114 patients)

| Model | Accuracy | Recall (malignant) | Precision (malignant) | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | **0.982** | **0.976** | **0.976** | **0.995** |
| Random Forest | 0.947 | 0.929 | 0.929 | 0.994 |
| KNN | 0.930 | 0.952 | 0.870 | 0.972 |

The selected model (Logistic Regression) caught 41 of 42 malignant patients, with 1 missed case and 1 false alarm.

![confusion matrices](images/confusion_matrices.png)

## Run it

```bash
git clone https://github.com/<rekik-ons/breast-cancer-prediction.git
cd Breast-Cancer-Prediction

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

**Notebook:** open `analysis.ipynb` in VS Code or Jupyter and run all cells.

**App:**

```bash
streamlit run app.py
```

## Project structure

```
breast-cancer-prediction/
├── analysis.ipynb       # full analysis
├── app.py               # Streamlit app
├── models/              # saved model
├── images/              # charts and screenshots
├── requirements.txt
└── README.md
```

## Limitations

- Small dataset from a single source, with no external validation
- Small test set: one patient changes recall by about 2.4 points
- Features are pre-extracted measurements, not raw images
- Many features are highly correlated, so individual weights should be interpreted with care

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit