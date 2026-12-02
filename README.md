# Fake News Detection

Fake news detection with Logistic Regression and TF-IDF, built in two stages. The second notebook is the main, tuned version; the first is the earlier baseline kept here so the improvement is visible.

## What was done

### 1. Baseline — `01_fake-news-detection-using-lr.ipynb`
- Loaded the Fake and Real News dataset (`Fake.csv` / `True.csv`), added labels (0 = Fake, 1 = Real), and merged them.
- EDA: dataset shape and columns, class distribution, missing values, sample rows.
- Created one text column from title + text, dropped unused columns (subject, date, raw title/text).
- Text cleaning: lowercasing, removing URLs, numbers and symbols, and extra spaces.
- Stratified train–test split (80/20, random_state=42), TF-IDF vectorisation (English stop words), and Logistic Regression (max_iter=1000).
- Evaluated with accuracy, classification report, confusion matrix heatmap, and ROC curve, plus manual testing with custom text.

**Result: 98.75% accuracy** on the Fake and Real News test set (8,980 test examples).

### 2. Merged dataset, tuned — `02_fake-news-detection-merged-dataset-with-tuned-lr.ipynb`
- Merged two datasets while keeping their other details intact: the LIAR dataset (train / valid / test) and the Fake and Real News dataset.
- Cleaned the LIAR files, removed 40+ useless columns, made the splits uniform, and labelled both sources the same way.
- Same preprocessing as stage 1, then trained Logistic Regression on the merged data.
- Tuned the Logistic Regression on the merged dataset.

**Result: 90.30% accuracy for the tuned model** on the merged test set (11,538 test examples), up from 90.09% before tuning.

The merged task is harder than the single-dataset task — that is why the accuracy is lower even though the model and pipeline are stronger.

## Results

| Stage | Data | Model | Test accuracy |
| --- | --- | --- | --- |
| 1 | Fake and Real News only | Logistic Regression + TF-IDF | 98.75% |
| 2 | LIAR + Fake and Real News, merged | Tuned Logistic Regression + TF-IDF | 90.30% |

## Datasets

- LIAR dataset (`liar-dataset`)
- Fake and Real News dataset (`fake-and-real-news-dataset`)

The datasets are not included in this repo — the notebooks point to them at `/kaggle/input/liar-dataset` and `/kaggle/input/fake-and-real-news-dataset`.

Kaggle profile: https://www.kaggle.com/asad36302

## How to run

1. Open the notebooks on Kaggle, or in Jupyter.
2. Add the LIAR and Fake and Real News datasets as inputs.
3. Run them in order: 01, then 02.

The notebooks were written for the Kaggle Python environment (Pandas, NumPy, scikit-learn).

## Author

Malik Muhammad Asad Rafiq — BSIT, Emerson University Multan (2022–2026).
