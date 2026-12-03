# SMS Spam Detection — Maintainable Prototype

A modular Streamlit application for the SMS Spam Message Detection case study.

## Capabilities
- Loads the UCI SMS Spam Collection or accepts a labelled CSV/TSV upload.
- Validates columns, labels, empty records and upload size.
- Performs basic EDA: class counts and message-length summaries.
- Compares Multinomial Naive Bayes, Logistic Regression and Linear SVM.
- Compares TF-IDF and Bag of Words features (six experiments).
- Uses one stratified train/test split for all combinations.
- Fits vectorizers inside scikit-learn pipelines on training data only.
- Reports accuracy, spam precision, spam recall, spam F1 and confusion matrices.
- Predicts a user-entered SMS with a selected trained pipeline.
- Includes unit tests, logging, Docker support and environment configuration.

## Run locally
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
streamlit run app.py
```

Open the URL printed by Streamlit (normally http://localhost:8501).

## Run tests
```bash
pytest
```

## Run with Docker
```bash
docker build -t sms-spam-detection .
docker run --rm -p 8501:8501 sms-spam-detection
```

## Dataset format
The UCI option downloads the original SMS Spam Collection from:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Uploaded CSV files must contain a label column (`label`, `v1`, `category` or `class`) and a message column (`message`, `v2`, `text` or `sms`). TSV/TXT files should have two columns: label then message. Labels must be `ham` or `spam`.

## Engineering notes and limitations
- The vectorizer is part of each fitted Pipeline, preventing train/test vocabulary leakage.
- All algorithms use the same stratified hold-out split.
- Test-set metrics are computed at runtime and are not hard-coded.
- This is a well-structured academic prototype, not a fully production-hardened messaging service. Before real deployment, add authentication, authorization, HTTPS termination, rate limiting, monitoring, model/version registry, CI/CD, dependency vulnerability scanning, privacy review, drift monitoring and an independently collected external test set.
- Do not upload private SMS data without permission.
