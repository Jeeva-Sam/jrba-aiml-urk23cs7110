
# Malligai Fibernet — AI/ML Project

## Project Overview
This project was developed for the JRBA Section 2 AI/ML Developer practical assessment.

Malligai Fibernet is a fictional broadband internet service provider in Madurai. The project uses machine learning and natural language processing to support customer churn analysis and WhatsApp complaint classification.

## Project Tasks

### Task 1 — Data Preparation and EDA
- Cleaned customer data.
- Handled duplicate records and inconsistent values.
- Explored churn patterns using charts.
- Saved cleaned data and EDA outputs in `out/`.

### Task 2 — Churn Prediction
- Compared a baseline, logistic regression, balanced logistic regression, and decision tree.
- Evaluated models using accuracy, precision, recall, F1-score and confusion matrix.
- Examined performance across Rural and Urban customer groups.
- Demonstrated data leakage using an intentionally leaky experiment.

### Task 3 — Ticket Classification
- Built a TF-IDF and Multinomial Naive Bayes pipeline.
- Classified English and Tanglish complaints into:
  - Billing
  - Installation
  - No connection
  - Slow speed
- Added confidence-based human escalation.

### Task 4 — Debugging and Testing
- Fixed six bugs in `ml_utils.py`.
- Added automated tests using pytest.
- Added a GitHub Actions workflow for continuous integration.

## Technologies
- Python 3.12
- pandas
- scikit-learn
- matplotlib
- pytest
- Git and GitHub

## Installation

Clone the repository:

```bash
git clone https://github.com/Jeeva-Sam/jrba-aiml-urk23cs7110.git
cd jrba-aiml-urk23cs7110
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Prepare customer data and EDA:

```bash
python prep.py
```

Train churn prediction models:

```bash
python train.py
```

Classify a support ticket:

```bash
python tickets.py "Internet not working since morning"
```

Run automated tests:

```bash
python -m pytest -v
```

## Testing
The project currently contains 22 automated tests. All 22 tests passed in the latest local test run.

GitHub Actions is configured to run the test suite on pushes and pull requests.

## Limitations
- The dataset is fictional and limited in size.
- Model results may not generalize to real broadband customers.
- Ticket classification supports a limited set of complaint categories.
- Low-confidence ticket predictions are escalated to a human agent.
- Churn predictions should support, not replace, human decisions.

## Responsible AI
Customer data should be handled securely. Model performance and group differences should be monitored. Automated predictions should not be used as the sole basis for customer decisions.

## Author
JRBA Section 2 AI/ML Developer Practical Assessment
