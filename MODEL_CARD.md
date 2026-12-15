
# Model Card: Malligai Fibernet Churn Prediction

## 1. What the model does

This project predicts whether a broadband customer may leave Malligai Fibernet. It helps the customer retention team identify customers who may need support or a retention offer. The selected model is Logistic Regression with balanced class weights.

## 2. Data

The model uses 600 cleaned customer records. The target variable is `churned`. Input features include tenure, monthly fee, average internet speed, outages, support calls, late payments, broadband plan and payment mode. The data is divided into 450 training rows and 150 testing rows. Missing numerical values are handled using median imputation. Preprocessing is fitted only on training data.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

The selected Logistic Balanced model has a five-fold cross-validation F1 of 0.527 ± 0.055.

## 4. Fairness check

The model was evaluated separately for Rural and Urban customers. Rural recall was 0.500, while Urban recall was 0.682. Actual churn rates were similar in both groups. This difference requires further investigation. MFN should monitor model performance across groups and investigate errors before using predictions for retention decisions.

## 5. Limitations and safe use

The dataset contains only 600 cleaned records and may not represent all future customers. The model can make incorrect predictions. Predictions should support human decisions, not automatically determine customer offers or service quality. The model must not use location to decide customer eligibility for offers. The `final_bill_raised` feature is excluded because it can reveal information about an existing churn event. The leakage experiment demonstrates why this feature must not be used for future churn prediction.
