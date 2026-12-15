
# Bug Fix Report

## 1. Label Encoding
- Bug: Labels were not normalized for uppercase/lowercase or whitespace.
- Fix: Used strip() and lower() before dictionary lookup.
- Test: test_encode_labels_handles_case_and_spaces

## 2. Data Leakage in Scaling
- Bug: StandardScaler was fitted before splitting the dataset.
- Fix: Split the data first and fit the scaler only on training data.
- Test: test_split_and_scale_fits_training_data_only

## 3. Classification Threshold
- Bug: Probabilities equal to the threshold were classified as 0.
- Fix: Changed > to >=.
- Test: test_apply_threshold_includes_equal_threshold

## 4. Confusion Matrix Counts
- Bug: False positives and false negatives were swapped.
- Fix: Corrected the classification conditions.
- Test: test_confusion_counts

## 5. Division by Zero
- Bug: Precision and recall caused ZeroDivisionError when denominators were zero.
- Fix: Added conditional checks and returned 0.0 when denominators were zero.
- Test: test_precision_recall_handles_zero_division

## 6. F1 Score
- Bug: F1 used the arithmetic mean instead of the harmonic mean.
- Fix: Implemented the correct harmonic mean formula.
- Test: test_f1_uses_harmonic_mean

## Verification
- Testing framework: pytest
- Total automated tests: 22
- Result: 22 passed, 0 failed
- Each bug was tested before its fix and committed separately.
