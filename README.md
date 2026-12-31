# Credit Card Fraud Detection

End-to-end fraud detection on the public Kaggle dataset
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions, 0.17% fraud). Download `creditcard.csv` from Kaggle and put it
next to the notebook; the file is not included here because of its size.

## What the notebook does
- EDA and preprocessing, with `RobustScaler` on the amount and time features.
- Handles the severe class imbalance two ways and compares them with 5-fold stratified
  cross-validation: random undersampling and SMOTE oversampling.
- Tunes four classifiers with `GridSearchCV` (about 50 hyperparameter combinations in total):
  Logistic Regression, SVM, KNN and Decision Tree.
- Selects Logistic Regression and evaluates it on the original, imbalanced test set with
  recall, precision, F1, confusion matrices and average precision, not accuracy alone.

## Results, and what they mean
| Setting | Result |
|---|---|
| Undersampling, original imbalanced test set | 92% fraud recall; average precision 0.58 |
| Cross-validation accuracy after tuning (balanced undersampled training set) | up to 94% (Logistic Regression 94.15%) |
| Oversampling (SMOTE) | performed poorly on the original test set (average precision 0.00), so undersampling was chosen |

The 94% figure is measured on a balanced, undersampled set, so it is not comparable to
accuracy on the real, imbalanced data. For this problem the original-test-set recall and
average precision are the numbers to trust.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```
The notebook was written in Google Colab; adjust the data path in the first cells if you
run it locally.

## Notes
This follows a common approach to the Kaggle dataset; the evaluation choices and the
comparison of resampling methods are my own analysis.
