# Model Card: Crypto Illicit Transaction Detection

## Overview

This project classifies labelled Bitcoin transactions as licit or illicit
using an XGBoost binary classification model.

## Dataset

- Source: https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset
- Total transactions: 203,769
- Total graph edges: 234,355
- Illicit transactions: 4,545
- Licit transactions: 42,019
- Unknown transactions: 157,205
- Time steps: 49

Unknown transactions are retained in the master dataset and graph analysis,
but excluded from supervised training and evaluation.

## Model

- Algorithm: XGBoost
- Maximum depth: 5
- Learning rate: 0.05
- Number of estimators: 300
- Positive class weight: 3.0
- Input features: 166
- Classification threshold: 0.554553

## Data splitting

Chronological split:
- Training: time steps 1-34
- Validation: time steps 35-41
- Test: time steps 42-49

The classification threshold was selected using validation data.
The test set was not used for threshold selection.

## Final test results

- Average Precision: 0.5609
- ROC-AUC: 0.8751
- Precision: 0.7434
- Recall: 0.4828
- F1: 0.5854

Confusion matrix:
- True negatives: 8365
- False positives: 68
- False negatives: 211
- True positives: 197

## Important limitations

The model shows substantial temporal performance degradation.

Validation Average Precision was 0.9346, while test Average Precision
was 0.5609.

Test recall was 0.4828. The model detected only
197 of 408 illicit
transactions at the selected threshold.

Time-step analysis showed that detection performance was concentrated
in time step 42 and deteriorated in later periods.

This model is an experimental research and portfolio project.
It is not validated for production financial-crime decisions.

## Explainability

SHAP was used to estimate global and individual feature contributions.
Graph analysis examined label relationships and transaction degrees.

## Responsible use

Predictions should not be treated as proof of illicit activity.
Human investigation and independent evidence are required before
taking action against a transaction or account.
