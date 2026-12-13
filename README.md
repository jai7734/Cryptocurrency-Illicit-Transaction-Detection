# Crypto Illicit Transaction Detection

An end-to-end machine learning project for identifying potentially illicit
Bitcoin transactions using the Elliptic Bitcoin transaction dataset.

The project uses XGBoost for supervised binary classification, chronological
evaluation to reduce temporal leakage, SHAP for model explainability, graph
analysis for transaction relationship exploration, and FastAPI for model
serving.

## Project Overview

The objective is to classify labelled Bitcoin transactions as:

- **Illicit (1):** Potentially illicit transaction.
- **Licit (0):** Legitimate transaction.
- **Unknown:** Unlabelled transaction, excluded from supervised training
  and evaluation.

Unknown transactions are retained in the master dataset and graph analysis.

## Dataset

Source: [Elliptic Bitcoin Dataset on Hugging Face](https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset)

The dataset contains:
- 203,769 transactions
- 234,355 transaction relationships
- 165 original transaction features
- 49 time steps
- 4,545 illicit transactions
- 42,019 licit transactions
- 157,205 unknown transactions

The original dataset is not included in this repository. Download it from
the source above and place the extracted CSV files in `data/raw/`.

See `DATASET.md` for additional dataset information.

## Technology Stack

- Python
- Pandas and NumPy
- XGBoost
- Scikit-learn
- SHAP
- NetworkX
- FastAPI
- Uvicorn
- Matplotlib

## Project Structure

```text
crypto-illicit-transaction-detection/
|
├── artifacts/
│   ├── xgboost_final_model.json
│   ├── model_threshold_config.json
│   └── feature_schema.json
|
├── data/
│   ├── raw/
│   └── processed/
|
├── reports/
│   ├── final_test_evaluation.json
│   ├── step17_temporal_performance.csv
│   ├── step18_shap_feature_importance.csv
│   ├── step19_graph_relationships.csv
│   ├── step19_degree_by_class.csv
│   ├── step19_graph_summary.json
│   └── model_card.md
|
├── src/
│   └── api.py
|
├── notebooks/
├── DATASET.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Data Preparation

The processing workflow includes:

1. Extract and inspect the original dataset.
2. Validate transaction identifiers and graph relationships.
3. Merge transaction features with class labels.
4. Normalize labels into binary targets.
5. Retain unknown transactions separately from supervised labels.
6. Create chronological train, validation, and test datasets.
7. Generate graph-derived transaction features.

### Temporal Split

| Dataset | Time Steps | Transactions |
|---|---:|---:|
| Training | 1–34 | 29,894 labelled |
| Validation | 35–41 | 7,829 labelled |
| Test | 42–49 | 8,841 labelled |

Unknown transactions are excluded from these supervised split files.

## Model

Algorithm: XGBoost Classifier

Selected configuration:
- Estimators: 300
- Maximum tree depth: 5
- Learning rate: 0.05
- Positive class weight: 3
- Random state: 42
- Tree method: hist

The final decision threshold was selected using validation data:

`0.554553`

The threshold was not tuned against the test dataset.

## Final Test Results

The final model was evaluated on the chronological test set.

| Metric | Test Result |
|---|---:|
| Average Precision | 0.5609 |
| ROC-AUC | 0.8751 |
| Precision | 0.7434 |
| Recall | 0.4828 |
| F1 Score | 0.5854 |
| Accuracy | 96.84% |

Confusion matrix:

| | Predicted Licit | Predicted Illicit |
|---|---:|---:|
| Actual Licit | 8,365 | 68 |
| Actual Illicit | 211 | 197 |

Accuracy should not be interpreted in isolation because the dataset is
imbalanced.

## Temporal Performance and Limitations

The model performed substantially better on validation data than on the
later chronological test data.

Performance also varied significantly across test time steps. For example,
the model detected most illicit transactions in time step 42 but missed
most illicit transactions in several later time steps.

This indicates a significant temporal generalization problem and possible
concept drift.

**This model is an experimental baseline and is not production-ready.**
Further investigation of temporal drift, feature stability, and evaluation
across future time periods is required before operational use.

## Graph Analysis

The project analyzes transaction relationships using the supplied edge list.

Graph analysis identified:
- 234,355 transaction edges.
- 84.37% of edges involved at least one unknown transaction.
- A higher observed same-label relationship rate among known transactions
  than the random-mixing reference.

The initial graph-feature ablation did not improve validation performance.
Therefore, graph-derived degree features were not included in the final
transaction-only model.

These findings describe associations, not causation.

## Explainability

SHAP was used to inspect feature contributions.

The top features by mean absolute SHAP value are available in:

`reports/step18_shap_feature_importance.csv`

Visual explanations are available in the reports directory.

SHAP explanations describe model behavior; they do not establish that a
feature causes illicit activity.

## Running the API

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API from the project root:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome/status |
| GET | `/health` | Model health |
| GET | `/model-info` | Model configuration |
| POST | `/predict` | Transaction prediction |

### Example Request

The API expects a JSON object containing all 166 model features.

See `sample_request.json` for a complete request generated from a validation
transaction.

Example response:

```json
{
  "prediction": 0,
  "classification": "Licit",
  "illicit_probability": 0.0285,
  "licit_probability": 0.9715,
  "threshold": 0.554553
}
```

The response above is an illustrative example, not a guarantee for other
transactions.

## Reproducibility

The trained model, threshold configuration, feature schema, and evaluation
reports are included in the repository.

The original dataset and processed transaction files are excluded to keep
the repository lightweight. Follow the dataset source and processing
workflow to reproduce the project.

## Disclaimer

This project is for educational and research purposes. Predictions are
probabilistic and should not be treated as proof of illicit activity or used
as the sole basis for financial, legal, or compliance decisions.
