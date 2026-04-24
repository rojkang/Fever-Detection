# Fever Detection from Infrared Thermography Data

A machine learning project that predicts oral body temperature and classifies fever from infrared thermography sensor readings, built as part of my Machine Learning module at Goldsmiths, University of London.

---

## What it does

Using a real-world dataset of infrared facial temperature readings, this project tackles two tasks:

- **Regression** — predicting exact oral temperature (fast mode and monitor mode) from infrared sensor features
- **Classification** — detecting whether a person has a fever (≥ 37.5°C threshold)

---

## Dataset

**Infrared Thermography Temperature Dataset** from the UCI Machine Learning Repository  
- Fetched directly via `ucimlrepo` (dataset ID: 925)
- Features include infrared readings from different facial regions, plus environmental variables (ambient temperature, humidity, distance)
- Target variables: `aveOralF` (fast mode oral temp) and `aveOralM` (monitor mode oral temp)

---

## Models Used

### Regression (predicting temperature)
| Model | Target | R² Score |
|-------|--------|----------|
| Linear Regression | aveOralF | ~0.52 |
| Random Forest | aveOralF | ~0.54 |
| Linear Regression | aveOralM | ~0.74 |
| Random Forest | aveOralM | ~0.73 |

### Classification (detecting fever)
| Model | Target | Accuracy | ROC AUC |
|-------|--------|----------|---------|
| Logistic Regression | FeverF | ~97.5% | ~0.98 |
| Random Forest | FeverF | ~97.0% | ~0.99 |
| Logistic Regression | FeverM | ~97.1% | ~0.98 |
| Random Forest | FeverM | ~96.7% | ~0.97 |

---

## Key Findings

- Monitor-mode temperature (`aveOralM`) was significantly easier to predict than fast-mode (`aveOralF`), achieving R² of 0.74 with Linear Regression
- Both classification models performed strongly, with ROC AUC scores of 0.97–0.99 indicating excellent separation between fever and non-fever cases
- Feature importance analysis showed that direct infrared facial measurements (e.g. `T_RC1`, `T_FH`, `T_LC`) were the strongest predictors — consistent with the nature of the data
- The dataset is class-imbalanced (few fever cases), which impacted recall more than precision — a known challenge in medical screening tasks

---

## Pipeline

1. Exploratory data analysis (distribution plots, correlation heatmap)
2. Missing value imputation (median fill for `Distance`)
3. One-hot encoding of categorical variables (Gender, Age, Ethnicity)
4. Feature scaling with `StandardScaler`
5. Train/test split (80/20)
6. Model training and evaluation
7. Feature importance visualisation

---

## Evaluation Metrics Used

- Regression: MAE, MSE, RMSE, R²
- Classification: Accuracy, Precision, Recall, F1-score, ROC AUC, Confusion Matrix

---

## How to Run

1. Clone the repo and open the notebook in Jupyter
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Run all cells top to bottom — the dataset downloads automatically via `ucimlrepo`

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
ucimlrepo
```

---

## Technologies

Python · Scikit-learn · Pandas · NumPy · Seaborn · Matplotlib · Jupyter Notebook
