# Water Quality Prediction and Analysis


An end-to-end machine learning workflow that cleans water-quality data, trains three classification models, and compares how well they predict whether a water sample is potable.

> **Disclaimer:** This is an educational screening project. Predictions are not proof that water is safe to drink and cannot replace certified laboratory testing.

## Problem

Water quality depends on many chemical and physical measurements working together, and raw spreadsheets don't show how they relate to potability. The data is also messy: missing values and uneven class counts. The goal is to clean the data, train classifiers, and measure how accurately they predict the `Potability` label (0 = non-potable, 1 = potable).

## Dataset

`water_potability.csv`: 3,276 samples × 10 columns.

| Type | Columns |
| --- | --- |
| Features (9) | `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity` |
| Target | `Potability` (0 or 1) |

- Missing values: Sulfate 781, ph 491, Trihalomethanes 162. Duplicate rows: 0.
- Class balance: 1,998 non-potable (61%) vs 1,278 potable (39%).

## Workflow

1. **Explore & clean:** inspect shape, missing values, duplicates and class counts.
2. **Visualize:** class balance, feature distributions, correlation heatmap.
3. **Split & prepare:** 80/20 stratified split (`random_state=42`) done *before* imputation or scaling to avoid leakage; median imputation and scaling live inside scikit-learn `Pipeline`s.
4. **Train:** Logistic Regression, Decision Tree, Random Forest (300 trees), all with `class_weight="balanced"`.
5. **Evaluate:** accuracy, precision, recall, F1-score and confusion matrices on the held-out test set (656 samples); the best model is chosen by F1.
6. **Interpret & save:** Random Forest feature importance, a sample prediction, and every pipeline saved as `.joblib`.

## Results (test set, 656 samples)

| Model | Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| **Random Forest** | 0.649 | 0.569 | 0.418 | **0.482** |
| Decision Tree | 0.595 | 0.480 | 0.461 | 0.470 |
| Logistic Regression | 0.524 | 0.415 | 0.531 | 0.466 |

- Random Forest has the best F1, but all models are modest; recall stays at or below 0.53.
- All features are weakly correlated with `Potability` (|r| ≤ 0.03); strongest pair is Solids–Sulfate (0.17).
- Top Random Forest importances: pH 0.131, Sulfate 0.125, Hardness 0.120 (all nine fall between 0.096 and 0.131). Importance is not causation.

## Repository contents

| File | Description |
| --- | --- |
| `Water_Quality_Prediction_Project.ipynb` | Documented notebook with the full workflow |
| `water_potability.csv` | Input dataset |
| `logistic_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib` | Saved model pipelines |
| `model_comparison_results.csv` | Test-set comparison table |
| `Water_Quality_Prediction_Process_Style.pptx` | Project presentation |

## Getting started

**Requirements:** Python 3.9+, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, and Jupyter (or Google Colab).

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook Water_Quality_Prediction_Project.ipynb
```

Keep `water_potability.csv` next to the notebook (or update the path in the first cell), then run all cells.

### Using a saved model

```python
import joblib, pandas as pd

model = joblib.load("random_forest.joblib")
sample = pd.read_csv("water_potability.csv").drop(columns=["Potability"]).iloc[[0]]
print(model.predict(sample)[0])  # 0 = non-potable, 1 = potable
```

## Future scope

- Richer data from more sources and regions
- Hyperparameter tuning, cross-validation, and imbalance techniques such as SMOTE
- Explainability with SHAP or permutation importance
- A web or mobile app for entering readings and getting a screening result
- Live IoT sensor feeds for continuous monitoring
  
