# 🏠 Nepal Earthquake Building Damage Prediction

Predicting how badly a building was damaged in the **2015 Gorkha earthquake (M7.8)** from its location, age, size, materials and structure, using machine learning on about 260,000 surveyed buildings.

*Machine learning project for the Broadway Infosys Certificate in Data Science.*

## Results

| Model | Micro-F1 | Macro-F1 | Model file |
|---|---|---|---|
| Ensemble (tuned gradient boosting + Random Forest) | **0.755** | 0.707 | ~430 MB |
| **Tuned gradient boosting (final model)** | 0.754 | **0.707** | 9.5 MB |
| Random Forest | 0.752 | 0.700 | 411 MB |
| Gradient boosting | 0.751 | 0.703 | |
| Logistic Regression (baseline) | 0.740 | 0.677 | |
| Gradient boosting, class-weighted | 0.707 | 0.682 | |

Scores are on a 20% hold-out set (52,121 buildings never seen during training). The tuned gradient boosting model was chosen as the final model: it is almost as accurate as the ensemble at about 1/45 of the size, which makes it practical for the web app.

![Model comparison](images/model_comparison.png)

## Key findings

- **Location matters most.** The share of buildings almost destroyed ranges from 9% to 81% between regions.
- **Wall materials matter.** About 38–47% of stone-and-mud and stone-flag buildings were almost destroyed, against about 2% of engineered reinforced-concrete buildings.
- **Older buildings were damaged more.** About 21% of buildings up to 5 years old had only low damage, against under 2% of those over 50 years.
- **The model's mistakes are mostly between neighbouring grades.** Low and Destruction are rarely confused.

| | |
|---|---|
| ![Damage by material](images/damage_by_material.png) | ![Damage by age](images/damage_by_age.png) |
| ![Confusion matrix](images/confusion_matrix.png) | ![Feature importance](images/feature_importance.png) |

## Web app

A Streamlit app to predict a single building's damage, with example buildings and a **rebuild simulator** (what if this building were rebuilt with stronger construction?). It also predicts whole CSV files and shows the charts and model scores.

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

See [`app/README.md`](app/README.md) for details and free deployment on Streamlit Community Cloud.

## Repository structure

```
├── notebook/
│   └── Nepal_Earthquake_Damage_Prediction.ipynb   # full analysis: EDA → preprocessing → models → evaluation
├── app/
│   ├── app.py                       # Streamlit web app
│   ├── core.py                      # feature engineering + prediction logic
│   ├── earthquake_damage_model.joblib
│   ├── app_assets.joblib            # summary statistics used by the app (no raw data)
│   └── requirements.txt
└── images/                          # charts used in this README
```

## Method

1. **EDA:** damage by age, floors, materials, foundation and roof type, and region.
2. **Preprocessing:** target encoding for the 3 location levels (up to 11,595 IDs, cross-fitted to avoid leakage), one-hot encoding for the categories, scaling for the numbers, all inside a scikit-learn `Pipeline`.
3. **Feature engineering:** an unknown-age flag, number of wall materials, area and height per floor, and the number of buildings per area.
4. **Models:** Logistic Regression, Random Forest and gradient boosting (LightGBM, or scikit-learn's `HistGradientBoostingClassifier` when LightGBM isn't installed), plus class weighting, tuning with early stopping, and a soft-voting ensemble.
5. **Evaluation:** micro-F1 (the competition metric), macro-F1, a confusion matrix, and permutation feature importance.

## Data

The data comes from the DrivenData competition [Richter's Predictor: Modeling Earthquake Damage](https://www.drivendata.org/competitions/57/nepal-earthquake/). **The data files are not included in this repository**, because the competition rules don't allow redistributing them. To run the notebook:

1. Create a free DrivenData account, join the competition, and download `train_values.csv`, `train_labels.csv` and, optionally, `test_values.csv`.
2. Put them in the same folder as the notebook (or upload them to Google Colab), then run all cells.

> DrivenData. (2019). *Richter's Predictor: Modeling Earthquake Damage.* Retrieved December 10, 2026 from https://www.drivendata.org/competitions/57/nepal-earthquake.

## Limitations

Place names and construction types are anonymised in the data, and soil and distance-to-epicentre data aren't available. The model describes the 2015 event and is a learning project, **not** a substitute for a structural engineer's inspection.
