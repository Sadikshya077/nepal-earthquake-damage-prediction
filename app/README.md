# Nepal Earthquake Damage Predictor (Streamlit app)

A web app that predicts how badly a building would be damaged in an earthquake like the 2015 Gorkha earthquake.

## What it does

| Tab | What you can do |
|---|---|
| 🔮 Predict a building | Enter location, age, floors, wall materials and structure; get the damage grade with probabilities, survey facts about similar buildings, and a **rebuild simulator** (what if it were rebuilt with stronger construction?) |
| 📄 Predict many (CSV) | Upload a CSV like `test_values.csv` and download predictions for every building |
| 📊 What the data shows | Charts: damage by wall material, age and region |
| 🧠 How good is the model | Scores of all models compared, confusion matrix, feature importance |
| ℹ️ About | Project summary and data citation |

## Files

```
app/
├── app.py                           # the Streamlit app (pages and layout)
├── core.py                          # prediction logic (feature engineering, predictions)
├── requirements.txt
├── earthquake_damage_model.joblib   # made by the notebook (Section 10)
└── app_assets.joblib                # made by the notebook (Section 10)
```

## Step 1: the two model files

This folder **already includes a trained model** (tuned gradient boosting, micro-F1 0.754), made with
scikit-learn 1.9.1, so the app works straight away (`requirements.txt` pins that version).

To use your own model instead, run the notebook all the way through (Google Colab is fine). At the end it saves
`earthquake_damage_model.joblib` and `app_assets.joblib`. In Colab, download them from the 📁 panel
(right-click → Download) and put them in this folder, replacing the ones already here.

## Step 2: run the app on your computer

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

> **Version tip:** a model file must be loaded with the same scikit-learn (and LightGBM) version that
> created it. If you replace the included model with one trained in Colab, run
> `import sklearn, lightgbm; print(sklearn.__version__, lightgbm.__version__)` there and put those exact
> versions in `requirements.txt` (e.g. `scikit-learn==1.6.1`, `lightgbm==4.5.0`).

## Step 3 (optional): put it online for free

1. Push this repository to GitHub (the `.gitignore` already keeps the CSV data files out).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, choose your repository,
   and set the main file path to `app/app.py`.
3. In a few minutes you get a public link you can show in your presentation.
