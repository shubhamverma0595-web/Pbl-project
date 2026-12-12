# Heart Disease Prediction (BCA Project)

A simple machine learning web app that predicts the chances of heart disease from 11 medical values.
Built with Python (scikit-learn, Flask) and plain HTML / CSS / JavaScript (no frameworks).

**Website pages:** Home, Predict (form with validation, result ring, risk factors, recent predictions) and Model Performance (comparison table, ROC-AUC bars, confusion matrix, EDA graphs).

## Results (5-fold cross validation, duplicates removed)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.845 | 0.855 | 0.870 | 0.861 | 0.910 |
| Decision Tree | 0.802 | 0.823 | 0.823 | 0.821 | 0.860 |
| K-Nearest Neighbors | 0.844 | 0.855 | 0.870 | 0.861 | 0.895 |
| Random Forest | 0.866 | 0.868 | 0.896 | 0.881 | 0.925 |
| Gradient Boosting | 0.860 | 0.868 | 0.884 | 0.875 | 0.918 |
| **Stacking (used in website)** | 0.867 | 0.859 | 0.912 | 0.884 | 0.927 |

Final Stacking model on a separate test set (184 patients): accuracy 0.886, precision 0.879, recall 0.922, ROC-AUC 0.934.

## Why was Random Forest precision and ROC-AUC = 1.0 earlier? (Bug fix)

The dataset had many **duplicate rows** (272 of 1190 in `heart_disease.csv`, 93 of 193 in the backup file).
After `train_test_split`, the same patient was present in both train and test set, so the model
only had to remember the rows. This is called **data leakage** and it gave a fake score of 1.0.

What was changed:
1. Duplicate rows are removed **before** splitting the data (1190 -> 918 rows).
2. `chol = 0` and `trestbps = 0` are impossible values, so they are treated as missing and filled with the median.
3. Imputer and scaler are inside a `Pipeline`, so they learn only from training data.
4. Scores are reported with 5-fold cross validation, not only one small test split.

Also fixed in the website: the form was sending wrong codes (chest pain `0-3` and ST slope `0-2`)
but the dataset uses chest pain `1-4` and ST slope `1-3`. The form now sends the same codes as the dataset.

## Folder structure

```
heart_disease_pred/
├── app.py                  # Flask server (API + serves the website)
├── requirements.txt
├── start_server.bat        # double click to start on Windows
├── dataset/                # csv files
├── eda_plots/              # graphs made by exploratory_analysis.py
├── frontend/               # index.html, predict.html, performance.html, style.css, main.js, predict.js, performance.js
├── notebooks/              # heart_disease_pbl.ipynb
└── python_src/
    ├── train_models.py         # trains and saves the model
    ├── predict.py              # command line prediction
    ├── exploratory_analysis.py # makes the graphs
    └── saved_models/           # heart_model.joblib, metrics.json
```

## How to run

```
pip install -r requirements.txt
python python_src/train_models.py     # optional, the trained model is already included
python app.py
```
Then open http://localhost:5000 in the browser.

## Dataset columns

| Column | Meaning |
| :--- | :--- |
| age | age in years |
| sex | 1 = male, 0 = female |
| cp | chest pain type: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic |
| trestbps | resting blood pressure (mm Hg) |
| chol | cholesterol (mg/dl) |
| fbs | fasting blood sugar > 120 mg/dl (1 = yes) |
| restecg | resting ECG: 0 normal, 1 ST-T abnormality, 2 LV hypertrophy |
| thalach | maximum heart rate |
| exang | exercise induced angina (1 = yes) |
| oldpeak | ST depression |
| slope | ST slope: 1 upsloping, 2 flat, 3 downsloping |
| target | 1 = heart disease, 0 = normal |

**Note:** This is a college project and not a medical diagnosis tool.


## Sample data (Predict page)
The Predict page has two ready-made patients:
- **Positive case** - 58 yr male, typical risk profile (cp=4, chol=289, exercise angina, flat ST slope). Model gives a high disease probability.
- **Negative case** - 35 yr female, normal BP/cholesterol, high max heart rate, no angina. Model gives a very low probability.
Click a sample card, then press **Predict**.
