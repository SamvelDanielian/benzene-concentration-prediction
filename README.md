# Benzene Prediction from Air Quality Sensors

Regression project on the UCI Air Quality dataset: predict the benzene concentration `C6H6(GT)` (µg/m³) from low-cost sensor responses, weather variables and time-based features.

Built as a course assignment (EPAM). Everything is in one Colab notebook.

## Dataset

- **Source:** [Air Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality) (De Vito et al., 2008).
- **Content:** 9,357 hourly records from a multisensor device placed at road level in a polluted area of an Italian city, March 2004 to April 2005.
- **Columns:**
  - time: `Date`, `Time`
  - reference analyzer (true concentrations): `CO(GT)`, `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`
  - metal-oxide sensors: `PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`
  - weather: `T`, `RH`, `AH`
- **Target:** `C6H6(GT)` (benzene).

## What the notebook does

1. **Introduction:** dataset and problem statement.
2. **Loading and cleaning:** remove empty rows and columns, replace the `-200` missing-value marker with `NaN`, check duplicates.
3. **EDA:** descriptive statistics, univariate, bivariate and multivariate analysis, with a conclusion for each part.
4. **Data preparation:**
   - missing values: rows without a target are dropped, `NMHC(GT)` is dropped (too many missing values), the rest is filled with the median;
   - outliers: kept, because the other sensors confirm them;
   - feature engineering: cyclical hour features (`hour_sin`, `hour_cos`), `is_weekend`, `part_of_day`, `season`;
   - encoding: one-hot encoding of the categorical features;
   - train/test split first, then median imputation and `StandardScaler` fitted on the training data only (no data leakage).
5. **Modelling:** baseline linear regression, polynomial regression (degree 2), and Ridge and Lasso regularization on the polynomial features (alpha chosen with 5-fold cross-validation).
6. **Evaluation:** MAE, RMSE and R² with reasoning for each metric, residual analysis, feature importance (coefficients).
7. **Multicollinearity check:** correlated sensors are kept, because dropping 5 of them did not help the baseline model.
8. **Final conclusion, limitations and further steps.**

## Results (test set, 20% of the data)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline linear regression | 0.7912 | 1.0892 | 0.9794 |
| Polynomial regression (degree 2) | 0.0353 | 0.0454 | 1.0000 |
| Ridge (polynomial) | 0.0362 | 0.0464 | 1.0000 |
| Lasso (polynomial) | 0.0474 | 0.0639 | 0.9999 |

## Key findings

- The relationship between benzene and the sensor `PT08.S2(NMHC)` is curved, so the baseline linear model leaves a U-shaped pattern in the residuals and underestimates peaks. Polynomial features remove it (error about 22 times smaller).
- `PT08.S2(NMHC)` and its square explain almost everything. Lasso keeps only 13 of 230 polynomial terms, and almost all the weight is on these two.
- R² close to 1 is not a bug: the benzene vs `PT08.S2(NMHC)` plot is an almost exact curve.

## Limitations and further steps

- The split is random, and neighbouring hours are similar, so the scores can be optimistic. The sensors also drift over time.
- Next: split by time (train on earlier months, test on later ones) and compare with a tree-based model.

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Upload `AirQualityUCI.csv` and set the path in the loading cell (`/content/sample_data/AirQualityUCI.csv` in Colab).
3. Run all cells (Python 3, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`).

## Repository structure

```
.
├── README.md
├── AirQualityUCI.csv     # dataset
└── <your_notebook>.ipynb # full analysis (rename as you like)
```

## Reference

De Vito, S., Massera, E., Piga, M., Martinotto, L., Di Francia, G. (2008). On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical*, 129(2), 750-757.
