# Car Price Prediction

Predicting car prices from specifications with scikit-learn, using the Kaggle [Cars Datasets (2025)](https://www.kaggle.com/datasets/abdulmalik1518/cars-datasets-2025) (1,218 rows before cleaning).

## Results

Tuned Random Forest, trained on `log1p(price)`:

| Metric | Score |
|---|---|
| Cross-validation R² (5-fold, training set) | 0.920 |
| Test R² (20% hold-out) | 0.952 |
| Median absolute percentage error (test) | 9.0% |

R² values are on the log price scale. The most important features were horsepower, torque, acceleration and brand.

## Data cleaning

- Removed units, symbols and commas from numeric columns, and averaged ranges such as `70-85 hp`.
- Split engine size (cc) and battery capacity (kWh) into separate columns.
- Grouped inconsistent fuel labels and unified the case of brand names.
- Fixed one misplaced engine value, set incomparable torque values (above 5,000 Nm) to missing, and removed Volvo trucks.

## Method

1. Preprocessing in a `Pipeline`: median imputation and scaling for numbers, one-hot encoding for brand and fuel.
2. Compared Ridge regression with Random Forest using cross-validation.
3. Tuned the Random Forest with `RandomizedSearchCV`.

## Limitations

- Errors are large for some performance cars, such as the Ferrari 812 GTS (predicted at about three times the listed price).
- Similar trims of the same car can appear in both training and test data, so scores may be optimistic.
- The test set was checked more than once during development.
- The features do not capture rarity or limited production.

## Usage

```python
import joblib
import numpy as np

model = joblib.load('car_price_model.pkl')
price = np.expm1(model.predict(X_new))
```

`X_new` is a DataFrame with the columns `cc`, `kwh`, `hp`, `speed`, `accel`, `torque`, `seats`, `Company Names` (uppercase) and `fuel`.

Load the model with the same scikit-learn version used to train it. Only load `.pkl` files from sources you trust.
