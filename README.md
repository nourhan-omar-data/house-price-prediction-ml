# House Price Prediction — Machine Learning

A regression notebook that estimates residential property sale prices from property
characteristics. Written and run in Google Colab with Python, pandas and scikit-learn.

## What the notebook does

1. Loads `house_price_regression.csv`: 1,000 rows with `Location`, `Area_m2`, `Bedrooms`,
   `Bathrooms`, `Age_Years`, `Distance_Center_km`, `Floor`, `Parking_Spaces` and the target
   `SalePrice`.
2. Explores the data (`head`, `info`, `describe`) and checks missing values per column.
3. Handles missing values: `Area_m2` and `Age_Years` filled with the column median,
   `Location` filled with the most frequent value, `Bathrooms` filled with a median.
4. Looks for outliers and impossible values with boxplots and range checks
   (`Area_m2 <= 0`, `SalePrice <= 0`, negative floors and parking spaces).
5. Splits features and target, then a 80/20 train-test split (`random_state=42`).
6. One-hot encodes `Location` with a `ColumnTransformer` and fits a `LinearRegression`.
7. Evaluates on the held-out test set and plots actual vs predicted prices.
8. Estimates the price of one new property (New Cairo, 150 m², 3 bedrooms, 2 bathrooms,
   5 years old, 3rd floor, 1 parking space, 10 km from the centre).

## Results, as printed by the notebook

| Metric | Value |
| --- | --- |
| R² on the test set | 0.9655 |
| MAE | 172,437 |
| RMSE | 235,977 |
| Estimated price for the new property | 1,981,643 EGP |

The notebook's own conclusion: a regression model that estimates residential property
prices from property characteristics, reaching an R² of 96.55% on the test data.

## What is and is not in this repository

- Included: the notebook, with its saved outputs (metrics, plots and the estimate above). It is the
  only copy of this project in her Drive and it is the run version, so nothing is missing from it.
- Not included: `house_price_regression.csv`. The notebook reads it from a local Colab path
  (`/content/house_price_regression.csv`), so either put the file next to the notebook and
  change that path, or upload it to Colab before running.
- Only one model is trained here (linear regression). No comparison against other
  regressors, no cross-validation and no hyperparameter tuning.
- One slip worth knowing about: the cell that fills missing `Bathrooms` uses the median of
  `Area_m2`, not of `Bathrooms`. It does not change the result much on this dataset, but the
  line should read `df['Bathrooms'].median()`.

## Run it

Open the notebook in Jupyter or Google Colab, add the CSV, and run the cells in order.
