# Used Car Price Prediction using Stacking Regressor

An end-to-end **supervised machine learning regression project** that predicts the resale value of a used car using its specifications, brand, structural attributes and usage history. The solution implements a Level-0 ensemble of Random Forest, Gradient Boosting and XGBoost, combined by a Level-1 Ridge Regression meta-model.

## Problem Statement

Used car prices depend on multiple interacting factors, including age, mileage, brand equity, vehicle specifications and condition. For example, a premium brand may depreciate differently from a budget brand, and the effect of age may depend on distance driven and other specifications. This makes manual valuation difficult for sellers and dealerships.

The objective is to learn the nonlinear relationships in the CarDekho dataset and construct an advanced **Stacking Regressor**. The ensemble combines bagging and boosting estimators through a regularized meta-regressor to estimate continuous selling prices.

## Project Overview

| Item | Description |
|---|---|
| Machine learning type | Supervised learning |
| Problem type | Regression |
| Main model | Scikit-learn StackingRegressor |
| Level-0 base models | Random Forest, Gradient Boosting and XGBoost |
| Level-1 meta-model | Ridge Regression |
| Target variable | `selling_price` |
| Target transformation | log1p during training, expm1 for prediction |
| Stacking cross-validation | 5-fold GroupKFold |
| Evaluation metrics | MAE, RMSE and R² |

## Dataset

The project uses the supplied CarDekho dataset, `cardekho_imputated.csv`.

| Dataset detail | Value |
|---|---:|
| Original records | 15,411 |
| Original columns | 14 |
| Missing values in supplied CSV | 0 |
| Duplicate records removed after excluding redundant columns | 167 |
| Invalid zero-seat records | 2 |
| Records after cleaning | 15,244 |
| Unique input-profile groups | 13,995 |
| Original model input features | 11 |
| Training records | 12,183 |
| Held-out testing records | 3,061 |

Prices are interpreted in Indian rupees (INR), consistent with the CarDekho dataset convention. The CSV itself does not contain currency or explicit mileage/engine/power unit metadata.

### Features

| Column | Description |
|---|---|
| `brand`, `model` | Manufacturer and model |
| `vehicle_age` | Age of the vehicle in years |
| `km_driven` | Distance driven in kilometres |
| `seller_type` | Individual, dealer or trustmark dealer |
| `fuel_type` | Petrol, diesel, CNG, LPG or electric |
| `transmission_type` | Manual or automatic |
| `mileage` | Reported fuel-efficiency value |
| `engine` | Reported engine capacity |
| `max_power` | Reported maximum power |
| `seats` | Seating capacity |
| `selling_price` | Actual selling price (target) |

The exported row index (`Unnamed: 0`) and redundant full `car_name` are removed from model inputs.

## Technologies Used

- Python and Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Joblib and Threadpoolctl

## Project Workflow

1. Load the CSV and inspect dimensions, data types, missing values and descriptive statistics.
2. Remove the redundant index and car name, remove exact duplicate feature-and-price records, and convert zero-seat values to missing.
3. Perform exploratory data analysis of selling prices, vehicle age, distance driven, brand, fuel type and correlations.
4. Group identical feature profiles and create an approximately 80/20 group-aware training-test split.
5. Precompute five group-aware folds inside the training partition.
6. Construct base-model preprocessing pipelines with median numerical imputation, categorical imputation and one-hot encoding.
7. Train the Random Forest, Gradient Boosting and XGBoost base learners on log-transformed prices and generate out-of-fold predictions.
8. Train the Level-1 standardized Ridge Regression model on the three out-of-fold prediction columns.
9. Evaluate the fitted stack and individual base learners on the independent test set in original price units.
10. Analyze performance by price segment, interpret the meta-model and ensemble features, predict an unseen car's price, and optionally export the model.

## Stacking Regressor Architecture

Stacked generalization is an ensemble learning method in which a second-level model learns to combine the predictions of different first-level models. Unlike voting, the combination is learned from training data rather than set to a fixed average.

```text
                     Used car input features
                              |
          +-------------------+-------------------+
          |                   |                   |
    Random Forest      Gradient Boosting       XGBoost
          |                   |                   |
          +-------------------+-------------------+
                              |
                    Out-of-fold log predictions
                              |
                  StandardScaler + Ridge Regression
                              |
                   Inverse log transformation
                              |
                      Predicted selling price
```

### Level-0 Base Learners

| Model | Learning approach | Fixed model settings |
|---|---|---|
| Random Forest | Bagging: averages multiple bootstrap-trained decision trees | 100 trees, max depth 18, min leaf samples 2, max_features 0.75 |
| Gradient Boosting | Boosting: sequentially reduces residual errors | 300 trees, max depth 4, learning rate 0.05, min leaf samples 4, subsample 0.85 |
| XGBoost | Regularized gradient boosting | 350 trees, max depth 5, learning rate 0.055, min_child_weight 3, subsample 0.90, colsample_bytree 0.85, reg_lambda 3 |

### Level-1 Meta-Regressor

Ridge Regression is a linear regression model with L2 regularization. It combines the three standardized base-model log-price predictions and penalizes large coefficients to improve stability.

```text
Predicted log-price = intercept + w1 × z1 + w2 × z2 + w3 × z3
Predicted selling price = expm1(predicted log-price)
```

Each z is a standardized base-model log-price prediction. Unlike voting weights, Ridge coefficients are not constrained to be positive or sum to one. The final meta-model uses Ridge alpha = 1.0 with a StandardScaler. The architecture and hyperparameters are fixed in advance rather than exhaustively selected on the test data.

### Out-of-fold training (leakage prevention)

StackingRegressor uses the precomputed group-aware folds to independently fit each base learner and preprocessing pipeline on four folds and generate predictions for the remaining fold.

| Fold | Base-model fitting rows | Out-of-fold prediction rows |
|---|---:|---:|
| 1 | 9,746 | 2,437 |
| 2 | 9,746 | 2,437 |
| 3 | 9,746 | 2,437 |
| 4 | 9,747 | 2,436 |
| 5 | 9,747 | 2,436 |

Each training observation receives exactly one out-of-fold prediction per base model, resulting in a 12,183 × 3 meta-feature matrix. Ridge learns from this matrix, not from in-sample base-model predictions. The base learners are also refitted on all training rows for inference. No test rows enter preprocessing fitting, base training or meta-model training.

### Log-price transformation

The selling-price distribution is highly right-skewed. Training on log(1 + price) is a deliberate modeling choice to reduce the dominance of unusually expensive vehicles. The complete model applies expm1 to return original price predictions. All MAE, RMSE and R² results below use original INR prices. Negative predicted prices are clipped to zero.

## Model Performance

The following results were obtained by executing the notebook on the supplied dataset.

| Model / evaluation split | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Median baseline (test) | ₹400,901.05 | ₹1,135,994.37 | -0.0333 |
| Random Forest (test) | ₹107,393.51 | ₹597,099.96 | 0.7145 |
| Gradient Boosting (test) | ₹109,434.52 | ₹589,416.62 | 0.7218 |
| XGBoost (test) | ₹106,980.21 | ₹625,562.76 | 0.6867 |
| Stacking (test) | ₹105,106.50 | ₹612,898.01 | 0.6992 |
| Stacking (train) | ₹75,573.60 | ₹168,769.85 | 0.9586 |

- **MAE:** Average absolute difference between actual and predicted prices.
- **RMSE:** Root mean squared error, which penalizes large errors more heavily.
- **R²:** Coefficient of determination; a value closer to 1 indicates more price variation is explained relative to a mean-price reference. It is not classification accuracy.

The stacking model achieved a test R² of **0.6992** and reduced test RMSE by **46.05%** over the median baseline.

The lowest observed test RMSE among the compared models was achieved by **Gradient Boosting (test)**. This test comparison is reported after training rather than used to retune the ensemble.

### Price-segment error analysis

The threshold uses the training-data 90th percentile (₹1,400,000.00).

| Price segment | Test records | MAE | RMSE | Share of squared error |
|---|---:|---:|---:|---:|
| At or below training 90th percentile | 2,804 | ₹65,092.25 | ₹97,075.92 | 2.30% |
| Above training 90th percentile | 257 | ₹541,682.23 | ₹2,090,763.50 | 97.70% |

The largest-error vehicle had an actual price of ₹39,500,000.00 and a prediction of ₹8,642,364.81. That single record accounts for **82.81%** of total squared test error. This helps explain the difference between typical errors and the larger overall RMSE. All valid records remain in the headline evaluation.

## Interpretation

### Ridge meta-regressor coefficients

| Base learner | Standardized log-input coefficient | Equivalent original log-input coefficient |
|---|---:|---:|
| Random Forest | 0.2353 | 0.3539 |
| Gradient Boosting | -0.0101 | -0.0153 |
| XGBoost | 0.4420 | 0.6656 |

These are learned coefficients for combining predictions, not feature importances or normalized voting weights.

### Feature importance

The notebook also computes permutation importance for the original input variables using a reproducible test subset of up to 600 records and two repetitions. The most influential features in this diagnostic include **max_power, vehicle_age, engine, km_driven**. This is a model-behavior diagnostic; it is not a causal relationship or part of model selection.

## Visualizations Included

- Selling price and log-price distributions
- Vehicle age and distance driven versus selling price
- Brand frequencies and fuel-type price comparison
- Correlation heatmap
- Group-aware out-of-fold stacking process
- Individual and stacking model performance comparison
- Actual versus predicted prices
- Residual analysis and price-segment diagnostics
- Ridge meta-model coefficient chart
- Ensemble permutation feature importance

## Sample Prediction

| Model | Predicted selling price |
|---|---:|
| Random Forest | ₹312,593.26 |
| Gradient Boosting | ₹275,454.09 |
| XGBoost | ₹277,242.62 |
| **Final Stacking Regressor** | **₹288,318.91** |
| Actual price | ₹350,000.00 |
| Absolute stacking error | ₹61,681.09 |

The example uses a held-out test record and is not a substitute for aggregate test metrics.

## Repository Structure

```text
Used-Car-Price-Prediction-Stacking/
├── Used_Car_Price_Prediction_Stacking_Regressor.ipynb
├── cardekho_imputated(2).csv
└── README.md
```

The notebook also accepts the simplified filename `cardekho_imputated.csv`. Place the original dataset beside the notebook.

## Installation and Usage

### 1. Install the dependencies

```bash
python -m pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2,<2" "xgboost>=2.1,<4" joblib threadpoolctl jupyter
```

The notebook was tested with Python 3.12.16, Scikit-learn 1.8.0 and XGBoost 3.5.0. Minor results differences may occur across versions.

### 2. Run the notebook

```bash
jupyter notebook
```

Open `Used_Car_Price_Prediction_Stacking_Regressor.ipynb` and select **Run All**. Training may take longer than a single regressor because the base pipelines are fitted repeatedly for the five OOF folds.

### 3. Optional model export

Running the final export cell generates:

- `used_car_stacking_regressor.joblib` — fitted base model pipelines, Ridge Regression meta-model and inverse price transformation.
- `used_car_stacking_features.json` — required input features and model conventions.

These are generated outputs, not required inputs. For prediction, apply `prepare_inputs()` to select the columns and replace zero seats with a missing value, then call the fitted pipeline and clip negative prices to zero. Only load trusted Joblib files.

## Limitations and Future Improvements

- The supplied CSV is already imputed; the original imputation process cannot be verified.
- No verified vehicle IDs are available, so grouping by identical feature profiles cannot identify all repeated physical cars.
- High-priced luxury vehicles can have much larger errors, and log-price training may underpredict extremes.
- Fixed model hyperparameters have not been comprehensively optimized.
- Stacking can be computationally expensive and is not guaranteed to outperform every base model.
- The internal group-held-out evaluation does not establish performance on future market prices or external datasets.

Future work could include group-aware nested cross-validation, more extensive tuning, newer sales data, verified vehicle IDs, condition and service-history details, geographic information, alternate meta-models and calibrated prediction intervals.

## Conclusion

The project demonstrates a complete Stacking Regression strategy using Random Forest, Gradient Boosting and XGBoost as base learners, and Ridge Regression as the meta-model. The final stack achieves a test R² of **0.6992** and RMSE of **₹612,898.01**. It substantially outperforms the median baseline on this historical dataset, although rare high-priced vehicles remain challenging and external validation is needed for deployment.
