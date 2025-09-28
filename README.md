# Fuel Consumption Prediction Models

This repository contains four Python scripts for predicting vehicle fuel consumption (`engine.Vfuel`) using data from `P2_FTP (1).xlsx`. The models use machine learning techniques to predict fuel consumption based on features like `Driving Cycle`, `Vehicle Mass (kg)`, `Rolling Drag Coefficient`, `Min. Velocity for Pure Electric (km/h)`, and `iAxle`. Below is a summary of each model, the improvements made in subsequent versions, and a conclusion on the best model based on performance metrics.

## Dataset
- **File**: `P2_FTP (1).xlsx`
- **Features**:
  - Categorical: `Driving Cycle` (FTP, NEDC, WLTP)
  - Numerical: `Vehicle Mass (kg)`, `Rolling Drag Coefficient`, `Min. Velocity for Pure Electric (km/h)`, `iAxle`
- **Target**: `engine.Vfuel` (fuel consumption)
- **Preprocessing**: All models split data into 80% training and 20% testing sets with `random_state=42`.

## Models

### 1. fuel_prediction_rf_regressor.py
**Description**:
- **Algorithm**: Random Forest Regressor
- **Features Used**: `Driving Cycle`, `Vehicle Mass (kg)`, `Rolling Drag Coefficient`, `Min. Velocity for Pure Electric (km/h)`, `iAxle`
- **Preprocessing**:
  - One-hot encoding for `Driving Cycle` using `OneHotEncoder`.
  - Numerical features passed through without scaling (Random Forest doesn’t require scaling).
- **Model Configuration**: Basic Random Forest with `n_estimators=100`, `random_state=42`.
- **Evaluation**: Test set Mean Squared Error (MSE) and R² Score.
- **User Input**: Predicts fuel consumption for a hardcoded example input (FTP, 1400, 0.012, 40, 3.0).
- **Results**:
  - Test MSE: 0.3761
  - Test R²: 0.6921
  - Predicted Fuel Consumption: 4.8952

**Limitations**:
- No hyperparameter tuning, leading to suboptimal performance.
- No feature engineering to capture complex relationships.
- No cross-validation to assess generalization.
- Hardcoded input limits interactivity.

### 2. fuel_prediction_rf_regressor_improved.py
**Description**:
- **Algorithm**: Random Forest Regressor with hyperparameter tuning and feature engineering.
- **Improvements Over Previous**:
  - **Feature Engineering**: Added `Mass_Drag_Interaction` (`Vehicle Mass × Rolling Drag Coefficient`) to capture combined effects.
  - **Hyperparameter Tuning**: Used `GridSearchCV` to tune `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.
  - **Cross-Validation**: 5-fold cross-validation to evaluate model robustness.
  - **User Input**: Added interactive input for `Driving Cycle`, `Vehicle Mass`, `Rolling Drag Coefficient`, `Min. Velocity for Pure Electric`, and `iAxle`.
- **Features Used**: Same as previous, plus `Mass_Drag_Interaction`.
- **Preprocessing**: Same as previous (one-hot encoding for categorical, passthrough for numerical).
- **Model Configuration**: Random Forest with tuned parameters via `GridSearchCV`.
- **Evaluation**: Test MSE, Test R², and Cross-Validation R².
- **Results**:
  - Test MSE: 0.2788
  - Test R²: 0.7717
  - Cross-Validation R²: 0.7084 (±0.0266)
  - Predicted Fuel Consumption: 4.4112

**Improvements**:
- Lower MSE (0.2788 vs. 0.3761) and higher R² (0.7717 vs. 0.6921) due to tuning and feature engineering.
- Cross-validation provides insight into generalization.
- Interactive input enhances usability.
- **Limitations**: Still uses Random Forest, which may not capture complex patterns as well as gradient boosting. No regularization or outlier handling.

### 3. fuel_predict_xgboost.py
**Description**:
- **Algorithm**: XGBoost Regressor
- **Improvements Over Previous**:
  - **Algorithm Upgrade**: Switched to XGBoost, a gradient boosting algorithm that often outperforms Random Forest for structured data.
  - **Feature Scaling**: Added `StandardScaler` for numerical features, as XGBoost benefits from scaling.
  - **Feature Engineering**: Retained `Mass_Drag_Interaction`.
  - **Hyperparameter Tuning**: Tuned `n_estimators`, `max_depth`, `learning_rate`, and `subsample` using `GridSearchCV`.
  - **Feature Importance**: Added output of feature importance scores.
- **Features Used**: Same as `fuel_prediction_rf_regressor_improved.py`.
- **Preprocessing**: One-hot encoding for `Driving Cycle`, `StandardScaler` for numerical features.
- **Model Configuration**: XGBoost with tuned parameters.
- **Evaluation**: Test MSE, Test R², Cross-Validation R², and feature importance.
- **Results**:
  - Test MSE: 0.0949
  - Test R²: 0.9223
  - Cross-Validation R²: 0.5946 (±0.2501)
  - Predicted Fuel Consumption: 4.4922

**Improvements**:
- Significant reduction in MSE (0.0949 vs. 0.2788) and increase in R² (0.9223 vs. 0.7717) due to XGBoost’s superior ability to model non-linear relationships.
- Feature importance highlights key drivers (e.g., `Mass_Drag_Interaction`).
- **Limitations**: High cross-validation standard deviation (±0.2501) suggests potential overfitting or data variability. No outlier handling or advanced feature engineering.

### 4. fuel_predict_xgboost_improve.py
**Description**:
- **Algorithm**: XGBoost Regressor with enhanced regularization and feature engineering.
- **Improvements Over Previous**:
  - **Outlier Removal**: Removed extreme `engine.Vfuel` values using 1st and 99th percentiles.
  - **Additional Feature Engineering**: Added `Axle_Velocity_Interaction` (`iAxle × Min. Velocity for Pure Electric`) to capture more interactions.
  - **Regularization**: Included `reg_alpha` (L1) and `reg_lambda` (L2) in `GridSearchCV` to reduce overfitting.
  - **Pseudo-Stratified Cross-Validation**: Used binned target variable (`pd.qcut`) to approximate stratification for regression.
  - **Training Metrics**: Added training MSE and R² to diagnose overfitting.
- **Features Used**: Same as previous, plus `Axle_Velocity_Interaction`.
- **Preprocessing**: Same as `fuel_predict_xgboost.py`.
- **Model Configuration**: XGBoost with tuned parameters, including regularization.
- **Evaluation**: Training MSE, Training R², Test MSE, Test R², Cross-Validation R², and feature importance.
- **Results**:
  - Training MSE: 0.0002
  - Training R²: 0.9999
  - Test MSE: 0.0181
  - Test R²: 0.9868
  - Cross-Validation R²: 0.8258 (±0.1679)
  - Predicted Fuel Consumption: 4.3041

**Improvements**:
- Drastic reduction in Test MSE (0.0181 vs. 0.0949) and increase in Test R² (0.9868 vs. 0.9223) due to outlier removal and additional interaction term.
- Improved Cross-Validation R² (0.8258 vs. 0.5946) and lower standard deviation (±0.1679 vs. ±0.2501) indicate better generalization.
- Training metrics reveal potential overfitting (Training R²: 0.9999), but test performance is excellent.
- Feature importance shows `Axle_Velocity_Interaction` (0.3417) as a key driver.

**Limitations**:
- Overfitting indicated by near-perfect Training R² (0.9999) vs. Test R² (0.9868) and CV R² (0.8258).
- Cross-validation variability (±0.1679) suggests possible data imbalance or heterogeneity.

## Best Model
`fuel_predict_xgboost_improve.py`
- **Reason**: Achieves the highest Test R² (0.9868) and lowest Test MSE (0.0181), indicating exceptional predictive accuracy. The Cross-Validation R² (0.8258) is significantly better than previous models, and the standard deviation (±0.1679) is lower, showing improved generalization.
- **Key Strengths**:
  - XGBoost’s gradient boosting captures complex patterns.
  - Outlier removal reduces noise.
  - Interaction terms (`Mass_Drag_Interaction`, `Axle_Velocity_Interaction`) enhance model performance.
  - Regularization and hyperparameter tuning optimize fit.
- **Considerations**: Overfitting (Training R²: 0.9999) suggests further regularization or simpler models (e.g., lower `max_depth`) could be explored. Data imbalance in `Driving Cycle` may require stratification.

## How to Run
1. **Environment**: Google Colab with Python 3.12.
2. **Dependencies**:
   ```bash
   !pip install pandas numpy scikit-learn xgboost
3. **Upload Data**:
    from google.colab import files
    uploaded = files.upload()  # Upload P2_FTP (1).xlsx

4. **Run Script**:

    Copy the desired script into a Colab cell.
    Run to train the model, view metrics, and predict fuel consumption via user input.