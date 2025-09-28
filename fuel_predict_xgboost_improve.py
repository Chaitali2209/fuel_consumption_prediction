import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
from sklearn.model_selection import KFold

# Load the data
df = pd.read_excel('P2_FTP (1).xlsx')

# Outlier removal
df = df[df['engine.Vfuel'].between(df['engine.Vfuel'].quantile(0.01), df['engine.Vfuel'].quantile(0.99))]

# Feature engineering
df['Mass_Drag_Interaction'] = df['Vehicle Mass (kg)'] * df['Rolling Drag Coefficient']
df['Axle_Velocity_Interaction'] = df['iAxle'] * df['Min. Velocity for Pure Electric (km/h)']

# Prepare features and target
categorical_features = ['Driving Cycle']
numerical_features = [
    'Vehicle Mass (kg)',
    'Rolling Drag Coefficient',
    'Min. Velocity for Pure Electric (km/h)',
    'iAxle',
    'Mass_Drag_Interaction',
    'Axle_Velocity_Interaction'
]
target = 'engine.Vfuel'

X = df[categorical_features + numerical_features]
y = df[target]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create preprocessing and modeling pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numerical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(random_state=42, objective='reg:squarederror'))
])

# Hyperparameter tuning with regularization
param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [3, 6],
    'regressor__learning_rate': [0.01, 0.1],
    'regressor__subsample': [0.8, 1.0],
    'regressor__reg_alpha': [0, 0.1],  # L1 regularization
    'regressor__reg_lambda': [1, 2]   # L2 regularization
}

# Pseudo-stratified cross-validation
y_bins = pd.qcut(y_train, q=5, duplicates='drop').cat.codes  # Fixed .codes to .cat.codes
kf = KFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    model,
    param_grid,
    cv=kf,
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

# Evaluate the best model on training and test sets
best_model = grid_search.best_estimator_

# Training set evaluation
y_train_pred = best_model.predict(X_train)
train_mse = mean_squared_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

# Test set evaluation
y_test_pred = best_model.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"Best Parameters: {grid_search.best_params_}")
print("\nTraining Metrics:")
print(f"Training Mean Squared Error (MSE): {train_mse:.4f}")
print(f"Training R² Score: {train_r2:.4f}")
print("\nTest Metrics:")
print(f"Test Mean Squared Error (MSE): {test_mse:.4f}")
print(f"Test R² Score: {test_r2:.4f}")

# Cross-validation scores
cv_scores = grid_search.cv_results_['mean_test_score']
print(f"\nCross-Validation R² Scores (5-fold): {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")

# Feature importance
ohe = best_model.named_steps['preprocessor'].named_transformers_['cat']
feature_names = ohe.get_feature_names_out(categorical_features).tolist() + numerical_features
importances = best_model.named_steps['regressor'].feature_importances_
print("\nFeature Importance:")
for feature, importance in zip(feature_names, importances):
    print(f"{feature}: {importance:.4f}")

# Interactive user input
def get_user_input():
    print("\nEnter the following values to predict fuel consumption:")
    driving_cycle = input("Driving Cycle (FTP, NEDC, or WLTP): ").strip()
    vehicle_mass = float(input("Vehicle Mass (kg): "))
    rolling_drag = float(input("Rolling Drag Coefficient: "))
    min_velocity = float(input("Min. Velocity for Pure Electric (km/h): "))
    axle_ratio = float(input("iAxle: "))
    
    # Calculate interaction terms
    mass_drag_interaction = vehicle_mass * rolling_drag
    axle_velocity_interaction = axle_ratio * min_velocity
    
    # Create DataFrame
    new_data = pd.DataFrame({
        'Driving Cycle': [driving_cycle],
        'Vehicle Mass (kg)': [vehicle_mass],
        'Rolling Drag Coefficient': [rolling_drag],
        'Min. Velocity for Pure Electric (km/h)': [min_velocity],
        'iAxle': [axle_ratio],
        'Mass_Drag_Interaction': [mass_drag_interaction],
        'Axle_Velocity_Interaction': [axle_velocity_interaction]
    })
    return new_data

# Prompt user and predict
try:
    new_data = get_user_input()
    new_prediction = best_model.predict(new_data)
    print(f"\nPredicted fuel consumption: {new_prediction[0]:.4f}")
except ValueError as e:
    print(f"Error: Please ensure numerical inputs are valid numbers. Details: {e}")
except Exception as e:
    print(f"An error occurred: {e}")