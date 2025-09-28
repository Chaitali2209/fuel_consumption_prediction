import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load the data (assuming Excel file is uploaded in Colab)
df = pd.read_excel('P2_FTP (1).xlsx')

# Feature engineering
# Add interaction term: Vehicle Mass × Rolling Drag Coefficient
df['Mass_Drag_Interaction'] = df['Vehicle Mass (kg)'] * df['Rolling Drag Coefficient']

# Preparing features and target
categorical_features = ['Driving Cycle']
numerical_features = [
    'Vehicle Mass (kg)',
    'Rolling Drag Coefficient',
    'Min. Velocity for Pure Electric (km/h)',
    'iAxle',
    'Mass_Drag_Interaction'
]
target = 'engine.Vfuel'

X = df[categorical_features + numerical_features]
y = df[target]

# Spliting the data into training and testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Creating a preprocessing and modeling pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numerical_features)  # Scale numerical features for XGBoost
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(random_state=42, objective='reg:squarederror'))
])

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [3, 6],
    'regressor__learning_rate': [0.01, 0.1],
    'regressor__subsample': [0.8, 1.0]
}
grid_search = GridSearchCV(
    model,
    param_grid,
    cv=5,  # 5-fold cross-validation
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

# Get the best model and evaluate on test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")

# Cross-validation scores
cv_scores = grid_search.cv_results_['mean_test_score']
print(f"Cross-Validation R² Scores (5-fold): {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")

# Feature importance
# Get feature names after one-hot encoding
ohe = best_model.named_steps['preprocessor'].named_transformers_['cat']
feature_names = ohe.get_feature_names_out(categorical_features).tolist() + numerical_features
importances = best_model.named_steps['regressor'].feature_importances_
print("\nFeature Importance:")
for feature, importance in zip(feature_names, importances):
    print(f"{feature}: {importance:.4f}")

# Interactive user input for predictions
def get_user_input():
    print("\nEnter the following values to predict fuel consumption:")
    driving_cycle = input("Driving Cycle (FTP, NEDC, or WLTP): ").strip()
    vehicle_mass = float(input("Vehicle Mass (kg): "))
    rolling_drag = float(input("Rolling Drag Coefficient: "))
    min_velocity = float(input("Min. Velocity for Pure Electric (km/h): "))
    axle_ratio = float(input("iAxle: "))
    
    # Calculate interaction term
    mass_drag_interaction = vehicle_mass * rolling_drag
    
    # Create DataFrame for prediction
    new_data = pd.DataFrame({
        'Driving Cycle': [driving_cycle],
        'Vehicle Mass (kg)': [vehicle_mass],
        'Rolling Drag Coefficient': [rolling_drag],
        'Min. Velocity for Pure Electric (km/h)': [min_velocity],
        'iAxle': [axle_ratio],
        'Mass_Drag_Interaction': [mass_drag_interaction]
    })
    return new_data

# Prompting user and predicting fuel consumption
try:
    new_data = get_user_input()
    new_prediction = best_model.predict(new_data)
    print(f"\nPredicted fuel consumption: {new_prediction[0]:.4f}")
except ValueError as e:
    print(f"Error: Please ensure numerical inputs are valid numbers. Details: {e}")
except Exception as e:
    print(f"An error occurred: {e}")