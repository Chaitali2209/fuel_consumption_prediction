import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Load the data 
df = pd.read_excel('P2_FTP (1).xlsx')

# Feature engineering
# Adding an interaction term: Vehicle Mass × Rolling Drag Coefficient
df['Mass_Drag_Interaction'] = df['Vehicle Mass (kg)'] * df['Rolling Drag Coefficient']

# Preparing features and target
categorical_features = ['Driving Cycle']
numerical_features = [
    'Vehicle Mass (kg)',
    'Rolling Drag Coefficient',
    'Min. Velocity for Pure Electric (km/h)',
    'iAxle',
    'Mass_Drag_Interaction'  # New feature
]
target = 'engine.Vfuel'

X = df[categorical_features + numerical_features]
y = df[target]

# Split the data into training and testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Creating a preprocessing and modeling pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', 'passthrough', numerical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'regressor__n_estimators': [100, 200, 300],
    'regressor__max_depth': [None, 10, 20],
    'regressor__min_samples_split': [2, 5],
    'regressor__min_samples_leaf': [1, 2]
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