import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Load the data from the uploaded Excel file
df = pd.read_excel('P2_FTP (1).xlsx')

# Preparing features and target
categorical_features = ['Driving Cycle']
numerical_features = [
    'Vehicle Mass (kg)',
    'Rolling Drag Coefficient',
    'Min. Velocity for Pure Electric (km/h)',
    'iAxle'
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
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Training the model
model.fit(X_train, y_train)

# Evaluating the model on the test set
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")

# Example predictions on new data
new_data = pd.DataFrame({
    'Driving Cycle': ['FTP'],
    'Vehicle Mass (kg)': [1400],
    'Rolling Drag Coefficient': [0.012],
    'Min. Velocity for Pure Electric (km/h)': [40],
    'iAxle': [3.0]
})

new_prediction = model.predict(new_data)
print(f"Predicted fuel consumption for new data: {new_prediction[0]:.4f}")