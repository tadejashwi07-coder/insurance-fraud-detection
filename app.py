from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.preprocessing import load_data
from src.random_forest import random_forest_model

app = Flask(__name__)

# Load and prepare dataset
df = load_data("data/insurance_claims.csv")

# Preprocess dataset (without dropping duplicates for single row)
df = df.dropna(axis=1, how="all")
df = df.ffill()

# preserve unencoded copy for dropdown options
original_df = df.copy()

# Create separate encoders for each categorical column
encoders = {}
categorical_cols = df.select_dtypes(include=["object"]).columns

for col in categorical_cols:
    encoders[col] = LabelEncoder()
    df[col] = encoders[col].fit_transform(df[col].astype(str))

y = df["fraud_reported"]
X = df.drop("fraud_reported", axis=1)

# Train model
model = random_forest_model(X, y)

# gather options for categorical fields from original data (unencoded)
field_options = {}
for col in categorical_cols:
    field_options[col] = sorted(original_df[col].dropna().unique())

# capture column types for form rendering
column_types = X.dtypes.apply(lambda dt: dt.name).to_dict()

# make X and helpers available to templates
app.config['categorical_cols'] = categorical_cols
app.config['encoders'] = encoders
app.config['X_columns'] = X.columns.tolist()
app.config['field_options'] = field_options
app.config['column_types'] = column_types


@app.route("/")
def home():
    return render_template('home.html',
                           X_columns=app.config['X_columns'],
                           field_options=app.config['field_options'],
                           column_types=app.config['column_types'])


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        data = request.form.to_dict()
        
        # Convert to DataFrame
        input_df = pd.DataFrame([data])
        
        # Apply same preprocessing
        input_df = input_df.ffill()
        
        # Encode categorical columns using the respective encoders
        for col in categorical_cols:
            if col in input_df.columns:
                try:
                    input_df[col] = encoders[col].transform(input_df[col].astype(str))
                except ValueError:
                    input_df[col] = 0
        
        # Ensure all columns match X.columns, fill missing with 0
        for col in X.columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Convert numeric columns to float
        for col in input_df.columns:
            if col not in categorical_cols:
                try:
                    input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
                except:
                    pass
        
        input_df = input_df[X.columns]
        
        prediction = model.predict(input_df)
        proba = None
        # if the model supports predict_proba, include fraud probability
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_df)[0][1]
        
        if prediction[0] == 1:
            result = "Fraudulent Claim"
            color = "#f44336"  # Red for fraud
        else:
            result = "Legitimate Claim"
            color = "#4CAF50"  # Green for legitimate
        
        return render_template('result.html', result=result, color=color, probability=proba)
    
    return "Invalid request"


if __name__ == "__main__":
    app.run(debug=True)
