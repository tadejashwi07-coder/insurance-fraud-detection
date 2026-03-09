from sklearn.model_selection import train_test_split
from src.hyperparameter_tuning import tune_random_forest
from src.preprocessing import load_data, preprocess_data
from src.decision_tree import decision_tree_model
from src.random_forest import random_forest_model
from src.knn import knn_model
from src.logistic_regression import logistic_regression_model
from src.naive_bayes import naive_bayes_model
from src.svm import svm_model
from src.test_model import test_model


# Load dataset
df = load_data("data/insurance_claims.csv")

print("Dataset Loaded")

# Preprocess dataset
df = preprocess_data(df)

print("Preprocessing Completed")

# Target variable
y = df["fraud_reported"]

# Features
X = df.drop("fraud_reported", axis=1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nDecision Tree Model")
dt = decision_tree_model(X_train, y_train)
test_model(dt, X_test, y_test)


print("\nRandom Forest Model")
rf = random_forest_model(X_train, y_train)
test_model(rf, X_test, y_test)

print("\nRandom Forest After Hyperparameter Tuning")

tuned_rf = tune_random_forest(X_train, y_train)

test_model(tuned_rf, X_test, y_test)


print("\nKNN Model")
knn = knn_model(X_train, y_train)
test_model(knn, X_test, y_test)


print("\nLogistic Regression Model")
lr = logistic_regression_model(X_train, y_train)
test_model(lr, X_test, y_test)


print("\nNaive Bayes Model")
nb = naive_bayes_model(X_train, y_train)
test_model(nb, X_test, y_test)


print("\nSVM Model")
sv = svm_model(X_train, y_train)
test_model(sv, X_test, y_test)