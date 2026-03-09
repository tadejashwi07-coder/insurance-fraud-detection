from sklearn.linear_model import LogisticRegression

def logistic_regression_model(X_train, y_train):

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    return model