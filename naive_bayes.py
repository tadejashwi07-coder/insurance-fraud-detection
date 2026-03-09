from sklearn.naive_bayes import GaussianNB

def naive_bayes_model(X_train, y_train):

    model = GaussianNB()

    model.fit(X_train, y_train)

    return model