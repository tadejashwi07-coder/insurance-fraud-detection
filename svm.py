from sklearn.svm import SVC

def svm_model(X_train, y_train):

    model = SVC()

    model.fit(X_train, y_train)

    return model