from sklearn.tree import DecisionTreeClassifier

def decision_tree_model(X_train, y_train):

    model = DecisionTreeClassifier(random_state=42)

    model.fit(X_train, y_train)

    return model