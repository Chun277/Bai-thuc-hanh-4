import os
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import SGDClassifier
from a3 import SVM, organize_data, DATA_PATH, C, learning_rate, epochs

if __name__ == '__main__':
    X_train, y_train = organize_data(os.path.join(DATA_PATH, 'train'))
    X_test, y_test = organize_data(os.path.join(DATA_PATH, 'test'))
    svm_model = SVM(C, learning_rate, epochs)
    svm_model.fit(X_train, y_train)
    y_predicted = svm_model.predict(X_test)
    p1, r1, f1 = svm_model.evaluate(y_test, y_predicted)
    print('SVM tu code:')
    print('Precision:', p1)
    print('Recall:', r1)
    print('F1-score:', f1)
    sklearn_model = SGDClassifier(loss='hinge', 
        penalty='l2', 
        alpha=1 / (C * len(X_train)),
        learning_rate='constant',
        eta0=C * learning_rate,
        shuffle=False, random_state=42,
        tol=None)
    rng = np.random.RandomState(42)
    batch_size = 16
    for epoch in range(epochs):
        indices = rng.permutation(len(X_train))
        for i in tqdm(range(0, len(indices), batch_size), desc=f'Sklearn epoch {epoch + 1}'):
            idx = indices[i:i + batch_size]
            X_batch = X_train[idx].astype(np.float32) / 255
            y_batch = y_train[idx]
            sklearn_model.partial_fit(X_batch, y_batch, classes=np.array([-1, 1]))
    y_predicted_sklearn = []
    for i in range(0, len(X_test), batch_size):
        X_batch = X_test[i:i + batch_size].astype(np.float32) / 255
        y_predicted_sklearn.extend(sklearn_model.predict(X_batch))
    p2, r2, f2 = svm_model.evaluate(y_test, np.array(y_predicted_sklearn))
    print('SVM sklearn:')
    print('Precision:', p2)
    print('Recall:', r2)
    print('F1-score:', f2)
    print('Do chenh lech Precision:', abs(p1 - p2))
    print('Do chenh lech Recall:', abs(r1 - r2))
    print('Do chenh lech F1-score:', abs(f1 - f2))