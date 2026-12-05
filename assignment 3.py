import os
import numpy as np
from PIL import Image
from tqdm import tqdm

DATA_PATH = r'C:\Users\ADMIN\archive'
if not os.path.isdir(os.path.join(DATA_PATH, 'train')):
    DATA_PATH = os.path.join(DATA_PATH, 'chest_xray')
C = 1.0
learning_rate = 0.00001
epochs = 10

def preprocess_data(file):
    with Image.open(file) as img:
        img = img.convert('L')
        img = img.resize((512, 512))
        x = np.array(img, dtype=np.uint8).flatten()
    return x

def organize_data(folder):
    files = []
    y = []
    for name, label in [('NORMAL', -1), ('PNEUMONIA', 1)]:
        path = os.path.join(folder, name)
        for file in sorted(os.listdir(path)):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                files.append(os.path.join(path, file))
                y.append(label)
    X = np.empty((len(files), 512 * 512), dtype=np.uint8)
    for i in tqdm(range(len(files)), desc='Reading images'):
        X[i] = preprocess_data(files[i])
    return X, np.array(y)

class SVM:
    def __init__(self, C=1.0, learning_rate=0.00001, epochs=10):
        self._W = None
        self.b = 0
        self.C = C
        self.learning_rate = learning_rate
        self.epochs = epochs

    def loss_fn(self, y_hat, y, N):
        return 0.5 * (self._W @ self._W) / N + self.C * max(0, 1 - y * y_hat)

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, D = X.shape
        self._W = np.zeros(D, dtype=np.float32)
        self.b = 0
        rng = np.random.RandomState(42)
        for epoch in range(self.epochs):
            total_loss = 0
            for i in tqdm(rng.permutation(N), desc=f'Epoch {epoch + 1}'):
                x = X[i].astype(np.float32) / 255
                a = y[i]
                y_hat = x @ self._W + self.b
                total_loss += self.loss_fn(y_hat, a, N)
                if a * y_hat >= 1:
                    dw = self._W / N
                    db = 0
                else:
                    dw = self._W / N - self.C * a * x
                    db = -self.C * a
                self._W = self._W - self.learning_rate * dw
                self.b = self.b - self.learning_rate * db
            print('Mean step loss:', total_loss / N)

    def predict(self, X: np.ndarray):
        y_hat = []
        for i in range(len(X)):
            x = X[i].astype(np.float32) / 255
            score = x @ self._W + self.b
            y_hat.append(1 if score > 0 else -1)
        return np.array(y_hat)

    def evaluate(self, y: np.ndarray, y_hat: np.ndarray):
        tp = np.sum((y == 1) & (y_hat == 1))
        fp = np.sum((y == -1) & (y_hat == 1))
        fn = np.sum((y == 1) & (y_hat == -1))

        precision = tp / (tp + fp) if tp + fp != 0 else 0
        recall = tp / (tp + fn) if tp + fn != 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall != 0 else 0
        return precision, recall, f1

if __name__ == '__main__':
    X_train, y_train = organize_data(os.path.join(DATA_PATH, 'train'))
    X_test, y_test = organize_data(os.path.join(DATA_PATH, 'test'))
    svm_model = SVM(C, learning_rate, epochs)
    svm_model.fit(X_train, y_train)
    y_predicted = svm_model.predict(X_test)
    precision, recall, f1 = svm_model.evaluate(y_test, y_predicted)
    print('Precision:', precision)
    print('Recall:', recall)
    print('F1-score:', f1)