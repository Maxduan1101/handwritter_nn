#!/usr/bin/env python3
import gzip
import math
import os
import pickle
import random
import struct
import urllib.request


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# 直接改这里就行，不需要命令行参数。
DATA_DIR = "./data/mnist"
EPOCHS = 3
LEARNING_RATE = 0.01
TRAIN_LIMIT = 5000
TEST_LIMIT = 1000
SAVE_PATH = "./checkpoints/mnist_nn.pkl"


def download_file(url, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if os.path.exists(save_path):
        return
    print("Downloading", os.path.basename(save_path), "...")
    urllib.request.urlretrieve(url, save_path)


def ensure_mnist_files(data_dir):
    paths = {}
    for key, filename in FILES.items():
        save_path = os.path.join(data_dir, filename)
        download_file(BASE_URL + filename, save_path)
        paths[key] = save_path
    return paths


class MNISTDataset:
    def __init__(self, image_path, label_path):
        with gzip.open(image_path, "rb") as f:
            magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
            if magic != 2051:
                raise ValueError("image file is invalid")
            self.images = f.read()
            self.num_images = num_images
            self.rows = rows
            self.cols = cols
            self.image_size = rows * cols

        with gzip.open(label_path, "rb") as f:
            magic, num_labels = struct.unpack(">II", f.read(8))
            if magic != 2049:
                raise ValueError("label file is invalid")
            self.labels = list(f.read())

        if self.num_images != num_labels:
            raise ValueError("image count and label count do not match")

    def __len__(self):
        return self.num_images

    def get_input(self, index):
        start = index * self.image_size
        end = start + self.image_size
        raw = self.images[start:end]
        return [pixel / 255.0 for pixel in raw]

    def get_label(self, index):
        return self.labels[index]


def dot(vec_a, vec_b):
    total = 0.0
    for i in range(len(vec_a)):
        total += vec_a[i] * vec_b[i]
    return total


def relu_list(values):
    result = []
    for value in values:
        if value > 0.0:
            result.append(value)
        else:
            result.append(0.0)
    return result


def softmax(values):
    max_value = max(values)
    exp_values = []
    total = 0.0
    for value in values:
        exp_value = math.exp(value - max_value)
        exp_values.append(exp_value)
        total += exp_value
    return [value / total for value in exp_values]


def argmax(values):
    best_index = 0
    best_value = values[0]
    for i in range(1, len(values)):
        if values[i] > best_value:
            best_value = values[i]
            best_index = i
    return best_index


def random_matrix(rows, cols, scale):
    matrix = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            row.append(random.gauss(0.0, scale))
        matrix.append(row)
    return matrix


class NeuralNetwork:
    def __init__(self, input_dim=784, hidden1=30, hidden2=60, output_dim=10):
        random.seed(42)
        self.w1 = random_matrix(hidden1, input_dim, math.sqrt(2.0 / input_dim))
        self.b1 = [0.0] * hidden1
        self.w2 = random_matrix(hidden2, hidden1, math.sqrt(2.0 / hidden1))
        self.b2 = [0.0] * hidden2
        self.w3 = random_matrix(output_dim, hidden2, math.sqrt(2.0 / hidden2))
        self.b3 = [0.0] * output_dim

    def forward(self, x):
        z1 = []
        for j in range(len(self.w1)):
            z1.append(dot(self.w1[j], x) + self.b1[j])
        a1 = relu_list(z1)

        z2 = []
        for j in range(len(self.w2)):
            z2.append(dot(self.w2[j], a1) + self.b2[j])
        a2 = relu_list(z2)

        z3 = []
        for j in range(len(self.w3)):
            z3.append(dot(self.w3[j], a2) + self.b3[j])
        probs = softmax(z3)
        return probs, (x, z1, a1, z2, a2)

    def predict(self, x):
        probs, _ = self.forward(x)
        return argmax(probs)

    def train_one_sample(self, x, label, lr):
        probs, cache = self.forward(x)
        x, z1, a1, z2, a2 = cache
        loss = -math.log(max(probs[label], 1e-12))
        prediction = argmax(probs)

        dz3 = probs[:]
        dz3[label] -= 1.0

        da2 = [0.0] * len(a2)
        for j in range(len(self.w3)):
            for k in range(len(a2)):
                da2[k] += self.w3[j][k] * dz3[j]

        dz2 = [0.0] * len(z2)
        for k in range(len(z2)):
            if z2[k] > 0.0:
                dz2[k] = da2[k]

        da1 = [0.0] * len(a1)
        for j in range(len(self.w2)):
            for k in range(len(a1)):
                da1[k] += self.w2[j][k] * dz2[j]

        dz1 = [0.0] * len(z1)
        for k in range(len(z1)):
            if z1[k] > 0.0:
                dz1[k] = da1[k]

        for j in range(len(self.w3)):
            grad_b = dz3[j]
            self.b3[j] -= lr * grad_b
            for k in range(len(a2)):
                self.w3[j][k] -= lr * grad_b * a2[k]

        for j in range(len(self.w2)):
            grad_b = dz2[j]
            self.b2[j] -= lr * grad_b
            for k in range(len(a1)):
                self.w2[j][k] -= lr * grad_b * a1[k]

        for j in range(len(self.w1)):
            grad_b = dz1[j]
            self.b1[j] -= lr * grad_b
            for k in range(len(x)):
                self.w1[j][k] -= lr * grad_b * x[k]

        return loss, prediction

    def save(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(
                {
                    "w1": self.w1,
                    "b1": self.b1,
                    "w2": self.w2,
                    "b2": self.b2,
                    "w3": self.w3,
                    "b3": self.b3,
                },
                f,
            )


def make_index_list(total_size, limit, shuffle):
    if limit is None or limit <= 0 or limit > total_size:
        limit = total_size
    indices = list(range(total_size))
    if shuffle:
        random.shuffle(indices)
    return indices[:limit]


def accuracy(model, dataset, limit):
    indices = make_index_list(len(dataset), limit, False)
    correct = 0
    for index in indices:
        x = dataset.get_input(index)
        y = dataset.get_label(index)
        if model.predict(x) == y:
            correct += 1
    return correct / len(indices)


def train(model, train_dataset, test_dataset):
    for epoch in range(1, EPOCHS + 1):
        indices = make_index_list(len(train_dataset), TRAIN_LIMIT, True)
        total_loss = 0.0
        train_correct = 0

        for index in indices:
            x = train_dataset.get_input(index)
            y = train_dataset.get_label(index)
            loss, prediction = model.train_one_sample(x, y, LEARNING_RATE)
            total_loss += loss
            if prediction == y:
                train_correct += 1

        avg_loss = total_loss / len(indices)
        train_acc = train_correct / len(indices)
        test_acc = accuracy(model, test_dataset, TEST_LIMIT)
        print(
            "Epoch %02d | loss=%.4f | train_acc=%.4f | test_acc=%.4f"
            % (epoch, avg_loss, train_acc, test_acc)
        )


def main():
    print("Loading MNIST files ...")
    paths = ensure_mnist_files(DATA_DIR)
    train_dataset = MNISTDataset(paths["train_images"], paths["train_labels"])
    test_dataset = MNISTDataset(paths["test_images"], paths["test_labels"])

    print("Building network: 784 -> 30 -> 60 -> 10")
    model = NeuralNetwork(784, 30, 60, 10)

    print("Start training ...")
    print("Pure Python version is slow, so the default training set is limited.")
    print("TRAIN_LIMIT =", TRAIN_LIMIT, "TEST_LIMIT =", TEST_LIMIT)
    train(model, train_dataset, test_dataset)

    final_test_acc = accuracy(model, test_dataset, TEST_LIMIT)
    print("Final test accuracy =", round(final_test_acc, 4))
    model.save(SAVE_PATH)
    print("Model saved to:", SAVE_PATH)


if __name__ == "__main__":
    main()
