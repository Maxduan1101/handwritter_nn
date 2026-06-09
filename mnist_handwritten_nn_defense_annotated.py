#!/usr/bin/env python3 
import gzip  # 这里引入 gzip，是因为 MNIST 原始数据文件是 .gz 压缩格式。
import math  # 这里引入 math，用来计算 exp、log、sqrt 这些数学函数。
import os  # 这里引入 os，用来创建目录、拼接路径和判断文件是否存在。
import pickle  # 这里引入 pickle，用来把训练后的模型参数保存成本地文件。
import random  # 这里引入 random，用来初始化权重，也用来打乱训练样本顺序。
import struct  # 这里引入 struct，用来解析 MNIST 二进制文件头。
import urllib.request  # 这里引入 urllib.request，用来自动下载 MNIST 数据集。


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"  # 这里定义 MNIST 数据集下载地址的公共前缀。
FILES = {  # 这里用一个字典统一管理训练集和测试集的四个文件名。
    "train_images": "train-images-idx3-ubyte.gz",  # 这一项是训练图片文件。
    "train_labels": "train-labels-idx1-ubyte.gz",  # 这一项是训练标签文件。
    "test_images": "t10k-images-idx3-ubyte.gz",  # 这一项是测试图片文件。
    "test_labels": "t10k-labels-idx1-ubyte.gz",  # 这一项是测试标签文件。
}  # 到这里四个数据文件已经列完整了。

# 直接改这里就行，不需要命令行参数。  # 这里说明所有实验参数都集中放在下面，方便直接修改。
DATA_DIR = "./data/mnist"  # 这里指定 MNIST 数据集保存到当前目录下的 data/mnist。
EPOCHS = 3  # 这里设置训练 3 轮，也就是把训练样本重复学习 3 遍。
LEARNING_RATE = 0.01  # 这里设置学习率，控制每次参数更新的步长。
TRAIN_LIMIT = 5000  # 这里限制默认训练 5000 张图片，主要是因为纯 Python 手写版本速度比较慢。
TEST_LIMIT = 1000  # 这里限制默认测试 1000 张图片，用来快速观察模型效果。
SAVE_PATH = "./checkpoints/mnist_nn.pkl"  # 这里指定训练后的模型参数保存路径。


def download_file(url, save_path):  # 这个函数负责把一个指定网址的文件下载到本地。
    os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 下载前先保证目标文件夹存在，如果没有就自动创建。
    if os.path.exists(save_path):  # 这里判断目标文件是否已经下载过。
        return  # 如果文件已经存在，就直接返回，避免重复下载浪费时间。
    print("Downloading", os.path.basename(save_path), "...")  # 如果需要下载，就先打印当前下载的文件名。
    urllib.request.urlretrieve(url, save_path)  # 这一行真正执行网络下载，把远程文件保存到本地路径。


def ensure_mnist_files(data_dir):  # 这个函数负责确保 MNIST 的四个数据文件都已经准备好。
    paths = {}  # 这里创建一个字典，用来保存四个数据文件的本地路径。
    for key, filename in FILES.items():  # 这里遍历前面定义的四个文件名。
        save_path = os.path.join(data_dir, filename)  # 这里把数据目录和文件名拼成完整路径。
        download_file(BASE_URL + filename, save_path)  # 这里调用下载函数，如果文件不存在就下载。
        paths[key] = save_path  # 这里把每个文件对应的本地路径记录下来。
    return paths  # 最后返回四个文件路径，供后面读取数据集使用。


class MNISTDataset:  # 这个类负责把 MNIST 原始文件封装成可以按下标读取的数据集。
    def __init__(self, image_path, label_path):  # 初始化时传入图片文件路径和标签文件路径。
        with gzip.open(image_path, "rb") as f:  # 这里用二进制方式打开压缩后的图片文件。
            magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))  # 这里读取图片文件头，得到文件类型、图片数量、行数和列数。
            if magic != 2051:  # MNIST 图片文件的 magic number 应该是 2051，这里做合法性检查。
                raise ValueError("image file is invalid")  # 如果 magic number 不对，说明图片文件不合法，直接报错。
            self.images = f.read()  # 这里把所有图片像素的原始字节一次性读入内存。
            self.num_images = num_images  # 这里保存图片总数。
            self.rows = rows  # 这里保存每张图片的行数，MNIST 中通常是 28。
            self.cols = cols  # 这里保存每张图片的列数，MNIST 中通常是 28。
            self.image_size = rows * cols  # 这里计算单张图片的像素数，28 乘 28 等于 784。

        with gzip.open(label_path, "rb") as f:  # 这里继续用二进制方式打开标签文件。
            magic, num_labels = struct.unpack(">II", f.read(8))  # 这里读取标签文件头，得到文件类型和标签数量。
            if magic != 2049:  # MNIST 标签文件的 magic number 应该是 2049。
                raise ValueError("label file is invalid")  # 如果标签文件类型不对，就直接抛出异常。
            self.labels = list(f.read())  # 这里读取所有标签，并转换成 Python 列表，标签值就是 0 到 9。

        if self.num_images != num_labels:  # 这里检查图片数量和标签数量是否一致。
            raise ValueError("image count and label count do not match")  # 如果数量不一致，说明数据集损坏或文件不匹配。

    def __len__(self):  # 这个方法让数据集对象可以被 len() 调用。
        return self.num_images  # 返回数据集中图片的总数量。

    def get_input(self, index):  # 这个方法根据下标取出一张图片作为模型输入。
        start = index * self.image_size  # 这里计算这一张图片在原始字节串中的起始位置。
        end = start + self.image_size  # 这里计算这一张图片在原始字节串中的结束位置。
        raw = self.images[start:end]  # 这里切片得到这一张图片的 784 个像素字节。
        return [pixel / 255.0 for pixel in raw]  # 这里把像素从 0 到 255 归一化到 0 到 1，得到长度为 784 的输入向量。

    def get_label(self, index):  # 这个方法根据下标取出对应的真实标签。
        return self.labels[index]  # 返回该图片对应的数字类别，比如 0、1、2 一直到 9。


def dot(vec_a, vec_b):  # 这个函数手写向量点积，不使用 numpy。
    total = 0.0  # 这里先把累加结果初始化为 0。
    for i in range(len(vec_a)):  # 这里按下标遍历两个向量的每个位置。
        total += vec_a[i] * vec_b[i]  # 点积的核心就是对应元素相乘后累加。
    return total  # 返回最终点积结果，它就是一个神经元的加权输入部分。


def relu_list(values):  # 这个函数对列表中的每个值执行 ReLU 激活函数。
    result = []  # 这里准备一个新列表来存放激活后的结果。
    for value in values:  # 这里逐个处理输入列表中的数值。
        if value > 0.0:  # 如果当前值大于 0，ReLU 会保留它。
            result.append(value)  # 这里把正数原样加入结果。
        else:  # 如果当前值小于等于 0，ReLU 输出 0。
            result.append(0.0)  # 这里把非正数变成 0。
    return result  # 返回整层神经元经过 ReLU 后的激活值。


def softmax(values):  # 这个函数把输出层的原始分数转换成 10 个类别的概率。
    max_value = max(values)  # 这里先减去最大值，是为了避免 exp 计算时数值过大。
    exp_values = []  # 这里准备列表存放每个分数取指数后的值。
    total = 0.0  # 这里准备变量累加所有指数值的和。
    for value in values:  # 这里遍历输出层的每一个原始分数。
        exp_value = math.exp(value - max_value)  # 这里先做平移再取指数，保证数值稳定。
        exp_values.append(exp_value)  # 把当前指数值保存下来。
        total += exp_value  # 同时累加指数总和。
    return [value / total for value in exp_values]  # 每个指数值除以总和，就得到概率分布，所有概率加起来等于 1。


def argmax(values):  # 这个函数返回列表中最大值所在的位置。
    best_index = 0  # 先假设第 0 个位置是最大值。
    best_value = values[0]  # 同时记录当前最大值。
    for i in range(1, len(values)):  # 从第 1 个元素开始继续比较。
        if values[i] > best_value:  # 如果发现更大的值，就更新答案。
            best_value = values[i]  # 这里更新当前最大值。
            best_index = i  # 这里更新最大值对应的下标。
    return best_index  # 返回最大概率的位置，也就是模型预测的数字类别。


def random_matrix(rows, cols, scale):  # 这个函数生成一个指定大小的随机矩阵，用作权重初始化。
    matrix = []  # 这里准备保存整个矩阵。
    for _ in range(rows):  # 外层循环控制矩阵有多少行，也就是这一层有多少个神经元。
        row = []  # 这里准备当前这一行权重。
        for _ in range(cols):  # 内层循环控制每个神经元有多少个输入权重。
            row.append(random.gauss(0.0, scale))  # 这里用均值为 0、标准差为 scale 的高斯分布随机初始化权重。
        matrix.append(row)  # 把当前这一行加入矩阵。
    return matrix  # 最后返回完整的二维权重矩阵。


class NeuralNetwork:  # 这个类就是手写的全连接神经网络主体。
    def __init__(self, input_dim=784, hidden1=30, hidden2=60, output_dim=10):  # 初始化时指定输入维度、两个隐藏层大小和输出类别数。
        random.seed(42)  # 固定随机种子，使每次运行的初始化结果可复现。
        self.w1 = random_matrix(hidden1, input_dim, math.sqrt(2.0 / input_dim))  # 这里初始化第一层权重，形状是 30 乘 784，使用 He 初始化思想。
        self.b1 = [0.0] * hidden1  # 这里初始化第一层偏置，30 个神经元各有一个偏置。
        self.w2 = random_matrix(hidden2, hidden1, math.sqrt(2.0 / hidden1))  # 这里初始化第二层权重，形状是 60 乘 30。
        self.b2 = [0.0] * hidden2  # 这里初始化第二层偏置，长度是 60。
        self.w3 = random_matrix(output_dim, hidden2, math.sqrt(2.0 / hidden2))  # 这里初始化输出层权重，形状是 10 乘 60。
        self.b3 = [0.0] * output_dim  # 这里初始化输出层偏置，长度是 10，对应 10 个数字类别。

    def forward(self, x):  # 这个方法实现前向传播，从输入图片算到最终预测概率。
        z1 = []  # 这里准备保存第一层线性计算结果，也就是激活前的值。
        for j in range(len(self.w1)):  # 这里遍历第一隐藏层的每一个神经元。
            z1.append(dot(self.w1[j], x) + self.b1[j])  # 每个神经元都计算权重和输入的点积，再加上偏置。
        a1 = relu_list(z1)  # 这里对第一层线性结果做 ReLU，得到第一层激活值。

        z2 = []  # 这里准备保存第二层激活前的线性结果。
        for j in range(len(self.w2)):  # 这里遍历第二隐藏层的每一个神经元。
            z2.append(dot(self.w2[j], a1) + self.b2[j])  # 第二层的输入是第一层激活值 a1。
        a2 = relu_list(z2)  # 这里对第二层线性结果做 ReLU，得到第二层激活值。

        z3 = []  # 这里准备保存输出层的原始分数。
        for j in range(len(self.w3)):  # 这里遍历输出层的 10 个神经元。
            z3.append(dot(self.w3[j], a2) + self.b3[j])  # 每个输出神经元对应一个数字类别的打分。
        probs = softmax(z3)  # 这里用 softmax 把 10 个打分转成概率。
        return probs, (x, z1, a1, z2, a2)  # 返回预测概率，同时缓存中间变量，方便后面反向传播使用。

    def predict(self, x):  # 这个方法用于推理预测，只关心最终类别。
        probs, _ = self.forward(x)  # 先调用前向传播得到 10 个类别概率，缓存这里不需要。
        return argmax(probs)  # 返回概率最大的下标，也就是预测的数字。

    def train_one_sample(self, x, label, lr):  # 这个方法实现对单个样本的一次训练，包括前向、反向和更新参数。
        probs, cache = self.forward(x)  # 训练第一步先前向传播，得到预测概率和中间缓存。
        x, z1, a1, z2, a2 = cache  # 这里把缓存拆出来，反向传播需要用这些中间值。
        loss = -math.log(max(probs[label], 1e-12))  # 这里计算交叉熵损失，真实类别概率越高，损失越小。
        prediction = argmax(probs)  # 这里记录当前样本的预测类别，用于统计训练准确率。

        dz3 = probs[:]  # 这里复制输出概率，准备计算输出层梯度。
        dz3[label] -= 1.0  # 对于 softmax 加交叉熵，输出层梯度就是预测概率减真实 one-hot 标签。

        da2 = [0.0] * len(a2)  # 这里准备第二隐藏层激活值的梯度。
        for j in range(len(self.w3)):  # 这里遍历输出层的每个神经元。
            for k in range(len(a2)):  # 这里遍历第二隐藏层的每个神经元。
                da2[k] += self.w3[j][k] * dz3[j]  # 通过输出层权重，把输出误差反向传回第二隐藏层。

        dz2 = [0.0] * len(z2)  # 这里准备第二隐藏层线性输出的梯度。
        for k in range(len(z2)):  # 逐个处理第二隐藏层神经元。
            if z2[k] > 0.0:  # ReLU 在输入大于 0 时导数为 1。
                dz2[k] = da2[k]  # 所以大于 0 的位置梯度原样通过。

        da1 = [0.0] * len(a1)  # 这里准备第一隐藏层激活值的梯度。
        for j in range(len(self.w2)):  # 这里遍历第二隐藏层的每个神经元。
            for k in range(len(a1)):  # 这里遍历第一隐藏层的每个神经元。
                da1[k] += self.w2[j][k] * dz2[j]  # 通过第二层权重，把误差继续传回第一隐藏层。

        dz1 = [0.0] * len(z1)  # 这里准备第一隐藏层线性输出的梯度。
        for k in range(len(z1)):  # 逐个处理第一隐藏层神经元。
            if z1[k] > 0.0:  # 这里同样应用 ReLU 的导数判断。
                dz1[k] = da1[k]  # 如果 ReLU 输入大于 0，梯度就继续向前传。

        for j in range(len(self.w3)):  # 下面开始更新输出层参数。
            grad_b = dz3[j]  # 输出层偏置的梯度就是当前输出神经元的误差。
            self.b3[j] -= lr * grad_b  # 这里按照 参数减学习率乘梯度 的规则更新输出层偏置。
            for k in range(len(a2)):  # 这里遍历输出层每个权重连接。
                self.w3[j][k] -= lr * grad_b * a2[k]  # 输出层权重梯度等于当前误差乘上一层激活值。

        for j in range(len(self.w2)):  # 下面更新第二隐藏层参数。
            grad_b = dz2[j]  # 第二层偏置梯度就是第二层当前神经元的误差。
            self.b2[j] -= lr * grad_b  # 这里更新第二层偏置。
            for k in range(len(a1)):  # 这里遍历第二层每个输入连接。
                self.w2[j][k] -= lr * grad_b * a1[k]  # 第二层权重梯度等于第二层误差乘第一层激活值。

        for j in range(len(self.w1)):  # 最后更新第一隐藏层参数。
            grad_b = dz1[j]  # 第一层偏置梯度就是第一层当前神经元的误差。
            self.b1[j] -= lr * grad_b  # 这里更新第一层偏置。
            for k in range(len(x)):  # 这里遍历原始输入向量的 784 个像素。
                self.w1[j][k] -= lr * grad_b * x[k]  # 第一层权重梯度等于第一层误差乘原始像素输入。

        return loss, prediction  # 单样本训练结束后，返回损失和预测类别，供训练循环统计。

    def save(self, save_path):  # 这个方法负责保存训练后的模型参数。
        os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 保存前先保证 checkpoints 目录存在。
        with open(save_path, "wb") as f:  # 这里以二进制写入方式打开保存文件。
            pickle.dump(  # 这里使用 pickle 把 Python 对象序列化到文件。
                {  # 这里准备一个字典来统一保存所有权重和偏置。
                    "w1": self.w1,  # 保存第一层权重。
                    "b1": self.b1,  # 保存第一层偏置。
                    "w2": self.w2,  # 保存第二层权重。
                    "b2": self.b2,  # 保存第二层偏置。
                    "w3": self.w3,  # 保存输出层权重。
                    "b3": self.b3,  # 保存输出层偏置。
                },  # 这个字典包含了模型训练得到的全部可学习参数。
                f,  # 这里指定写入到前面打开的文件对象。
            )  # 到这里模型参数就保存完成了。


def make_index_list(total_size, limit, shuffle):  # 这个函数用于生成本轮要使用的样本下标列表。
    if limit is None or limit <= 0 or limit > total_size:  # 如果 limit 没设置、非正数或超过数据集大小，就使用全部数据。
        limit = total_size  # 这里把限制数量修正为数据集总大小。
    indices = list(range(total_size))  # 这里生成从 0 到 total_size 减 1 的所有样本下标。
    if shuffle:  # 这里判断是否需要打乱样本顺序。
        random.shuffle(indices)  # 训练时打乱顺序，可以减少固定顺序对训练的影响。
    return indices[:limit]  # 最后返回前 limit 个下标，控制实际参与训练或测试的样本数量。


def accuracy(model, dataset, limit):  # 这个函数用于计算模型在某个数据集上的准确率。
    indices = make_index_list(len(dataset), limit, False)  # 这里获取测试下标，评估时不需要打乱顺序。
    correct = 0  # 这里初始化预测正确的样本数量。
    for index in indices:  # 这里逐个遍历需要评估的样本。
        x = dataset.get_input(index)  # 取出当前样本的输入图片向量。
        y = dataset.get_label(index)  # 取出当前样本的真实标签。
        if model.predict(x) == y:  # 调用模型预测，如果预测类别等于真实标签，就算正确。
            correct += 1  # 正确数量加一。
    return correct / len(indices)  # 准确率等于正确数量除以总评估数量。


def train(model, train_dataset, test_dataset):  # 这个函数是整体训练循环，负责按 epoch 组织训练和评估。
    for epoch in range(1, EPOCHS + 1):  # 这里从第 1 轮训练到第 EPOCHS 轮。
        indices = make_index_list(len(train_dataset), TRAIN_LIMIT, True)  # 每轮训练前生成训练样本下标，并且打乱顺序。
        total_loss = 0.0  # 这里初始化当前轮的总损失。
        train_correct = 0  # 这里初始化当前轮训练时预测正确的数量。

        for index in indices:  # 这里逐个读取本轮训练样本。
            x = train_dataset.get_input(index)  # 取出当前训练图片并归一化为输入向量。
            y = train_dataset.get_label(index)  # 取出当前训练图片对应的真实标签。
            loss, prediction = model.train_one_sample(x, y, LEARNING_RATE)  # 这里对单个样本执行一次完整训练，并返回损失和预测结果。
            total_loss += loss  # 把当前样本损失累加到本轮总损失中。
            if prediction == y:  # 如果训练时的预测结果等于真实标签。
                train_correct += 1  # 训练正确数加一，用来计算训练准确率。

        avg_loss = total_loss / len(indices)  # 一轮结束后，用总损失除以样本数得到平均损失。
        train_acc = train_correct / len(indices)  # 这里计算当前轮训练集上的准确率。
        test_acc = accuracy(model, test_dataset, TEST_LIMIT)  # 这里在测试集上评估泛化效果。
        print(  # 下面打印这一轮的训练结果，方便观察损失和准确率变化。
            "Epoch %02d | loss=%.4f | train_acc=%.4f | test_acc=%.4f"  # 这里定义输出格式，包括轮数、损失、训练准确率和测试准确率。
            % (epoch, avg_loss, train_acc, test_acc)  # 这里把具体数值填入上面的格式字符串。
        )  # 到这里一轮训练的日志打印完成。


def main():  # main 函数是整个程序的入口和总流程控制器。
    print("Loading MNIST files ...")  # 这里提示开始准备 MNIST 数据文件。
    paths = ensure_mnist_files(DATA_DIR)  # 这里确保四个 MNIST 文件存在，并拿到它们的本地路径。
    train_dataset = MNISTDataset(paths["train_images"], paths["train_labels"])  # 这里创建训练集对象，包含训练图片和训练标签。
    test_dataset = MNISTDataset(paths["test_images"], paths["test_labels"])  # 这里创建测试集对象，包含测试图片和测试标签。

    print("Building network: 784 -> 30 -> 60 -> 10")  # 这里打印网络结构，输入 784 维，两个隐藏层分别是 30 和 60，输出 10 类。
    model = NeuralNetwork(784, 30, 60, 10)  # 这里真正实例化手写神经网络模型。

    print("Start training ...")  # 这里提示训练即将开始。
    print("Pure Python version is slow, so the default training set is limited.")  # 这里说明因为没有使用深度学习框架和向量化库，所以默认限制训练样本数量。
    print("TRAIN_LIMIT =", TRAIN_LIMIT, "TEST_LIMIT =", TEST_LIMIT)  # 这里打印当前训练和测试使用的样本数量。
    train(model, train_dataset, test_dataset)  # 这里调用训练函数，开始执行多轮训练和测试评估。

    final_test_acc = accuracy(model, test_dataset, TEST_LIMIT)  # 训练完成后，再计算一次最终测试准确率。
    print("Final test accuracy =", round(final_test_acc, 4))  # 这里打印四位小数形式的最终测试准确率。
    model.save(SAVE_PATH)  # 这里把训练后的权重和偏置保存到本地文件。
    print("Model saved to:", SAVE_PATH)  # 这里打印模型保存路径，说明程序完整结束。


if __name__ == "__main__":  # 这句判断当前文件是不是被直接运行。
    main()  # 如果是直接运行，就调用 main 函数，从数据准备到训练保存完整执行一遍。
