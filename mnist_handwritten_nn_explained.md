# `mnist_handwritten_nn.py` 面向傻子逐行讲解

这份文档的目标只有一个：

- 不是炫技。
- 不是讲一堆抽象概念。
- 而是把 [`mnist_handwritten_nn.py`](file:///Users/bytedance/homework/mnist_handwritten_nn.py) 这份代码，按执行顺序一步一步串起来。
- 你看到“第几行”时，我会尽量把那一行代码原样贴出来，再说人话解释。

***

## 先看全局：这个程序到底在干嘛

这份代码做的事情，按时间顺序是：

1. 下载 `MNIST` 数据集。
2. 读取图片和标签。
3. 建一个三层全连接神经网络：`784 -> 30 -> 60 -> 10`。
4. 每次拿一张图片做前向传播，算出 10 个类别的概率。
5. 用真实标签和预测结果算损失。
6. 做反向传播，把误差一层一层往回传。
7. 更新权重和偏置。
8. 训练若干轮后，测试准确率。
9. 把模型参数存盘。

你可以把它理解成一句话：

> 这份代码就是在手写一个最朴素的图片分类器，让它学会把 `28 x 28` 的手写数字图片分到 `0 ~ 9`。

***

## 一、程序从哪里开始跑

### 第286到287行

```python
if __name__ == "__main__":
    main()
```

人话解释：

- `第286行：if __name__ == "__main__":`
  这句的意思是：如果你现在是“直接运行这个文件”，那就执行下面的代码。
- `第287行：main()`
  真正的入口在 `main()`，所以你读代码时，也应该先看 `main()`。

***

## 二、`main()` 主流程

### 第266到283行

```python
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
```

按行拆开看：

- `第266行：def main():`
  这是主函数，整个程序的总指挥。
- `第267行：print("Loading MNIST files ...")`
  提示你：马上要处理数据集了。
- `第268行：paths = ensure_mnist_files(DATA_DIR)`
  这句会去确认 `MNIST` 四个文件在不在，不在就下载。
- `第269行：train_dataset = MNISTDataset(paths["train_images"], paths["train_labels"])`
  构造训练集对象。
- `第270行：test_dataset = MNISTDataset(paths["test_images"], paths["test_labels"])`
  构造测试集对象。
- `第272行：print("Building network: 784 -> 30 -> 60 -> 10")`
  提示你：马上开始建网络。
- `第273行：model = NeuralNetwork(784, 30, 60, 10)`
  这里真的把网络对象建出来了。
- `第275行：print("Start training ...")`
  提示开始训练。
- `第276行：print("Pure Python version is slow, so the default training set is limited.")`
  提醒你：这是纯 Python 版，会比较慢，所以默认没跑全量数据。
- `第277行：print("TRAIN_LIMIT =", TRAIN_LIMIT, "TEST_LIMIT =", TEST_LIMIT)`
  把当前训练/测试样本数量打印出来，方便你确认配置。
- `第278行：train(model, train_dataset, test_dataset)`
  真正开始训练。
- `第280行：final_test_acc = accuracy(model, test_dataset, TEST_LIMIT)`
  训练完以后，再测一次准确率。
- `第281行：print("Final test accuracy =", round(final_test_acc, 4))`
  打印最终测试准确率。
- `第282行：model.save(SAVE_PATH)`
  保存模型参数。
- `第283行：print("Model saved to:", SAVE_PATH)`
  告诉你保存到了哪里。

你应该记住：

> `main()` 不负责具体数学计算，它只负责“组织流程”。

***

## 三、文件最上面的配置区

### 第11到25行

```python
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
```

逐个解释：

- `第11行：BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"`
  这是下载 `MNIST` 的基础网址。
- `第12到17行：FILES = {...}`
  这个字典记录了四个文件名：
  训练图片、训练标签、测试图片、测试标签。
- `第19行：# 直接改这里就行，不需要命令行参数。`
  这句注释是写给你看的，意思是：初学者别折腾命令行参数，直接改下面常量。
- `第20行：DATA_DIR = "./data/mnist"`
  数据集下载到哪个目录。
- `第21行：EPOCHS = 3`
  训练几轮。
- `第22行：LEARNING_RATE = 0.01`
  学习率，决定每次更新迈多大步。
- `第23行：TRAIN_LIMIT = 5000`
  训练时最多取多少张图。
- `第24行：TEST_LIMIT = 1000`
  测试时最多取多少张图。
- `第25行：SAVE_PATH = "./checkpoints/mnist_nn.pkl"`
  模型参数保存位置。

背诵点：

- `EPOCHS` 控制“学几遍”。
- `LEARNING_RATE` 控制“每次改多少”。
- `TRAIN_LIMIT` 和 `TEST_LIMIT` 控制“先喂多少数据”。

***

## 四、最上面的 import 在干嘛

### 第1到8行

```python
#!/usr/bin/env python3
import gzip
import math
import os
import pickle
import random
import struct
import urllib.request
```

逐行解释：

- `第1行：#!/usr/bin/env python3`
  这叫 shebang，告诉系统用 `python3` 来执行这个文件。
- `第2行：import gzip`
  用来读取 `.gz` 压缩文件，因为 `MNIST` 下载下来就是 `.gz`。
- `第3行：import math`
  用来做 `exp`、`log`、`sqrt` 这些数学计算。
- `第4行：import os`
  用来处理目录、路径、文件夹创建。
- `第5行：import pickle`
  用来把模型参数保存到文件。
- `第6行：import random`
  用来随机初始化权重，以及打乱训练样本顺序。
- `第7行：import struct`
  用来按二进制格式解析 `MNIST` 文件头。
- `第8行：import urllib.request`
  用来从网上下载数据集。

这几个都不是“深度学习库”，而是 Python 自带工具。

***

## 五、先下载数据：`download_file` 和 `ensure_mnist_files`

### 第28到42行

```python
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
```

逐行解释：

- `第28行：def download_file(url, save_path):`
  定义一个下载文件函数。
- `第29行：os.makedirs(os.path.dirname(save_path), exist_ok=True)`
  如果目标目录不存在，就先创建目录。
- `第30行：if os.path.exists(save_path):`
  先检查文件是否已经存在。
- `第31行：return`
  如果已经存在，就别重复下载了，直接返回。
- `第32行：print("Downloading", os.path.basename(save_path), "...")`
  打印当前正在下载哪个文件。
- `第33行：urllib.request.urlretrieve(url, save_path)`
  真正执行下载。
- `第36行：def ensure_mnist_files(data_dir):`
  定义一个“确保 `MNIST` 文件都在”的函数。
- `第37行：paths = {}`
  准备一个字典，记录四个文件的本地路径。
- `第38行：for key, filename in FILES.items():`
  遍历前面那个 `FILES` 字典。
- `第39行：save_path = os.path.join(data_dir, filename)`
  拼出本地完整路径。
- `第40行：download_file(BASE_URL + filename, save_path)`
  下载这个文件。
- `第41行：paths[key] = save_path`
  把本地路径记下来。
- `第42行：return paths`
  最后把四个路径一起返回。

一句话总结：

> `ensure_mnist_files()` 的作用就是先把原材料准备好。

***

## 六、读取 MNIST：`MNISTDataset`

这部分很重要，因为神经网络要吃数据，先得把数据读出来。

### 第45到76行

```python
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
```

### 1. 构造函数 `__init__`

- `第45行：class MNISTDataset:`
  定义一个数据集类。
- `第46行：def __init__(self, image_path, label_path):`
  创建对象时，传入图片文件路径和标签文件路径。

下面先读图片文件。

- `第47行：with gzip.open(image_path, "rb") as f:`
  用二进制只读模式打开压缩图片文件。

`第48行：magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))`
读取前 16 个字节，并解析出 4 个整数：
文件类型、图片张数、行数、列数。

- `第49行：if magic != 2051:`
  检查这个文件是不是合法的 `MNIST` 图片文件。
- `第50行：raise ValueError("image file is invalid")`
  如果不是，就直接报错。
- `第51行：self.images = f.read()`
  把后面所有图片原始字节都读进来。
- `第52行：self.num_images = num_images`
  保存图片总数。
- `第53行：self.rows = rows`
  保存行数。
- `第54行：self.cols = cols`
  保存列数。
- `第55行：self.image_size = rows * cols`
  一张图有多少个像素。
  对 `MNIST` 来说就是 `28 * 28 = 784`。

下面再读标签文件。

- `第57行：with gzip.open(label_path, "rb") as f:`
  打开标签文件。
- `第58行：magic, num_labels = struct.unpack(">II", f.read(8))`
  读取前 8 个字节，解析出文件类型和标签数量。
- `第59行：if magic != 2049:`
  检查它是不是合法的标签文件。
- `第60行：raise ValueError("label file is invalid")`
  如果不合法，直接报错。
- `第61行：self.labels = list(f.read())`
  把所有标签读出来，转成列表。
  例如某个元素可能是 `7`，表示这张图是数字 7。

最后做一致性检查。

- `第63行：if self.num_images != num_labels:`
  检查图片数量和标签数量是否一致。
- `第64行：raise ValueError("image count and label count do not match")`
  如果不一致，说明数据有问题，直接报错。

### 2. `__len__`

- `第66行：def __len__(self):`
  让这个对象支持 `len(dataset)`。
- `第67行：return self.num_images`
  返回图片总数。

### 3. `get_input`

- `第69行：def get_input(self, index):`
  取第 `index` 张图片。
- `第70行：start = index * self.image_size`
  算出这一张图片在大字节串里的起始位置。
- `第71行：end = start + self.image_size`
  算出结束位置。
- `第72行：raw = self.images[start:end]`
  把这张图片的原始像素切出来。
- `第73行：return [pixel / 255.0 for pixel in raw]`
  把像素从 `0~255` 归一化到 `0~1`，变成长度为 `784` 的输入向量。

### 4. `get_label`

- `第75行：def get_label(self, index):`
  取第 `index` 张图对应的标签。
- `第76行：return self.labels[index]`
  返回这个标签，比如 `3`、`7`、`9`。

一句话总结：

> `MNISTDataset` 负责把“压缩文件里的二进制垃圾”变成“模型能吃的输入向量和标签”。

***

## 七、几个基础工具函数

这几个函数不神秘，本质就是给后面的神经网络做打杂工作。

### 第79到124行

```python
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
```

### `dot`

- `第79行：def dot(vec_a, vec_b):`
  定义点积函数。
- `第80行：total = 0.0`
  先准备一个总和。
- `第81行：for i in range(len(vec_a)):`
  一个位置一个位置去乘。
- `第82行：total += vec_a[i] * vec_b[i]`
  这是点积核心：对应元素相乘再累加。
- `第83行：return total`
  返回最终结果。

人话：

> 点积就是“这一串数字和那一串数字做加权匹配”。

### `relu_list`

- `第86行：def relu_list(values):`
  对一个列表中的每个值做 `ReLU`。
- `第87行：result = []`
  准备结果列表。
- `第88行：for value in values:`
  逐个处理。
- `第89行：if value > 0.0:`
  如果大于 0。
- `第90行：result.append(value)`
  原样保留。
- `第91到92行：else: result.append(0.0)`
  如果小于等于 0，就变成 0。
- `第93行：return result`
  返回处理后的列表。

### `softmax`

- `第96行：def softmax(values):`
  把一串分数变成概率。
- `第97行：max_value = max(values)`
  先找最大值，后面减掉它，避免指数爆炸。
- `第98行：exp_values = []`
  用来存每个值取指数后的结果。
- `第99行：total = 0.0`
  用来存指数和。
- `第100行：for value in values:`
  遍历每个输出分数。
- `第101行：exp_value = math.exp(value - max_value)`
  先减最大值，再求指数。
- `第102行：exp_values.append(exp_value)`
  保存指数结果。
- `第103行：total += exp_value`
  同时累加总和。
- `第104行：return [value / total for value in exp_values]`
  每个指数值除以总和，得到概率。

### `argmax`

- `第107行：def argmax(values):`
  找最大值所在下标。
- `第108行：best_index = 0`
  先假设第 0 个最大。
- `第109行：best_value = values[0]`
  当前最大值先设成第 0 个。
- `第110行：for i in range(1, len(values)):`
  从第 1 个开始比较。
- `第111行：if values[i] > best_value:`
  如果发现更大的值。
- `第112行：best_value = values[i]`
  更新最大值。
- `第113行：best_index = i`
  更新最大值位置。
- `第114行：return best_index`
  返回最大值位置，也就是预测类别。

### `random_matrix`

- `第117行：def random_matrix(rows, cols, scale):`
  生成一个随机矩阵。
- `第118行：matrix = []`
  准备总矩阵。
- `第119行：for _ in range(rows):`
  一行一行生成。
- `第120行：row = []`
  准备一行。
- `第121行：for _ in range(cols):`
  一列一列生成。
- `第122行：row.append(random.gauss(0.0, scale))`
  按高斯分布随机生成一个数。
- `第123行：matrix.append(row)`
  把这一行塞进矩阵。
- `第124行：return matrix`
  返回矩阵。

***

## 八、建网络：`NeuralNetwork.__init__`

### 第127到135行

```python
class NeuralNetwork:
    def __init__(self, input_dim=784, hidden1=30, hidden2=60, output_dim=10):
        random.seed(42)
        self.w1 = random_matrix(hidden1, input_dim, math.sqrt(2.0 / input_dim))
        self.b1 = [0.0] * hidden1
        self.w2 = random_matrix(hidden2, hidden1, math.sqrt(2.0 / hidden1))
        self.b2 = [0.0] * hidden2
        self.w3 = random_matrix(output_dim, hidden2, math.sqrt(2.0 / hidden2))
        self.b3 = [0.0] * output_dim
```

逐行解释：

- `第127行：class NeuralNetwork:`
  定义神经网络类。
- `第128行：def __init__(self, input_dim=784, hidden1=30, hidden2=60, output_dim=10):`
  指定网络结构。
- `第129行：random.seed(42)`
  固定随机种子，方便复现。
- `第130行：self.w1 = random_matrix(hidden1, input_dim, math.sqrt(2.0 / input_dim))`
  第一层权重，形状可以理解为 `30 x 784`。
- `第131行：self.b1 = [0.0] * hidden1`
  第一层偏置，长度 30。
- `第132行：self.w2 = random_matrix(hidden2, hidden1, math.sqrt(2.0 / hidden1))`
  第二层权重，形状 `60 x 30`。
- `第133行：self.b2 = [0.0] * hidden2`
  第二层偏置，长度 60。
- `第134行：self.w3 = random_matrix(output_dim, hidden2, math.sqrt(2.0 / hidden2))`
  第三层权重，形状 `10 x 60`。
- `第135行：self.b3 = [0.0] * output_dim`
  输出层偏置，长度 10。

你可以把它背成：

- `w1`：输入层到第一隐藏层。
- `w2`：第一隐藏层到第二隐藏层。
- `w3`：第二隐藏层到输出层。

***

## 九、前向传播：`forward`

### 第137到152行

```python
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
```

这部分是整个网络最核心的“往前算”。

### 第一层：输入 -> 隐藏层1

- `第137行：def forward(self, x):`
  输入一张图片 `x`，输出预测概率。
- `第138行：z1 = []`
  准备第一层线性输出。
- `第139行：for j in range(len(self.w1)):`
  对第一隐藏层的每个神经元都算一次。
- `第140行：z1.append(dot(self.w1[j], x) + self.b1[j])`
  公式就是：`权重·输入 + 偏置`。
- `第141行：a1 = relu_list(z1)`
  再过一次 `ReLU` 激活，得到第一层激活值。

### 第二层：隐藏层1 -> 隐藏层2

- `第143行：z2 = []`
  准备第二层线性输出。
- `第144行：for j in range(len(self.w2)):`
  对第二隐藏层每个神经元重复同样操作。
- `第145行：z2.append(dot(self.w2[j], a1) + self.b2[j])`
  公式还是 `权重·上一层输出 + 偏置`。
- `第146行：a2 = relu_list(z2)`
  再做一次 `ReLU`。

### 第三层：隐藏层2 -> 输出层

- `第148行：z3 = []`
  准备输出层线性结果。
- `第149行：for j in range(len(self.w3)):`
  对 10 个输出神经元分别计算。
- `第150行：z3.append(dot(self.w3[j], a2) + self.b3[j])`
  得到 10 个原始分数。
- `第151行：probs = softmax(z3)`
  把 10 个分数变成 10 个概率。
- `第152行：return probs, (x, z1, a1, z2, a2)`
  返回预测概率，同时把中间结果缓存起来，后面反向传播要用。

一句话总结：

> `forward()` 就是在做：输入图片 -> 一层一层算 -> 最后得到 10 个类别概率。

***

## 十、预测函数：`predict`

### 第154到156行

```python
def predict(self, x):
    probs, _ = self.forward(x)
    return argmax(probs)
```

逐行解释：

- `第154行：def predict(self, x):`
  定义预测函数。
- `第155行：probs, _ = self.forward(x)`
  先做前向传播。
- `第156行：return argmax(probs)`
  返回最大概率对应的类别。

人话：

> 概率最大的那个数字，就是模型认为最像的答案。

***

## 十一、单样本训练：`train_one_sample`

这是整份代码最难的一段，也是最值得你吃透的一段。

### 第158到205行

```python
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
```

这段可以分成 5 步。

### 第 1 步：先正向算一遍

- `第158行：def train_one_sample(self, x, label, lr):`
  用一张样本训练一次。
- `第159行：probs, cache = self.forward(x)`
  先做前向传播，拿到预测概率和缓存。
- `第160行：x, z1, a1, z2, a2 = cache`
  把缓存拆开，后面反向传播要用。
- `第161行：loss = -math.log(max(probs[label], 1e-12))`
  计算交叉熵损失。
  如果真实标签那一项的概率越大，损失越小。
- `第162行：prediction = argmax(probs)`
  顺手拿到当前预测类别。

### 第 2 步：先从输出层开始反传

- `第164行：dz3 = probs[:]`
  先复制一份输出概率。
- `第165行：dz3[label] -= 1.0`
  这句特别关键。
  对 `softmax + 交叉熵` 来说，输出层梯度可以直接写成：
  `预测概率 - 真实 one-hot`。

举个例子：

- 假设预测概率是 `[0.1, 0.2, 0.7]`
- 真实标签是第 `1` 类
- 那 one-hot 就是 `[0, 1, 0]`
- 所以梯度就是 `[0.1, -0.8, 0.7]`

### 第 3 步：把误差传回第二隐藏层

- `第167行：da2 = [0.0] * len(a2)`
  先准备第二隐藏层激活值的梯度。
- `第168行：for j in range(len(self.w3)):`
  遍历输出层每个神经元。
- `第169行：for k in range(len(a2)):`
  遍历第二隐藏层每个神经元。
- `第170行：da2[k] += self.w3[j][k] * dz3[j]`
  把输出层误差乘对应权重，往回加到 `a2`。

接着过 `ReLU` 的导数。

- `第172行：dz2 = [0.0] * len(z2)`
  准备第二隐藏层线性输出的梯度。
- `第173行：for k in range(len(z2)):`
  逐个位置处理。
- `第174行：if z2[k] > 0.0:`
  `ReLU` 在大于 0 时导数是 1。
- `第175行：dz2[k] = da2[k]`
  所以梯度原样传过去。

如果 `z2[k] <= 0`，这里就保持 0，不往前传。

### 第 4 步：把误差继续传回第一隐藏层

- `第177行：da1 = [0.0] * len(a1)`
  准备第一隐藏层激活值梯度。
- `第178行：for j in range(len(self.w2)):`
  遍历第二层神经元。
- `第179行：for k in range(len(a1)):`
  遍历第一层神经元。
- `第180行：da1[k] += self.w2[j][k] * dz2[j]`
  按权重继续反传。

接着过第一层 `ReLU`。

- `第182行：dz1 = [0.0] * len(z1)`
  准备第一层线性输出梯度。
- `第183行：for k in range(len(z1)):`
  逐个处理。
- `第184行：if z1[k] > 0.0:`
  只有大于 0 的地方梯度能过。
- `第185行：dz1[k] = da1[k]`
  把梯度传给第一层。

### 第 5 步：用梯度更新参数

先更新第三层参数。

- `第187行：for j in range(len(self.w3)):`
  遍历输出层每个神经元。
- `第188行：grad_b = dz3[j]`
  偏置梯度就是这一项误差本身。
- `第189行：self.b3[j] -= lr * grad_b`
  更新第三层偏置。
- `第190行：for k in range(len(a2)):`
  遍历上一层每个输入。
- `第191行：self.w3[j][k] -= lr * grad_b * a2[k]`
  更新第三层权重。
  这里本质上是：
  `权重 = 权重 - 学习率 * 梯度`

再更新第二层参数。

- `第193行：for j in range(len(self.w2)):`
  遍历第二层神经元。
- `第194行：grad_b = dz2[j]`
  第二层偏置梯度。
- `第195行：self.b2[j] -= lr * grad_b`
  更新第二层偏置。
- `第196行：for k in range(len(a1)):`
  遍历第一层输出。
- `第197行：self.w2[j][k] -= lr * grad_b * a1[k]`
  更新第二层权重。

最后更新第一层参数。

- `第199行：for j in range(len(self.w1)):`
  遍历第一层神经元。
- `第200行：grad_b = dz1[j]`
  第一层偏置梯度。
- `第201行：self.b1[j] -= lr * grad_b`
  更新第一层偏置。
- `第202行：for k in range(len(x)):`
  遍历原始输入 784 维。
- `第203行：self.w1[j][k] -= lr * grad_b * x[k]`
  更新第一层权重。

最后返回训练结果。

- `第205行：return loss, prediction`
  返回这次训练的损失和预测结果。

你一定要抓住这段的主线：

1. 先正向算出结果。
2. 从输出层算误差。
3. 误差一层一层往回传。
4. 每一层按梯度更新参数。

***

## 十二、保存模型：`save`

### 第207到220行

```python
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
```

逐行解释：

- `第207行：def save(self, save_path):`
  定义保存函数。
- `第208行：os.makedirs(os.path.dirname(save_path), exist_ok=True)`
  先保证目标目录存在。
- `第209行：with open(save_path, "wb") as f:`
  用二进制写模式打开文件。
- `第210行：pickle.dump(`
  把 Python 对象序列化后写进文件。
- `第211到218行：{...}`
  要保存的是 6 个参数：`w1 b1 w2 b2 w3 b3`。
- `第220行：)`
  保存结束。

***

## 十三、样本下标工具：`make_index_list`

### 第223到229行

```python
def make_index_list(total_size, limit, shuffle):
    if limit is None or limit <= 0 or limit > total_size:
        limit = total_size
    indices = list(range(total_size))
    if shuffle:
        random.shuffle(indices)
    return indices[:limit]
```

逐行解释：

- `第223行：def make_index_list(total_size, limit, shuffle):`
  生成一个样本下标列表。
- `第224行：if limit is None or limit <= 0 or limit > total_size:`
  如果限制值不合法。
- `第225行：limit = total_size`
  那就默认用全部样本。
- `第226行：indices = list(range(total_size))`
  先生成 `[0, 1, 2, ..., total_size-1]`。
- `第227行：if shuffle:`
  如果要求打乱。
- `第228行：random.shuffle(indices)`
  就把顺序打乱。
- `第229行：return indices[:limit]`
  最后只取前 `limit` 个。

***

## 十四、计算准确率：`accuracy`

### 第232到240行

```python
def accuracy(model, dataset, limit):
    indices = make_index_list(len(dataset), limit, False)
    correct = 0
    for index in indices:
        x = dataset.get_input(index)
        y = dataset.get_label(index)
        if model.predict(x) == y:
            correct += 1
    return correct / len(indices)
```

逐行解释：

- `第232行：def accuracy(model, dataset, limit):`
  定义准确率函数。
- `第233行：indices = make_index_list(len(dataset), limit, False)`
  取一批测试下标，不打乱。
- `第234行：correct = 0`
  正确数先设成 0。
- `第235行：for index in indices:`
  一个样本一个样本去测。
- `第236行：x = dataset.get_input(index)`
  取输入图片。
- `第237行：y = dataset.get_label(index)`
  取真实标签。
- `第238行：if model.predict(x) == y:`
  如果预测对了。
- `第239行：correct += 1`
  正确数加一。
- `第240行：return correct / len(indices)`
  正确数除以总数，就是准确率。

***

## 十五、训练总循环：`train`

### 第243到263行

```python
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
```

逐行解释：

- `第243行：def train(model, train_dataset, test_dataset):`
  定义训练总函数。
- `第244行：for epoch in range(1, EPOCHS + 1):`
  一轮一轮训练。
- `第245行：indices = make_index_list(len(train_dataset), TRAIN_LIMIT, True)`
  生成本轮训练要用的样本下标，并打乱。
- `第246行：total_loss = 0.0`
  这一轮总损失先清零。
- `第247行：train_correct = 0`
  这一轮训练集答对数先清零。

进入内层循环。

- `第249行：for index in indices:`
  逐个训练样本。
- `第250行：x = train_dataset.get_input(index)`
  拿这张图的输入向量。
- `第251行：y = train_dataset.get_label(index)`
  拿这张图的真实标签。
- `第252行：loss, prediction = model.train_one_sample(x, y, LEARNING_RATE)`
  这句最关键：
  用一张图训练一次，同时返回损失和预测结果。
- `第253行：total_loss += loss`
  把损失累加起来。
- `第254行：if prediction == y:`
  如果预测对了。
- `第255行：train_correct += 1`
  训练正确数加一。

一轮结束后统计结果。

- `第257行：avg_loss = total_loss / len(indices)`
  平均损失。
- `第258行：train_acc = train_correct / len(indices)`
  训练准确率。
- `第259行：test_acc = accuracy(model, test_dataset, TEST_LIMIT)`
  测试准确率。
- `第260到262行：print(...)`
  把这一轮训练结果打印出来。

这段你可以背成：

> `train()` 就是外面套 epoch，里面一张图一张图地调 `train_one_sample()`。

***

## 十六、把执行顺序真的串起来

你第一次读代码，最容易迷路。

所以我直接把程序真正的执行路线，按顺序给你串起来：

1. 运行文件后，先到 `第286到287行`：
   ```python
   if __name__ == "__main__":
       main()
   ```
2. 进入 `main()`，先执行 `第268行`：
   ```python
   paths = ensure_mnist_files(DATA_DIR)
   ```
   这会调用 `第36到42行` 的 `ensure_mnist_files()`。
3. `ensure_mnist_files()` 内部又会调 `第28到33行` 的 `download_file()`。
4. 文件准备好后，回到 `main()`，执行 `第269到270行`：
   ```python
   train_dataset = MNISTDataset(paths["train_images"], paths["train_labels"])
   test_dataset = MNISTDataset(paths["test_images"], paths["test_labels"])
   ```
   这会进入 `第46到64行` 的 `MNISTDataset.__init__()`，把数据真正读进来。
5. 接着执行 `第273行`：
   ```python
   model = NeuralNetwork(784, 30, 60, 10)
   ```
   这会进入 `第128到135行`，创建权重和偏置。
6. 再执行 `第278行`：
   ```python
   train(model, train_dataset, test_dataset)
   ```
   进入训练总循环。
7. 在 `train()` 里，每个样本都会走到 `第252行`：
   ```python
   loss, prediction = model.train_one_sample(x, y, LEARNING_RATE)
   ```
8. `train_one_sample()` 里先走 `第159行`：
   ```python
   probs, cache = self.forward(x)
   ```
   也就是先正向传播。
9. 然后继续在 `train_one_sample()` 内做：
   - 算损失：`第161行`
   - 算输出层梯度：`第164到165行`
   - 反传到第二层：`第167到175行`
   - 反传到第一层：`第177到185行`
   - 更新第三层参数：`第187到191行`
   - 更新第二层参数：`第193到197行`
   - 更新第一层参数：`第199到203行`
10. 一个 epoch 结束后，`train()` 会调用 `第259行`：
    ```python
    test_acc = accuracy(model, test_dataset, TEST_LIMIT)
    ```
    计算测试集准确率。
11. 全部训练结束后，回到 `main()`，执行：
    ```python
    final_test_acc = accuracy(model, test_dataset, TEST_LIMIT)
    model.save(SAVE_PATH)
    ```
    先测最终准确率，再保存参数。

你只要记住这条主线，整份代码就不容易乱：

> `main -> ensure_mnist_files -> MNISTDataset -> NeuralNetwork -> train -> train_one_sample -> forward -> backward/update -> accuracy -> save`

***

## 十七、最核心的数学关系，翻成人话

你现在不用死记公式，先记人话版本。

### 1. 前向传播

每层都在干一件事：

```python
输出 = 权重和输入做点积 + 偏置
激活值 = ReLU(输出)
```

到了最后一层：

```python
概率 = softmax(最后一层分数)
```

### 2. 损失函数

代码是：

```python
loss = -math.log(max(probs[label], 1e-12))
```

人话：

- 如果真实类别的概率很大，`loss` 就小。
- 如果真实类别的概率很小，`loss` 就大。

### 3. 反向传播

代码里最关键的一句是：

```python
dz3 = probs[:]
dz3[label] -= 1.0
```

人话：

- 预测太高的类别，要往下压。
- 真实类别如果预测不够高，要往上提。

### 4. 参数更新

所有更新本质都长这样：

```python
参数 = 参数 - 学习率 * 梯度
```

这就是“沿着让损失下降的方向改参数”。

***

## 十八、你现在最该背的 10 句话

1. `main()` 只负责串流程，不负责具体数学。
2. `MNISTDataset` 负责把文件变成输入和标签。
3. 一张图片会被拉平成 `784` 维向量。
4. 网络结构是 `784 -> 30 -> 60 -> 10`。
5. `forward()` 负责从前往后算概率。
6. `predict()` 负责取最大概率对应类别。
7. `train_one_sample()` 是单样本训练核心。
8. `dz3 = probs[:] ; dz3[label] -= 1.0` 是输出层误差。
9. 每层更新都在做 `参数 -= 学习率 * 梯度`。
10. `train()` 是按 epoch 调很多次 `train_one_sample()`。

***

## 十九、如果你继续往下学，建议你下一步看哪里

如果你现在已经能顺着这份文档看懂主线，下一步最值得啃的是这三块：

1. [`forward`](file:///Users/bytedance/homework/mnist_handwritten_nn.py#L137-L152)
   先吃透前向传播。
2. [`train_one_sample`](file:///Users/bytedance/homework/mnist_handwritten_nn.py#L158-L205)
   再吃透反向传播和参数更新。
3. [`train`](file:///Users/bytedance/homework/mnist_handwritten_nn.py#L243-L263)
   最后理解训练循环怎么把单样本训练组织起来。

如果你愿意，我下一步还能继续给你出一版：

- “只讲反向传播”的专项讲解版
- “拿一个 2 维小例子手算一遍”的手推版
- “考试/口述背诵版”

