"""
分类与评估模块
实现分类器训练、预测和维度遍历实验
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from dimensionality_reduction import apply_pca, apply_lda


def train_and_evaluate(X_train, y_train, X_test, y_test):
    """
    训练KNN分类器并评估准确率

    参数:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        y_test: 测试标签

    返回:
        accuracy: 分类准确率
    """
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return accuracy


def run_pca_experiment(X_train, y_train, X_test, y_test, dimensions):
    """
    运行PCA降维实验

    参数:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        y_test: 测试标签
        dimensions: 要测试的维度列表

    返回:
        results: 字典，键为维度，值为准确率
    """
    results = {}

    for dim in dimensions:
        print(f"  维度={dim}...", end=" ")

        X_train_reduced, X_test_reduced = apply_pca(X_train, X_test, dim)
        accuracy = train_and_evaluate(X_train_reduced, y_train, X_test_reduced, y_test)

        results[dim] = accuracy
        print(f"准确率={accuracy*100:.2f}%")

    return results


def run_lda_experiment(X_train, y_train, X_test, y_test, dimensions):
    """
    运行LDA降维实验

    参数:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        y_test: 测试标签
        dimensions: 要测试的维度列表

    返回:
        results: 字典，键为维度，值为准确率
    """
    results = {}
    n_classes = len(np.unique(y_train))
    max_dim = n_classes - 1

    for dim in dimensions:
        if dim > max_dim:
            print(f"  维度={dim}: 跳过 (LDA最多支持{max_dim}维)")
            continue

        print(f"  维度={dim}...", end=" ")

        X_train_reduced, X_test_reduced = apply_lda(X_train, y_train, X_test, dim)
        accuracy = train_and_evaluate(X_train_reduced, y_train, X_test_reduced, y_test)

        results[dim] = accuracy
        print(f"准确率={accuracy*100:.2f}%")

    return results
