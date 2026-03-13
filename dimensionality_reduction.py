"""
降维模块
实现PCA和LDA降维方法
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA


def apply_pca(X_train, X_test, n_components):
    """
    应用PCA降维

    参数:
        X_train: 训练数据
        X_test: 测试数据
        n_components: 目标维度

    返回:
        X_train_reduced: 降维后的训练数据
        X_test_reduced: 降维后的测试数据
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_train_reduced = pca.fit_transform(X_train)
    X_test_reduced = pca.transform(X_test)

    return X_train_reduced, X_test_reduced


def apply_lda(X_train, y_train, X_test, n_components):
    """
    应用LDA降维

    参数:
        X_train: 训练数据
        y_train: 训练标签
        X_test: 测试数据
        n_components: 目标维度

    返回:
        X_train_reduced: 降维后的训练数据
        X_test_reduced: 降维后的测试数据

    注意: LDA最多只能降到(类别数-1)维
    """
    n_classes = len(np.unique(y_train))
    max_components = n_classes - 1

    if n_components > max_components:
        raise ValueError(f"LDA最多只能降到{max_components}维 (类别数-1)")

    lda = LDA(n_components=n_components)
    X_train_reduced = lda.fit_transform(X_train, y_train)
    X_test_reduced = lda.transform(X_test)

    return X_train_reduced, X_test_reduced
