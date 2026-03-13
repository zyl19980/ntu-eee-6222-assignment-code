"""
主程序
执行完整的降维与分类实验
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
from classification import run_pca_experiment, run_lda_experiment
from visualization import plot_accuracy_curves


def load_and_preprocess_data():
    """
    加载并预处理MNIST数据集

    返回:
        X_train: 训练数据
        X_test: 测试数据
        y_train: 训练标签
        y_test: 测试标签
    """
    print("正在加载MNIST数据集...")
    mnist = fetch_openml('mnist_784', version=1, parser='auto')
    X, y = mnist.data, mnist.target.astype(int)

    print(f"数据集大小: {X.shape[0]} 样本, {X.shape[1]} 特征")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")

    print("正在标准化数据...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def main():
    """
    主函数
    """
    print("=" * 60)
    print("数据降维与分类性能实验")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_and_preprocess_data()

    dimensions = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 784]

    print("\n" + "=" * 60)
    print("运行PCA实验...")
    print("=" * 60)
    pca_results = run_pca_experiment(X_train, y_train, X_test, y_test, dimensions)

    print("\n" + "=" * 60)
    print("运行LDA实验...")
    print("=" * 60)
    lda_results = run_lda_experiment(X_train, y_train, X_test, y_test, dimensions)

    os.makedirs('results', exist_ok=True)

    print("\n" + "=" * 60)
    print("保存实验结果...")
    print("=" * 60)

    results_df = pd.DataFrame({
        '维度': dimensions,
        'PCA准确率': [pca_results.get(d, np.nan) for d in dimensions],
        'LDA准确率': [lda_results.get(d, np.nan) for d in dimensions]
    })
    results_df.to_csv('results/experiment_results.csv', index=False, encoding='utf-8-sig')
    print("实验数据已保存到: results/experiment_results.csv")

    plot_accuracy_curves(pca_results, lda_results, 'results/accuracy_vs_dimension.png')

    print("\n" + "=" * 60)
    print("实验统计信息")
    print("=" * 60)

    pca_max_dim = max(pca_results, key=pca_results.get)
    pca_max_acc = pca_results[pca_max_dim]
    print(f"PCA最佳维度: {pca_max_dim}, 准确率: {pca_max_acc*100:.2f}%")

    if lda_results:
        lda_max_dim = max(lda_results, key=lda_results.get)
        lda_max_acc = lda_results[lda_max_dim]
        print(f"LDA最佳维度: {lda_max_dim}, 准确率: {lda_max_acc*100:.2f}%")

    print(f"原始784维PCA准确率: {pca_results[784]*100:.2f}%")

    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
