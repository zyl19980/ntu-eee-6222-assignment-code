"""
可视化模块
绘制准确率-维度曲线
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_accuracy_curves(pca_results, lda_results, output_path):
    """
    绘制PCA和LDA的准确率-维度曲线

    参数:
        pca_results: PCA实验结果字典 {维度: 准确率}
        lda_results: LDA实验结果字典 {维度: 准确率}
        output_path: 输出图片路径
    """
    plt.figure(figsize=(12, 7))

    pca_dims = sorted(pca_results.keys())
    pca_accs = [pca_results[d] * 100 for d in pca_dims]

    lda_dims = sorted(lda_results.keys())
    lda_accs = [lda_results[d] * 100 for d in lda_dims]

    plt.plot(pca_dims, pca_accs, 'b-o', linewidth=2, markersize=6, label='PCA')
    plt.plot(lda_dims, lda_accs, 'r--s', linewidth=2, markersize=6, label='LDA')

    pca_max_idx = np.argmax(pca_accs)
    pca_max_dim = pca_dims[pca_max_idx]
    pca_max_acc = pca_accs[pca_max_idx]
    plt.plot(pca_max_dim, pca_max_acc, 'b*', markersize=15, label=f'PCA峰值 (维度={pca_max_dim}, 准确率={pca_max_acc:.2f}%)')

    if lda_accs:
        lda_max_idx = np.argmax(lda_accs)
        lda_max_dim = lda_dims[lda_max_idx]
        lda_max_acc = lda_accs[lda_max_idx]
        plt.plot(lda_max_dim, lda_max_acc, 'r*', markersize=15, label=f'LDA峰值 (维度={lda_max_dim}, 准确率={lda_max_acc:.2f}%)')

    plt.xlabel('维度', fontsize=14)
    plt.ylabel('分类准确率 (%)', fontsize=14)
    plt.title('降维维度对分类准确率的影响', fontsize=16, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.xscale('log')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n图表已保存到: {output_path}")
    plt.close()
