import numpy as np

# 生成 1000 个二维数据点，分 3 个簇
np.random.seed(42)
data = np.vstack([
    np.random.randn(333, 2) + [0, 0],
    np.random.randn(333, 2) + [5, 5],
    np.random.randn(334, 2) + [0, 5]
])
np.savetxt("data.csv", data, delimiter=",", fmt="%.6f")
print("成功生成 data.csv，共 1000 行")
