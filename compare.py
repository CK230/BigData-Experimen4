import numpy as np

# 1. 加载质心
centers_np = np.loadtxt("centers_numpy.csv", delimiter=",")
centers_spark = np.loadtxt("centers_spark.csv", delimiter=",")

# 为了消除簇标签排列顺序不同（如 A 簇被标为0或1）的影响，对质心按坐标排序
# 按第一列（X坐标）排序
centers_np = centers_np[np.argsort(centers_np[:, 0])]
centers_spark = centers_spark[np.argsort(centers_spark[:, 0])]

# 2. 计算最大误差
diff = np.abs(centers_np - centers_spark)
max_diff = np.max(diff)

print("-" * 40)
print(f"非并行质心:\n{centers_np}")
print(f"并行质心:\n{centers_spark}")
print(f"质心最大误差: {max_diff:.8e}")

if max_diff < 1e-5:
    print("✅ 结论：非并行与并行 K-Means 结果【完全一致】！")
else:
    print("❌ 结论：结果不一致，请检查。")
print("-" * 40)
