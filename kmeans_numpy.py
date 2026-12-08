import numpy as np

def kmeans_numpy(data, k, init_centers, max_iter=20):
    centers = init_centers.copy()
    labels = None
    actual_iters = max_iter
    for i in range(max_iter):
        dists = np.linalg.norm(data[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        
        if labels is not None and np.array_equal(labels, new_labels):
            actual_iters = i + 1
            break
        labels = new_labels
        
        for ci in range(k):
            pts = data[labels == ci]
            if len(pts) > 0:
                centers[ci] = pts.mean(axis=0)
    return centers, labels, actual_iters

if __name__ == "__main__":
    data = np.loadtxt("data.csv", delimiter=",")
    k = 3
    # 固定初始质心取前 3 个点
    init_centers = data[:k].copy() 
    
    # 接收返回的迭代次数
    centers, labels, iters = kmeans_numpy(data, k, init_centers)
    np.savetxt("centers_numpy.csv", centers, delimiter=",", fmt="%.6f")
    np.savetxt("labels_numpy.csv", labels, fmt="%d")
    
    print(f"非并行 K-Means 运行完毕！迭代次数: {iters}")
    print("质心坐标:\n", centers)
