import numpy as np
from pyspark import SparkContext

if __name__ == "__main__":
    sc = SparkContext(appName="KMeansParallel")
    
    # 1. 读取数据，初始化质心（与非并行版完全一样）
    data_np = np.loadtxt("data.csv", delimiter=",")
    k = 3
    init_centers_np = data_np[:k].copy()
    max_iter = 20
    
    # 广播初始质心，节省网络传输
    centers = init_centers_np
    broadcast_centers = sc.broadcast(centers)
    
    # 2. 将 NumPy 数组转为 RDD
    rdd = sc.parallelize(data_np.tolist())
    
    # 3. 并行化 Map-Reduce 迭代过程
    for i in range(max_iter):
        # Map阶段：每个点计算距离，输出 (簇标签, (坐标数组, 1))
        def map_func(point):
            p = np.array(point)
            dists = np.linalg.norm(p - broadcast_centers.value, axis=1)
            cluster_id = int(np.argmin(dists))
            return (cluster_id, (p, 1))
            
        # Reduce阶段：按簇标签聚合，计算坐标之和和点的总数
        def reduce_func(v1, v2):
            return (v1[0] + v2[0], v1[1] + v2[1])
            
        # 执行并行运算
        mapped = rdd.map(map_func)
        reduced = mapped.reduceByKey(reduce_func)
        results = reduced.collect()
        
        # Driver端更新质心
        new_centers = centers.copy()
        for cid, (sum_pts, count) in results:
            new_centers[cid] = sum_pts / count
            
        # 检查收敛 (误差极小则退出)
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
        
        # 重新广播新质心（无需 unbroadcast）
        broadcast_centers = sc.broadcast(centers)
        
    # 4. 预测最终标签并保存
    def predict_func(point):
        p = np.array(point)
        dists = np.linalg.norm(p - centers, axis=1)
        return int(np.argmin(dists))
        
    labels = rdd.map(predict_func).collect()
    
    np.savetxt("centers_spark.csv", centers, delimiter=",", fmt="%.6f")
    np.savetxt("labels_spark.csv", labels, fmt="%d")
    
    print(f"并行 K-Means 运行完毕！迭代次数: {i+1}")
    print("质心坐标:\n", centers)
    sc.stop()
