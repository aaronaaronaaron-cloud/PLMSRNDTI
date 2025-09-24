import os
import numpy as np
from numpy import linalg as LA
import pandas as pd
from numpy.linalg import norm

def svt(A, tol):
    U, s, VT = LA.svd(A, full_matrices=False)
    shrink_s = s - tol
    shrink_s[shrink_s < 0] = 0
    S = np.diag(shrink_s)
    return U @ S @ VT

def C1_mat_update(A_mat, lambda3_mat, mu3, beta1):
    tol = beta1 / mu3
    return svt(A_mat + lambda3_mat / mu3, tol)

def C2_mat_update(A_mat, lambda2_mat, mu2, beta2):
    thresh = beta2 / mu2
    C2_tmp = A_mat + lambda2_mat / mu2
    Y1 = C2_tmp - thresh
    Y1[Y1 < 0] = 0
    Y2 = C2_tmp + thresh
    Y2[Y2 > 0] = 0
    return Y1 + Y2

def C3_mat_update(lambdav, nv, mu4, A_mat, lambda4_mat, C_sum_mat):
    coeff = 1.0 / (2 * lambdav * (nv - 1) + mu4 + 1e-4)
    return coeff * (2 * lambdav * C_sum_mat + mu4 * A_mat + lambda4_mat)

def A_mat_update(X_mat, mu1, mu2, mu3, mu4, C1_mat, C2_mat, C3_mat, lambda1_mat, lambda2_mat, lambda3_mat, lambda4_mat):
    K = X_mat.T @ X_mat
    invmat = mu1 * K + (mu2 + mu3 + mu4) * np.identity(K.shape[0])
    fore_mat = LA.inv(invmat)
    behind_mat = (mu1 * K +
                  mu2 * (C2_mat - lambda2_mat / mu2) +
                  mu3 * (C1_mat - lambda3_mat / mu3) +
                  mu4 * (C3_mat - lambda4_mat / mu4) +
                  X_mat.T @ lambda1_mat)
    return fore_mat @ behind_mat

def load_csv_features(path):
    return pd.read_csv(path, header=None).values.astype(np.float64)

def save_similarity_matrix(matrix, out_path):
    pd.DataFrame(matrix).to_csv(out_path, header=False, index=False)

# ========= 主流程 =========
if __name__ == "__main__":
    # Step 1: 读入三个CSV指纹矩阵（行=药物，列=特征）
    path = "../../../../dataset/"
    dataset = "Human"
    macc_file = "/drug_MACCS.csv"
    morgan_file = "/drug_Morgan.csv"
    rdkit_file = "/drug_fingerprint.csv"
    X1 = load_csv_features(path+dataset+macc_file).T   # shape: [features, samples]
    X2 = load_csv_features(path+dataset+morgan_file).T
    X3 = load_csv_features(path+dataset+rdkit_file).T
    X = [X1, X2, X3]

    n = X1.shape[1]  # 药物个数
    nv = len(X)      # 视图数（3）

    # Step 2: 参数设定
    mu, mu_max, pho = 10, 1e6, 1.2
    beta1, beta2, lambdav = 0.7, 0.3, 0.3
    iter_max, err_th = 100, 1e-6

    # Step 3: 初始化变量
    A = np.zeros((nv, n, n))
    C1 = np.zeros((nv, n, n))
    C2 = np.zeros((nv, n, n))
    C3 = np.zeros((nv, n, n))
    A_prev = np.zeros((nv, n, n))
    lambda1 = [np.zeros((X[i].shape[0], X[i].shape[1])) for i in range(nv)]
    lambda2 = np.zeros((nv, n, n))
    lambda3 = np.zeros((nv, n, n))
    lambda4 = np.zeros((nv, n, n))

    converged = False
    iter = 0

    while iter < iter_max and not converged:
        iter += 1
        mu1 = mu2 = mu3 = mu4 = mu
        C_sum = np.zeros((nv, n, n))

        for v in range(nv):
            for v_tmp in range(nv):
                if v_tmp != v:
                    C_sum[v] += C2[v_tmp]

        for i in range(nv):
            A_prev[i] = A[i]
            A[i] = A_mat_update(X[i], mu1, mu2, mu3, mu4,
                                C1[i], C2[i], C3[i],
                                lambda1[i], lambda2[i], lambda3[i], lambda4[i])
            C2[i] = C2_mat_update(A[i], lambda2[i], mu2, beta2)
            C2[i] -= np.diag(np.diagonal(C2[i]))
            C1[i] = C1_mat_update(A[i], lambda3[i], mu3, beta1)
            C3[i] = C3_mat_update(lambdav, nv, mu4, A[i], lambda4[i], C_sum[i])

            lambda1[i] += mu1 * (X[i] - X[i] @ A[i])
            lambda2[i] += mu2 * (A[i] - C2[i])
            lambda3[i] += mu3 * (A[i] - C1[i])
            lambda4[i] += mu4 * (A[i] - C3[i])

        # 判断是否收敛
        converged = True
        for j in range(nv):
            err1 = np.max(abs(A[j] - C1[j]))
            err2 = np.max(abs(A[j] - C2[j]))
            err3 = np.max(abs(A[j] - C3[j]))
            err4 = np.max(abs(A_prev[j] - A[j]))
            if max(err1, err2, err3, err4) > err_th:
                converged = False
                break
        mu = min(mu * pho, mu_max)

    # Step 4: 融合视图相似性矩阵
    C_avg = np.mean(C2, axis=0)
    drug_similarity = np.abs(C_avg) + np.abs(C_avg.T)

    # Step 5: 保存为CSV
    save_similarity_matrix(drug_similarity, path+dataset+"drug_similarity.csv")
    print("已保存融合后的药物相似性矩阵到 drug_similarity.csv")
