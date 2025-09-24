import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import pandas as pd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

def svt(A, tol):
    # A: tensor (m,n)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    shrink_S = torch.clamp(S - tol, min=0)
    S_mat = torch.diag(shrink_S)
    svtm = U @ S_mat @ Vh
    return svtm

def C1_mat_update(A_mat, lambda3_mat, mu3, beta1):
    tol = beta1 / mu3
    lambda_mu_3 = lambda3_mat / mu3
    C1_tmp_mat = A_mat + lambda_mu_3
    C1_mat = svt(C1_tmp_mat, tol)
    return C1_mat

def C2_mat_update(A_mat, lambda2_mat, mu2, beta2):
    thresh = beta2 / mu2
    lambda_mu_2 = lambda2_mat / mu2
    C2_tmp_mat = A_mat + lambda_mu_2
    Y1 = C2_tmp_mat - thresh
    Y1 = torch.where(Y1 < 0, torch.zeros_like(Y1), Y1)
    Y2 = C2_tmp_mat + thresh
    Y2 = torch.where(Y2 > 0, torch.zeros_like(Y2), Y2)
    C2_mat = Y1 + Y2
    return C2_mat

def C3_mat_update(lambdav, nv, mu4, A_mat, lambda4_mat, C_sum_mat):
    invcoeff = 2 * lambdav * (nv - 1) + mu4
    coeff = 1.0 / (invcoeff + 1e-4)
    C3_tmp_mat = 2 * lambdav * C_sum_mat + mu4 * A_mat + lambda4_mat
    C3_mat = coeff * C3_tmp_mat
    return C3_mat

def A_mat_update(X_mat, mu1, mu2, mu3, mu4,
                 C1_mat, C2_mat, C3_mat,
                 lambda1_mat, lambda2_mat, lambda3_mat, lambda4_mat):
    K = X_mat.T @ X_mat
    n = C1_mat.shape[0]
    invmat = mu1 * K + (mu2 + mu3 + mu4) * torch.eye(n, device=device)
    behind_mat = (mu1 * K +
                  mu2 * (C2_mat - lambda2_mat / mu2) +
                  mu3 * (C1_mat - lambda3_mat / mu3) +
                  mu4 * (C3_mat - lambda4_mat / mu4) +
                  X_mat.T @ lambda1_mat)
    A_mat = torch.linalg.solve(invmat, behind_mat)
    return A_mat

if __name__ == "__main__":
    # 你的config文件要确保这些路径正确
    path = "../../../../dataset/BioSNAP/"

    AAC_file = path+"protein_AAC.csv"
    CTD_file = path+"protein_CTD.csv"
    Moran_file = path+"protein_Moran.csv"
    PAAC_file = path+"protein_PAAC.csv"

    mu = 10
    beta1 = 0.7     # determining rank
    lambdav = 0.3
    beta2 = 0.3     # determining sparsity
    mu_max = 1e6
    pho = 1.2
    iter_max = 100
    err_th = 1e-6



    # 读取特征，转为torch tensor，转置后放GPU
    aac = torch.tensor(pd.read_csv(AAC_file, header=None).values, dtype=torch.float32, device=device).T
    ctd = torch.tensor(pd.read_csv(CTD_file, header=None).values, dtype=torch.float32, device=device).T
    moran = torch.tensor(pd.read_csv(Moran_file, header=None).values, dtype=torch.float32, device=device).T
    paac = torch.tensor(pd.read_csv(PAAC_file, header=None).values, dtype=torch.float32, device=device).T

    X = [aac, ctd, moran, paac]

    n = aac.shape[1]  # 样本数
    nv = len(X)       # 视图数

    # 初始化拉格朗日乘子等参数张量，全0且放GPU
    lambda1 = [torch.zeros_like(x) for x in X]
    lambda2 = torch.zeros((nv, n, n), device=device)
    lambda3 = torch.zeros((nv, n, n), device=device)
    lambda4 = torch.zeros((nv, n, n), device=device)

    A = torch.zeros((nv, n, n), device=device)
    C1 = torch.zeros((nv, n, n), device=device)
    C2 = torch.zeros((nv, n, n), device=device)
    C3 = torch.zeros((nv, n, n), device=device)
    A_prev = torch.zeros((nv, n, n), device=device)

    iter_count = 0
    converged = False

    while iter_count < iter_max and not converged:
        iter_count += 1
        print(f"Iteration {iter_count}")

        mu1 = mu2 = mu3 = mu4 = mu
        C_sum = torch.zeros((nv, n, n), device=device)

        for v in range(nv):
            for v_tmp in range(nv):
                if v_tmp != v:
                    C_sum[v] += C2[v_tmp]

        for i in range(nv):
            A_prev[i] = A[i].clone()
            A[i] = A_mat_update(X[i], mu1, mu2, mu3, mu4, C1[i], C2[i], C3[i],
                                lambda1[i], lambda2[i], lambda3[i], lambda4[i])

            C2[i] = C2_mat_update(A[i], lambda2[i], mu2, beta2)
            # 对角线置0
            diag_idx = torch.arange(n)
            C2[i][diag_idx, diag_idx] = 0.0

            C1[i] = C1_mat_update(A[i], lambda3[i], mu3, beta1)
            C3[i] = C3_mat_update(lambdav, nv, mu4, A[i], lambda4[i], C_sum[i])

            lambda1[i] = lambda1[i] + mu1 * (X[i] - X[i] @ A[i])
            lambda2[i] = lambda2[i] + mu2 * (A[i] - C2[i])
            lambda3[i] = lambda3[i] + mu3 * (A[i] - C1[i])
            lambda4[i] = lambda4[i] + mu4 * (A[i] - C3[i])

        converged = True
        for j in range(nv):
            err1 = torch.max(torch.abs(A[j] - C1[j])).item()
            err2 = torch.max(torch.abs(A[j] - C2[j])).item()
            err3 = torch.max(torch.abs(A[j] - C3[j])).item()
            err4 = torch.max(torch.abs(A_prev[j] - A[j])).item()

            print(f"Errors: err1={err1:.6f}, err2={err2:.6f}, err3={err3:.6f}, err4={err4:.6f}")

            if err1 > err_th or err2 > err_th or err3 > err_th or err4 > err_th:
                converged = False
                break

        mu = min(pho * mu, mu_max)

    # 计算融合后的相似矩阵
    C_avg = torch.zeros((n, n), device=device)
    for v in range(nv):
        C_avg += C2[v]
    C_avg /= nv

    af = torch.abs(C_avg) + torch.abs(C_avg.T)

    # 转成CPU numpy保存csv
    af_cpu = af.cpu().numpy()
    import csv
    with open(path+'protein_similarity.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(af_cpu)

    print("protein_similarity.csv saved.")
