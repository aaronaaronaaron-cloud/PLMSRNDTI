import os
import torch
import pandas as pd

# ---------- 配置部分 ----------
path = "../../../../dataset/BioSNAP/"
macc_path = path+"drug_MACCS.csv"
morgan_path = path+"drug_Morgan.csv"
rdk_path = path+"drug_fingerprint.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 超参数 ----------
mu = 10
beta1 = 0.7     # low-rank
beta2 = 0.3     # sparsity
lambdav = 0.3
mu_max = 1e6
pho = 1.2
iter_max = 100
err_th = 1e-6

# ---------- 加载数据 ----------
def load_csv(path):
    return torch.tensor(pd.read_csv(path, header=None).values.T, dtype=torch.float32)

X = [load_csv(macc_path), load_csv(morgan_path), load_csv(rdk_path)]
nv = len(X)
n = X[0].shape[1]  # number of samples

# ---------- 初始化变量 ----------
A = [torch.zeros((n, n)) for _ in range(nv)]
C1 = [torch.zeros((n, n)) for _ in range(nv)]
C2 = [torch.zeros((n, n)) for _ in range(nv)]
C3 = [torch.zeros((n, n)) for _ in range(nv)]
lambda1 = [torch.zeros_like(Xi) for Xi in X]
lambda2 = [torch.zeros((n, n)) for _ in range(nv)]
lambda3 = [torch.zeros((n, n)) for _ in range(nv)]
lambda4 = [torch.zeros((n, n)) for _ in range(nv)]

# ---------- 迭代主循环 ----------
for it in range(iter_max):
    print(f"Iteration {it+1}, mu = {mu:.4f}")
    converged = True
    C_sum = [sum(C2[j] for j in range(nv) if j != i) for i in range(nv)]

    for i in range(nv):
        # 搬到GPU
        Xi = X[i].to(device)
        Ai = A[i].to(device)
        C1i = C1[i].to(device)
        C2i = C2[i].to(device)
        C3i = C3[i].to(device)
        lam1i = lambda1[i].to(device)
        lam2i = lambda2[i].to(device)
        lam3i = lambda3[i].to(device)
        lam4i = lambda4[i].to(device)
        Csum_i = C_sum[i].to(device)

        # A update
        K = Xi.T @ Xi
        I = torch.eye(K.shape[0], device=device)
        invmat = mu * K + 3 * mu * I
        fore = torch.linalg.inv(invmat)
        behind = (mu * K +
                  mu * (C2i - lam2i / mu) +
                  mu * (C1i - lam3i / mu) +
                  mu * (C3i - lam4i / mu) +
                  Xi.T @ lam1i)
        Ai_new = fore @ behind

        # C2 update (sparse)
        thresh = beta2 / mu
        tmp = Ai_new + lam2i / mu
        C2i_new = torch.clamp(tmp - thresh, min=0) + torch.clamp(tmp + thresh, max=0)
        C2i_new -= torch.diag(torch.diag(C2i_new))

        # C1 update (SVT)
        U, S, Vh = torch.linalg.svd(Ai_new + lam3i / mu)
        S_shrink = torch.clamp(S - beta1 / mu, min=0)
        C1i_new = U @ torch.diag(S_shrink) @ Vh

        # C3 update
        coeff = 1.0 / (2 * lambdav * (nv - 1) + mu + 1e-4)
        tmp = 2 * lambdav * Csum_i + mu * Ai_new + lam4i
        C3i_new = coeff * tmp

        # Lagrange multipliers
        lam1i += mu * (Xi - Xi @ Ai_new)
        lam2i += mu * (Ai_new - C2i_new)
        lam3i += mu * (Ai_new - C1i_new)
        lam4i += mu * (Ai_new - C3i_new)

        # 保存回 CPU
        delta = torch.max(torch.abs(A[i] - Ai_new.cpu())).item()
        if delta > err_th:
            converged = False
        A[i] = Ai_new.cpu()
        C1[i] = C1i_new.cpu()
        C2[i] = C2i_new.cpu()
        C3[i] = C3i_new.cpu()
        lambda1[i] = lam1i.cpu()
        lambda2[i] = lam2i.cpu()
        lambda3[i] = lam3i.cpu()
        lambda4[i] = lam4i.cpu()

    if converged:
        print("Converged.")
        break
    mu = min(mu * pho, mu_max)

# ---------- 融合并保存 ----------
C_avg = sum(C2) / nv
sim_matrix = torch.abs(C_avg) + torch.abs(C_avg.T)
pd.DataFrame(sim_matrix.numpy()).to_csv(path+"drug_similarity.csv", index=False, header=False)
print("drug_similarity.csv saved.")
