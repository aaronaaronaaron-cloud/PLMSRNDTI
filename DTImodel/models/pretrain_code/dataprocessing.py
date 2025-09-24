import torch
import numpy as np
import csv
import scipy.sparse as sp

# from torch_data import read_csv
# from pretrain_code.torch_data import read_csv
# from code.pretrain_code.torch_data import read_csv

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def preprocess_adj(adj):
    adj_normalized = normalize_adj(adj + np.eye(adj.shape[0]))
    return torch.Tensor(adj_normalized)


def preprocess_adj_torch(adj):
    """Preprocessing of adjacency matrix for simple GCN model and conversion to tuple representation."""
    adj_normalized = normalize_adj_torch(adj + torch.eye(adj.size(0)).to(device))
    return adj_normalized


def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    ##计算邻接矩阵每一行的和，即每个节点的度数
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).toarray()


def normalize_adj_torch(adj):
    """
    Symmetrically normalize adjacency matrix using PyTorch.
    Input: adj (Tensor) - shape [N, N], type torch.FloatTensor
    Return: normalized_adj (Tensor) - shape [N, N]
    """
    # adj 是稠密 Tensor，确保是 float 类型
    adj = adj.float()

    # 计算度数：每行的和
    rowsum = adj.sum(dim=1)  # shape [N]

    # D^{-1/2}
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0  # 处理除以 0 的情况

    # 构造 D^{-1/2} 对角矩阵
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)

    # 对称归一化 A_hat = D^{-1/2} @ A @ D^{-1/2}
    return torch.matmul(torch.matmul(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)


def normalize_features(feat):
    degree = np.asarray(feat.sum(1)).flatten()

    degree[degree == 0.] = np.inf
    degree_inv = 1. / degree
    degree_inv_mat = sp.diags([degree_inv], [0])
    feat_norm = degree_inv_mat.dot(feat)

    return torch.Tensor(feat_norm)


def normalize_features_torch(feat):
    # 计算每行的和
    degree = feat.sum(dim=1)  # shape: [N]

    # 处理除零错误：若为 0，则设为 inf，后续会变成 0
    degree[degree == 0.] = float('inf')

    # 求逆
    degree_inv = 1.0 / degree  # shape: [N]

    # 扩展成列向量以逐行相乘（广播机制）
    feat_norm = feat * degree_inv.unsqueeze(1)  # shape: [N, F]

    return feat_norm


def preprocess_adj_tensor(adj):
    device = adj.device
    adj = adj + torch.eye(adj.size(0), device=device)  # 加自环
    adj_normalized = normalize_adj_tensor(adj)
    return adj_normalized


def normalize_adj_tensor(adj):
    rowsum = adj.sum(dim=1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    return d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt


def normalize_features_tensor(feat):
    degree = feat.sum(dim=1)  # 每行求和，形状 [N]

    # 避免除以0
    degree[degree == 0.] = 1.0

    degree_inv = 1.0 / degree  # 形状 [N]
    degree_inv = degree_inv.unsqueeze(1)  # 变成 [N, 1]，方便广播

    feat_norm = feat * degree_inv  # 每行元素都除以对应的度

    return feat_norm


def get_edge_index(matrix):
    edge_index = [[], []]
    for i in range(matrix.size(0)):
        for j in range(matrix.size(1)):
            if matrix[i][j] != 0:
                edge_index[0].append(i)
                edge_index[1].append(j)
    return torch.LongTensor(edge_index)


def read_csv(path):
    with open(path, 'r', newline='') as csv_file:
        reader = csv.reader(csv_file)
        md_data = []
        md_data += [[float(i) for i in row] for row in reader]
        return np.array(md_data)
        # return torch.Tensor(md_data)


