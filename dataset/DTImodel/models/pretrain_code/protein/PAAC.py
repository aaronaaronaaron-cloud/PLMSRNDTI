import pickle
import pandas as pd
import numpy as np

# 氨基酸列表
AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'

# 常用3种理化性质（举例：疏水性、极性、极化性）
# 取自AAIndex数据库（标准做法）
physicochemical_props = {
    'hydrophobicity': {
        'A': 0.62, 'C': 0.29, 'D': -0.9, 'E': -0.74, 'F': 1.19,
        'G': 0.48, 'H': -0.4, 'I': 1.38, 'K': -1.5, 'L': 1.06,
        'M': 0.64, 'N': -0.78, 'P': 0.12, 'Q': -0.85, 'R': -2.53,
        'S': -0.18, 'T': -0.05, 'V': 1.08, 'W': 0.81, 'Y': 0.26
    },
    'polarity': {
        'A': 8.1, 'C': 5.5, 'D': 13.0, 'E': 12.3, 'F': 5.2,
        'G': 9.0, 'H': 10.4, 'I': 5.2, 'K': 11.3, 'L': 4.9,
        'M': 5.7, 'N': 11.6, 'P': 8.0, 'Q': 10.5, 'R': 10.5,
        'S': 9.2, 'T': 8.6, 'V': 5.9, 'W': 5.4, 'Y': 6.2
    },
    'polarizability': {
        'A': 0.046, 'C': 0.128, 'D': 0.105, 'E': 0.151, 'F': 0.29,
        'G': 0.0, 'H': 0.23, 'I': 0.186, 'K': 0.219, 'L': 0.186,
        'M': 0.221, 'N': 0.134, 'P': 0.131, 'Q': 0.18, 'R': 0.291,
        'S': 0.062, 'T': 0.108, 'V': 0.14, 'W': 0.409, 'Y': 0.298
    }
}

def normalize_property(prop_dict):
    """归一化理化性质"""
    values = np.array(list(prop_dict.values()))
    mean = np.mean(values)
    std = np.std(values)
    return {aa: (v - mean) / std for aa, v in prop_dict.items()}

# 归一化所有理化属性
for key in physicochemical_props:
    physicochemical_props[key] = normalize_property(physicochemical_props[key])

def calculate_paac(seq, lambda_val=30, weight=0.05):
    seq = seq.upper()
    seq = ''.join([aa for aa in seq if aa in AA_LIST])
    n = len(seq)
    if n == 0 or n <= lambda_val:
        return [0.0] * (20 + lambda_val)

    # AAC部分
    aac_part = [seq.count(aa) / n for aa in AA_LIST]

    # θ_l 计算
    theta = []
    for l in range(1, lambda_val + 1):
        sum_l = 0.0
        for i in range(n - l):
            val = 0
            for prop in physicochemical_props.values():
                p1 = prop[seq[i]]
                p2 = prop[seq[i + l]]
                val += (p1 - p2) ** 2
            sum_l += val / len(physicochemical_props)
        theta_l = sum_l / (n - l)
        theta.append(theta_l)

    # 归一化
    denominator = 1 + weight * sum(theta)
    paac_vec = [(f / denominator) for f in aac_part]
    paac_vec += [(weight * t / denominator) for t in theta]
    return paac_vec

def extract_paac_features(pkl_path, output_csv_path, lambda_val=30, weight=0.05):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    features = []
    for seq in data.keys():
        paac_vec = calculate_paac(seq, lambda_val, weight)
        features.append(paac_vec)

    df = pd.DataFrame(features)
    df.to_csv(output_csv_path, index=False, header=False)

if __name__ == "__main__":
    path = "../../../../dataset/"
    dataset = "BioSNAP"
    pkl_path = path + dataset + '/sequence_to_index.pkl'  # 你的pkl路径
    output_csv_path = path + dataset + '/protein_PAAC.csv'
    extract_paac_features(pkl_path, output_csv_path, lambda_val=30, weight=0.05)
