import pickle
import pandas as pd
import numpy as np

# 氨基酸标准列表
AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'

# 3 个常用理化属性，每个氨基酸的取值
# 参考自 iFeature 文献附录或 AAindex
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
    'volume': {
        'A': 88.6, 'C': 108.5, 'D': 111.1, 'E': 138.4, 'F': 189.9,
        'G': 60.1, 'H': 153.2, 'I': 166.7, 'K': 168.6, 'L': 166.7,
        'M': 162.9, 'N': 114.1, 'P': 112.7, 'Q': 143.8, 'R': 173.4,
        'S': 89.0, 'T': 116.1, 'V': 140.0, 'W': 227.8, 'Y': 193.6
    }
}

# 计算 Moran 自相关
def moran_autocorrelation(seq, prop_dict, max_lag=30):
    seq = seq.upper()
    values = [prop_dict.get(aa, 0.0) for aa in seq if aa in AA_LIST]
    n = len(values)
    if n <= max_lag:
        return [0.0] * max_lag  # 序列太短无法计算
    mean_val = np.mean(values)
    denominator = np.sum((np.array(values) - mean_val) ** 2)
    if denominator == 0:
        return [0.0] * max_lag
    result = []
    for lag in range(1, max_lag + 1):
        numerator = 0.0
        for i in range(n - lag):
            numerator += (values[i] - mean_val) * (values[i + lag] - mean_val)
        result.append((numerator / (n - lag)) / denominator)
    return result

def extract_moran_features(pkl_path, output_csv_path, max_lag=30):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    features = []
    for seq in data.keys():
        moran_vec = []
        for prop_name, prop_dict in physicochemical_props.items():
            moran_vec.extend(moran_autocorrelation(seq, prop_dict, max_lag))
        features.append(moran_vec)

    df = pd.DataFrame(features)
    df.to_csv(output_csv_path, index=False, header=False)

if __name__ == "__main__":
    path = "../../../../dataset/"
    dataset = "BioSNAP"
    pkl_path = path + dataset + '/sequence_to_index.pkl'
    output_csv_path = path + dataset + '/protein_Moran.csv'
    extract_moran_features(pkl_path, output_csv_path, max_lag=30)
