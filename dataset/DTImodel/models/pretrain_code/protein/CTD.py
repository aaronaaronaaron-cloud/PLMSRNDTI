import pickle
import pandas as pd
from collections import Counter
from itertools import chain

# 定义CTD特征的AA分组（Composition、Transition、Distribution标准分组）
# 举例：Hydrophobicity（疏水性）分组
CTD_GROUPS = {
    'Hydrophobicity': [
        'RKEDQN',  # Polar
        'GASTPHY',  # Neutral
        'CLVIMFW'  # Hydrophobic
    ],
    'NormalizedVDWV': [
        'AGV', 'ILFPYMTS', 'HNQWKDERC'
    ],
    # 你可以扩展更多CTD属性组...
}

def get_ctd_features(sequence, group_def):
    features = []
    seq = sequence.upper()
    for property_name, groups in group_def.items():
        group_map = {}
        for i, group in enumerate(groups):
            for aa in group:
                group_map[aa] = str(i + 1)  # Group 1, 2, 3

        # 转换序列为 group 序列
        group_seq = [group_map.get(aa, '0') for aa in seq if aa in group_map]
        length = len(group_seq)

        if length == 0:
            features.extend([0] * 21)  # 3 composition + 3 transition + 15 distribution
            continue

        # Composition
        for g in ['1', '2', '3']:
            features.append(group_seq.count(g) / length)

        # Transition
        transitions = Counter()
        for i in range(len(group_seq) - 1):
            g1 = group_seq[i]
            g2 = group_seq[i + 1]
            if g1 != g2:
                transitions[f'{g1}-{g2}'] += 1
                transitions[f'{g2}-{g1}'] += 1
        total_pairs = len(group_seq) - 1
        for gpair in ['1-2', '1-3', '2-3']:
            features.append(transitions[gpair] / total_pairs if total_pairs > 0 else 0)

        # Distribution
        for g in ['1', '2', '3']:
            idx = [i for i, x in enumerate(group_seq) if x == g]
            if len(idx) == 0:
                features.extend([0]*5)
            else:
                percent = [1, 25, 50, 75, 100]
                for p in percent:
                    k = int(len(idx) * p / 100) - 1
                    k = min(k, len(idx)-1)
                    features.append(idx[k] / length)
    return features

def main(pkl_path, output_csv_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)  # dict: sequence -> protein_id

    # 你可以修改 CTD_GROUPS 选择不同理化属性
    group_def = {
        'Hydrophobicity': ['RKEDQN', 'GASTPHY', 'CLVIMFW'],
        'NormalizedVDWV': ['AGV', 'ILFPYMTS', 'HNQWKDERC']
    }

    all_features = []
    for sequence in data.keys():
        seq = ''.join([aa for aa in sequence if aa in 'ACDEFGHIKLMNPQRSTVWY'])
        ctd_vec = get_ctd_features(seq, group_def)
        all_features.append(ctd_vec)

    df = pd.DataFrame(all_features)
    df.to_csv(output_csv_path, index=False, header=False)

if __name__ == "__main__":
    path = "../../../../dataset/"
    dataset = "BioSNAP"
    pkl_path = path+dataset+'/sequence_to_index.pkl'  # 你的pkl路径
    output_csv_path = path+dataset+'/protein_CTD.csv'
    main(pkl_path, output_csv_path)
