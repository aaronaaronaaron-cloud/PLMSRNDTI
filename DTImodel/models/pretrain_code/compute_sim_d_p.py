import pickle
from rdkit import Chem
from rdkit.Chem import DataStructs
from rdkit.Chem.Fingerprints import FingerprintMols
import numpy as np
#from Bio.SeqUtils import seq1
#from Bio.SubsMat.MatrixInfo import blosum62
#from Bio import pairwise2
from Bio.Align import substitution_matrices, PairwiseAligner
blosum62 = substitution_matrices.load("BLOSUM62")

def compute_d_sim(smiles_file, d_sim_file):

    with open(smiles_file, 'rb') as f:
        drug_data = pickle.load(f)

    # 获取SMILES序列和对应的索引
    smiles_list = list(drug_data.keys())
    indices = list(drug_data.values())

    # 计算药物相似性矩阵
    num_drugs = len(smiles_list)
    similarity_matrix = np.zeros((num_drugs, num_drugs))

    # 转换为分子对象和指纹
    mols = [Chem.MolFromSmiles(smiles) for smiles in smiles_list]
    fps = [FingerprintMols.FingerprintMol(mol) for mol in mols]

    # 使用Tanimoto系数计算相似性
    for i in range(num_drugs):
        for j in range(num_drugs):
            similarity_matrix[i, j] = DataStructs.FingerprintSimilarity(fps[i], fps[j])

    # 创建带索引的矩阵
    indexed_matrix = np.zeros((num_drugs + 1, num_drugs + 1), dtype=object)
    indexed_matrix[1:, 1:] = similarity_matrix
    indexed_matrix[0, 1:] = indices
    indexed_matrix[1:, 0] = indices
    indexed_matrix[0, 0] = "\t"

    np.savetxt(
        d_sim_file,
        indexed_matrix,
        fmt="%s",  # 使用字符串格式保存
        delimiter="\t",
    )
    print(f"Similarity matrix with index saved to {d_sim_file}")

"""
def compute_p_sim(sequence_file, p_sim_file):


    # 读取PKL文件
    with open(sequence_file, 'rb') as f:
        protein_data = pickle.load(f)

    # 获取蛋白质序列和对应的索引
    sequences = list(protein_data.keys())
    indices = list(protein_data.values())

    # 定义相似性计算函数（基于BLOSUM62矩阵的比对得分）
    aligner = PairwiseAligner()
    aligner.substitution_matrix = blosum62
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1
    def calculate_similarity(seq1, seq2):
        #alignments = pairwise2.align.globalds(seq1, seq2, blosum62, -10, -1, one_alignment_only=True)
        #score = alignments[0].score if alignments else 0
        score = aligner.score(seq1, seq2)
        return score

    # 归一化相似性得分
    def normalize_scores(matrix):
        max_score = np.max(matrix)
        if max_score > 0:
            return matrix / max_score
        return matrix

    # 初始化相似性矩阵
    num_proteins = len(sequences)
    similarity_matrix = np.zeros((num_proteins, num_proteins))

    # 计算相似性矩阵
    for i in range(num_proteins):
        for j in range(num_proteins):
            similarity_matrix[i, j] = calculate_similarity(sequences[i], sequences[j])

    # 归一化矩阵值
    similarity_matrix = normalize_scores(similarity_matrix)

    # 创建带索引的输出矩阵
    indexed_matrix = np.zeros((num_proteins + 1, num_proteins + 1), dtype=object)
    indexed_matrix[1:, 1:] = np.round(similarity_matrix, 4)
    indexed_matrix[0, 1:] = indices  # 第一行索引
    indexed_matrix[1:, 0] = indices  # 第一列索引
    indexed_matrix[0, 0] = "\t"  # 左上角留空

    np.savetxt(
        p_sim_file,
        indexed_matrix,
        fmt="%s",  # 使用字符串格式保存
        delimiter="\t",
    )

    print(f"Similarity matrix with index saved to {p_sim_file}")
"""
"""""
def compute_p_sim(sequence_file, protein_sim_file):
    with open(sequence_file, "rb") as f:
        protein_data = pickle.load(f)

    # 提取蛋白质序列和索引
    sequences = list(protein_data.keys())
    indices = list(protein_data.values())  # 提取蛋白质索引
    num_sequences = len(sequences)

    # 初始化相似性矩阵
    similarity_matrix = np.zeros((num_sequences, num_sequences))

    # 初始化 PairwiseAligner
    aligner = PairwiseAligner()
    aligner.mode = 'global'  # 全局比对 (Needleman-Wunsch)
    aligner.match_score = 1   # 匹配得分
    aligner.mismatch_score = 0  # 不匹配得分
    aligner.open_gap_score = 0  # 开启 gap 的得分
    aligner.extend_gap_score = 0  # 延伸 gap 的得分

    print("Calculating similarity matrix...")
    for i in range(num_sequences):
        for j in range(i, num_sequences):
            # 计算比对得分
            score = aligner.score(sequences[i], sequences[j])
            max_len = max(len(sequences[i]), len(sequences[j]))  # 归一化
            similarity = score / max_len  # 归一化到 [0, 1]
            similarity_matrix[i, j] = similarity
            similarity_matrix[j, i] = similarity  # 对称矩阵

    # 创建带索引的相似性矩阵
    indexed_matrix = np.zeros((num_sequences + 1, num_sequences + 1), dtype=object)
    indexed_matrix[1:, 1:] = similarity_matrix
    indexed_matrix[0, 1:] = indices  # 第一行索引
    indexed_matrix[1:, 0] = indices  # 第一列索引
    indexed_matrix[0, 0] = "\t"  # 左上角为空

    # 保存为 tab 分隔格式
    np.savetxt(protein_sim_file, indexed_matrix, fmt="%s", delimiter="\t")

    print(f"Similarity matrix with index saved to {protein_sim_file}")
"""""
def compute_p_sim(sequence_file, protein_sim_file):
    with open(sequence_file, "rb") as f:
        protein_data = pickle.load(f)

    # 提取蛋白质序列和索引
    sequences = list(protein_data.keys())
    indices = list(protein_data.values())  # 提取蛋白质索引
    num_sequences = len(sequences)

    # 找到最大蛋白质索引
    max_index = max(indices)

    # **找到缺失的索引**
    full_index_set = set(range(max_index + 1))  # 期望的完整索引
    existing_index_set = set(indices)  # 实际存在的索引
    missing_indices = list(full_index_set - existing_index_set)  # 找到缺失的索引

    if len(missing_indices) == 0:
        print("No missing indices found.")
    else:
        print(f"Missing indices found: {missing_indices}")

    # **初始化完整的相似性矩阵**
    similarity_matrix = np.zeros((max_index + 1, max_index + 1))  # 先全设为0.0

    # **初始化 PairwiseAligner**
    aligner = PairwiseAligner()
    aligner.mode = 'global'  # 全局比对 (Needleman-Wunsch)
    aligner.match_score = 1   # 匹配得分
    aligner.mismatch_score = 0  # 不匹配得分
    aligner.open_gap_score = 0  # 开启 gap 的得分
    aligner.extend_gap_score = 0  # 延伸 gap 的得分

    print("Calculating similarity matrix...")
    for i in range(num_sequences):
        for j in range(i, num_sequences):
            # 计算比对得分
            score = aligner.score(sequences[i], sequences[j])
            max_len = max(len(sequences[i]), len(sequences[j]))  # 归一化
            similarity = score / max_len  # 归一化到 [0, 1]

            # **找到对应的索引位置**
            idx_i, idx_j = indices[i], indices[j]
            similarity_matrix[idx_i, idx_j] = similarity
            similarity_matrix[idx_j, idx_i] = similarity  # 对称矩阵

    # **确保缺失的索引（如1038）的行列全是0.0，且对角线设为1.0**
    for missing_idx in missing_indices:
        similarity_matrix[missing_idx, :] = 0.0
        similarity_matrix[:, missing_idx] = 0.0
        similarity_matrix[missing_idx, missing_idx] = 1.0

    # **创建完整的索引数组**
    full_indices = list(range(max_index + 1))

    # **创建带索引的相似性矩阵**
    indexed_matrix = np.zeros((max_index + 2, max_index + 2), dtype=object)
    indexed_matrix[1:, 1:] = similarity_matrix  # 填充相似性数据
    indexed_matrix[0, 1:] = full_indices  # 第一行索引
    indexed_matrix[1:, 0] = full_indices  # 第一列索引
    indexed_matrix[0, 0] = "\t"  # 左上角为空

    # **保存为 tab 分隔格式**
    np.savetxt(protein_sim_file, indexed_matrix, fmt="%s", delimiter="\t")

    print(f"Similarity matrix with index saved to {protein_sim_file}")




if __name__ == "__main__":
    i = 2
    dataset = ["BioSNAP", "Celegans", "DrugBank", "Human"]
    smiles_file = "../raw_data/Dataset/" + dataset[i] + "/smiles_to_index.pkl"
    d_sim_file = "../raw_data/Dataset/" + dataset[i] + "/d_sim.txt"
    sequence_file = "../raw_data/Dataset/" + dataset[i] + "/sequence_to_index.pkl"
    p_sim_file = "../raw_data/Dataset/" + dataset[i] + "/p_sim.txt"
    #compute_d_sim(smiles_file, d_sim_file)
    compute_p_sim(sequence_file, p_sim_file)