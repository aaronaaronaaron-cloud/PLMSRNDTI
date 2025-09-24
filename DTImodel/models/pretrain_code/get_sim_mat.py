import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_drug_similarity(input_file, output_file):
    """
    计算药物之间的余弦相似性，并保存为药物相似性矩阵。

    Parameters:
        input_file (str): 包含药物嵌入特征的 CSV 文件路径，每行对应一个药物的特征。
        output_file (str): 保存药物相似性矩阵的 TXT 文件路径。

    文件格式：
        - input_file: CSV 文件，每行是一个药物的特征
        - output_file: TXT 文件，第一行 & 第一列是药物索引，其余位置是相似度数值
    """
    # 读取药物嵌入
    drug_embeddings = np.loadtxt(input_file, delimiter=",")

    # 计算药物-药物余弦相似度
    similarity_matrix = cosine_similarity(drug_embeddings)



    # 保存为 d_sim.txt
    np.savetxt(output_file, similarity_matrix, fmt="%.6f", delimiter=",")

    print(f"drug相似性矩阵已保存到 {output_file}")


def compute_protein_similarity(input_file, output_file):

    # 读取嵌入
    protein_embeddings = np.loadtxt(input_file, delimiter=",")

    # 计算余弦相似度
    similarity_matrix = cosine_similarity(protein_embeddings)

    # 保存为 sim.txt
    np.savetxt(output_file, similarity_matrix, fmt="%.6f", delimiter=",")

    print(f"protein相似性矩阵已保存到 {output_file}")

if __name__ == "__main__":

    # 调用函数
    emb_path = "../../dataset/LuoDTI/input/dim/"
    sim_path = "../../dataset/LuoDTI/input/dim/"
    compute_drug_similarity(emb_path+"emb_drug.csv", sim_path+"d_sim.csv")
    compute_protein_similarity(emb_path+"emb_protein.csv", sim_path+"p_sim.csv")
