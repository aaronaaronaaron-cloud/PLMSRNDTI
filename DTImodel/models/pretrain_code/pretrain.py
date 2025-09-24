import pandas as pd
import pickle
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

drug_model = "seyonec/PubChem10M_SMILES_BPE_450k"
protein_model = "facebook/esm2_t30_150M_UR50D"


# 用预训练模型获取drug初始特征

# 用预训练模型获取protein初始特征
# esm2_t6_8M_UR50D
# esm2_t12_35M_UR50D
# esm2_t30_150M_UR50D
# esm2_t33_650M_UR50D
def generate_drug_embeddings(input_file, output_file, model_name=drug_model):
    """
    生成药物SMILES特征嵌入，并保存为指定格式的 CSV 文件。

    Parameters:
        input_file (str): 包含药物SMILES序列的 CSV 文件路径，文件格式要求有 "SMILES" 列。
        output_file (str): 保存特征嵌入的 CSV 文件路径。
        model_name (str): 使用的SMILES嵌入模型名称，默认 "seyonec/PubChem10M_SMILES_BPE_450k"。
    """
    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()  # 设置为推理模式

    # 读取输入文件
    df = pd.read_csv(input_file)
    embeddings = []

    for idx, row in df.iterrows():
        smiles = row["SMILES"]

        # Tokenize SMILES
        inputs = tokenizer(smiles, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)

        # 提取最后一层嵌入并进行平均池化
        drug_embedding = outputs.last_hidden_state.mean(dim=1).squeeze(0)  # Shape: [Hidden_dim]
        embeddings.append(drug_embedding.numpy())

    # 保存嵌入到 CSV 文件
    # np.savetxt(output_file, reduced_embeddings, delimiter=",")
    np.savetxt(output_file, embeddings, delimiter=",")
    # print(f"药物特征嵌入（{embed_dim}维）已保存到 {output_file}")


def generate_protein_embeddings(input_file, output_file, model_name=protein_model):
    """
    生成蛋白质特征嵌入，并保存为指定格式的 CSV 文件。

    Parameters:
        input_file (str): 包含蛋白质序列的 CSV 文件路径，文件格式要求有 "Sequence" 列。
        output_file (str): 保存特征嵌入的 CSV 文件路径。
        model_name (str): 使用的蛋白质嵌入模型名称，默认 "facebook/esm2_t30_150M_UR50D"。
    """
    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    model.eval()  # 设置为推理模式

    # 读取输入文件
    df = pd.read_csv(input_file)
    embeddings = []

    for idx, row in df.iterrows():
        sequence = row["Sequence"]

        # Tokenize sequence
        inputs = tokenizer(sequence, return_tensors="pt", padding=True, truncation=True)

        with torch.no_grad():
            outputs = model(**inputs)

        # 提取最后一层嵌入并进行平均池化
        protein_embedding = outputs.last_hidden_state.mean(dim=1).squeeze(0)  # Shape: [Hidden_dim]
        embeddings.append(protein_embedding.numpy())

    # 保存嵌入到 CSV 文件
    np.savetxt(output_file, embeddings, delimiter=",")


if __name__ == "__main__":
    ###smiles_file = "raw_data/Dataset/DrugBank/smiles_to_index.csv"
    ###embeds_file_d = "raw_data/Dataset/DrugBank/embeds_drug.csv"
    sequence_file = "../../../dataset/BioSNAP/sequence_to_index.pkl"
    embeds_file_p = "../../../dataset/BioSNAP/embeds_protein.csv"
    ###generate_drug_embeddings(smiles_file, embeds_file_d)
    generate_protein_embeddings(sequence_file, embeds_file_p)