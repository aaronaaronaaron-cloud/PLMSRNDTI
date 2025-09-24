import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
import re

def generate_rdk_fingerprint(smiles_to_index_pkl, output_csv_path):
    # 1. 加载 SMILES 字典（只取 key 即可）
    with open(smiles_to_index_pkl, 'rb') as f:
        smiles_dict = pickle.load(f)

    smiles_list = list(smiles_dict.keys())
    fpsize = 512
    drug_fingerprints = []

    for i, smiles in enumerate(smiles_list):
        print(f"Processing {i}: {smiles}")
        if not isinstance(smiles, str):
            print(f"Warning: SMILES at index {i} is not a string. Skipping.")
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"Warning: Invalid SMILES at index {i}: {smiles}")
            continue
        fp = Chem.RDKFingerprint(mol, fpSize=fpsize).ToBitString()
        bits = [int(bit) for bit in fp]
        drug_fingerprints.append(bits)

    # 2. 保存为 CSV 文件（每行是一个 SMILES 的指纹）
    df = pd.DataFrame(drug_fingerprints)
    df.to_csv(output_csv_path, index=False, header=False)
    print(f"Fingerprint saved to {output_csv_path}")
    
if __name__ == "__main__":
    path = "../../../../dataset/BioSNAP/"
    smiles_to_index_pkl = path+"smiles_to_index.pkl"
    output_csv = path+"drug_fingerprint.csv"

    generate_rdk_fingerprint(smiles_to_index_pkl, output_csv)
