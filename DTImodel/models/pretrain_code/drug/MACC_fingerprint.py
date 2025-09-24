import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import MACCSkeys

def generate_maccs_fingerprint(pkl_file_path, output_csv_path):
    with open(pkl_file_path, 'rb') as f:
        smiles_dict = pickle.load(f)  # {smiles: index}

    smiles_list = list(smiles_dict.keys())
    num_drugs = len(smiles_list)
    maccs_dim = 167

    fingerprints = []

    for i, smi in enumerate(smiles_list):
        print(f"Processing {i+1}/{num_drugs}")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"Invalid SMILES at index {i}: {smi}")
            continue
        macc = MACCSkeys.GenMACCSKeys(mol)
        bits = np.array(list(macc.ToBitString()), dtype=int)
        fingerprints.append(bits)

    df = pd.DataFrame(fingerprints)
    df.to_csv(output_csv_path, index=False, header=False)
    print(f"Saved MACCS fingerprints to {output_csv_path}")


# 示例调用
if __name__ == "__main__":
    path = "../../../../dataset/BioSNAP/"
    smiles_to_index_pkl = path + "smiles_to_index.pkl"
    output_csv = path + "drug_MACCS.csv"
    generate_maccs_fingerprint(smiles_to_index_pkl, output_csv)
