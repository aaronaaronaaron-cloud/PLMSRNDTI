import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

def generate_morgan_fingerprint(pkl_file_path, output_csv_path, radius=3, nBits=512):
    with open(pkl_file_path, 'rb') as f:
        smiles_dict = pickle.load(f)  # {smiles: index}

    smiles_list = list(smiles_dict.keys())
    fingerprints = []

    for i, smi in enumerate(smiles_list):
        print(f"Processing {i+1}/{len(smiles_list)}")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"Invalid SMILES at index {i}: {smi}")
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
        bits = np.array(list(fp.ToBitString()), dtype=int)
        fingerprints.append(bits)

    df = pd.DataFrame(fingerprints)
    df.to_csv(output_csv_path, index=False, header=False)
    print(f"Saved Morgan fingerprints to {output_csv_path}")


if __name__ == "__main__":
    path = "../../../../dataset/BioSNAP/"
    smiles_to_index_pkl = path + "smiles_to_index.pkl"
    output_csv = path + "drug_Morgan.csv"
    generate_morgan_fingerprint(smiles_to_index_pkl, output_csv)
