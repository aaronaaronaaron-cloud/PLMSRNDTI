import pickle
import csv
from collections import Counter

def calc_aac(sequence):
    aa_list = 'ACDEFGHIKLMNPQRSTVWY'
    seq_len = len(sequence)
    count = Counter(sequence)
    return [count.get(aa, 0) / seq_len for aa in aa_list]

def main(pkl_path, output_csv_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)  # dict: sequence -> protein_id

    aa_list = list('ACDEFGHIKLMNPQRSTVWY')

    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        for sequence in data.keys():
            seq = sequence.upper()
            seq = ''.join([aa for aa in seq if aa in aa_list])
            if len(seq) == 0:
                aac_vec = [0] * 20
            else:
                aac_vec = calc_aac(seq)
            writer.writerow(aac_vec)

if __name__ == "__main__":
    path = "../../../../dataset/"
    dataset = "BioSNAP"
    pkl_path = path+dataset+'/sequence_to_index.pkl'  # 你的pkl路径
    output_csv_path = path+dataset+'/protein_AAC.csv'
    main(pkl_path, output_csv_path)
