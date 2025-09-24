from collections import OrderedDict
import csv
from logging import Logger
from random import Random
from typing import List, Optional, Set, Tuple, Union
import os
from rdkit import Chem
import numpy as np
from tqdm import tqdm
from .data import MoleculeDatapoint, MoleculeDataset
from DTImodel.args import PredictArgs, TrainArgs
from DTImodel.features import load_features, load_valid_atom_or_bond_features
from typing import Dict, Tuple
import pickle
from collections import defaultdict

def read_pkl(pkl_file):
    with open(pkl_file, 'rb') as file:
        seq_to_index = pickle.load(file)
    return seq_to_index

def preprocess_smiles_columns(path: str,
                              smiles_columns: Optional[Union[str, List[Optional[str]]]],
                              number_of_molecules: int = 1) -> List[Optional[str]]:
    if smiles_columns is None:
        if os.path.isfile(path):
            columns = get_header(path)
            smiles_columns = columns[:number_of_molecules]
        else:
            smiles_columns = [None] * number_of_molecules
    else:
        if not isinstance(smiles_columns, list):
            smiles_columns = [smiles_columns]
        if os.path.isfile(path):
            columns = get_header(path)
            if len(smiles_columns) != number_of_molecules:
                raise ValueError('Length of smiles_columns must match number_of_molecules.')
            if any([smiles not in columns for smiles in smiles_columns]):
                raise ValueError('Provided smiles_columns do not match the header of data file.')
    return smiles_columns


def get_task_names(path: str,
                   smiles_columns: Union[str, List[str]] = None,
                   target_columns: List[str] = None,
                   ignore_columns: List[str] = None) -> List[str]:
    if target_columns is not None:
        return target_columns

    columns = get_header(path)

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    ignore_columns = set(smiles_columns + ([] if ignore_columns is None else ignore_columns))

    target_names = [column for column in columns if column not in ignore_columns]

    return target_names


def get_header(path: str) -> List[str]:
    with open(path) as f:
        header = next(csv.reader(f))
    return header


def get_data_weights(path: str) -> List[float]:
    weights = []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for line in reader:
            weights.append(float(line[0]))
    avg_weight = sum(weights) / len(weights)
    weights = [w / avg_weight for w in weights]
    if min(weights) < 0:
        raise ValueError('Data weights must be non-negative for each datapoint.')
    return weights


def get_smiles(path: str,
               smiles_columns: Union[str, List[str]] = None,
               header: bool = True,
               flatten: bool = False
               ) -> Union[List[str], List[List[str]]]:
    if smiles_columns is not None and not header:
        raise ValueError('If smiles_column is provided, the CSV file must have a header.')

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    with open(path) as f:
        if header:
            reader = csv.DictReader(f)
        else:
            reader = csv.reader(f)
            smiles_columns = 0

        smiles = [[row[c] for c in smiles_columns] for row in reader]

    if flatten:
        smiles = [smile for smiles_list in smiles for smile in smiles_list]

    return smiles


def filter_invalid_smiles(data: MoleculeDataset) -> MoleculeDataset:
    return MoleculeDataset([datapoint for datapoint in tqdm(data)
                            if all(s != '' for s in datapoint.smiles) and all(m is not None for m in datapoint.mol)
                            and all(m.GetNumHeavyAtoms() > 0 for m in datapoint.mol if not isinstance(m, tuple))
                            and all(
            m[0].GetNumHeavyAtoms() + m[1].GetNumHeavyAtoms() > 0 for m in datapoint.mol if isinstance(m, tuple))])



def get_data(path: str,
             smiles_columns: Union[str, List[str]] = None,
             target_columns: List[str] = None,
             ignore_columns: List[str] = None,
             skip_invalid_smiles: bool = True,
             args: Union[TrainArgs, PredictArgs] = None,
             data_weights_path: str = None,
             features_path: List[str] = None,
             features_generator: List[str] = None,
             atom_descriptors_path: str = None,
             bond_features_path: str = None,
             max_data_size: int = None,
             store_row: bool = False,
             logger: Logger = None,
             skip_none_targets: bool = False,
             smiles_to_index_path = None,
             sequence_to_index_path = None
             ) -> MoleculeDataset:
    debug = logger.debug if logger is not None else print
    smiles_to_index = read_pkl(smiles_to_index_path)
    sequence_to_index = read_pkl(sequence_to_index_path)
    if args is not None:
        smiles_columns = smiles_columns if smiles_columns is not None else args.smiles_columns
        target_columns = target_columns if target_columns is not None else args.target_columns
        ignore_columns = ignore_columns if ignore_columns is not None else args.ignore_columns
        data_weights_path = data_weights_path if data_weights_path is not None else args.data_weights_path
        features_path = features_path if features_path is not None else args.features_path
        features_generator = features_generator if features_generator is not None else args.features_generator
        atom_descriptors_path = atom_descriptors_path if atom_descriptors_path is not None \
            else args.atom_descriptors_path
        bond_features_path = bond_features_path if bond_features_path is not None \
            else args.bond_features_path
        max_data_size = max_data_size if max_data_size is not None else args.max_data_size

    if not isinstance(smiles_columns, list):
        smiles_columns = preprocess_smiles_columns(path=path, smiles_columns=smiles_columns)

    max_data_size = max_data_size or float('inf')

    if features_path is not None:
        features_data = []
        for feat_path in features_path:
            features_data.append(load_features(feat_path))  # each is num_data x num_features
        features_data = np.concatenate(features_data, axis=1)
    else:
        features_data = None

    if data_weights_path is not None:
        data_weights = get_data_weights(data_weights_path)
    else:
        data_weights = None

    with open(path) as f:
        reader = csv.DictReader(f)

        if target_columns is None:
            target_columns = get_task_names(
                path=path,
                smiles_columns=smiles_columns,
                target_columns=target_columns,
                ignore_columns=ignore_columns,
            )
        all_smiles, all_proteins, all_targets, all_rows, all_features, all_weights, all_protein_id, all_smiles_id = [], [], [], [], [], [], [], []
        for i, row in enumerate(tqdm(reader)):
            smiles = [row[c] for c in smiles_columns]
            proteins = [row['sequence']]
            targets = [float(row[column]) if row[column] != '' else None for column in target_columns]

            if skip_none_targets and all(x is None for x in targets):
                continue

            all_smiles.append(smiles)
            all_targets.append(targets)
            all_proteins.append(proteins)
            for s in smiles:
                all_smiles_id.append(smiles_to_index[s])
            for p in proteins:
                all_protein_id.append(sequence_to_index[p])

            if features_data is not None:
                all_features.append(features_data[i])

            if data_weights is not None:
                all_weights.append(data_weights[i])

            if store_row:
                all_rows.append(row)

            if len(all_smiles) >= max_data_size:
                break

        atom_features = None
        atom_descriptors = None
        if args is not None and args.atom_descriptors is not None:
            try:
                descriptors = load_valid_atom_or_bond_features(atom_descriptors_path, [x[0] for x in all_smiles])
            except Exception as e:
                raise ValueError(f'Failed to load or validate custom atomic descriptors or features: {e}')

            if args.atom_descriptors == 'feature':
                atom_features = descriptors
            elif args.atom_descriptors == 'descriptor':
                atom_descriptors = descriptors

        bond_features = None
        if args is not None and args.bond_features_path is not None:
            try:
                bond_features = load_valid_atom_or_bond_features(bond_features_path, [x[0] for x in all_smiles])
            except Exception as e:
                raise ValueError(f'Failed to load or validate custom bond features: {e}')

        data = MoleculeDataset([
            MoleculeDatapoint(
                smiles=smiles,
                sequences=sequences,
                targets=targets,
                smile_id=smiles_id,
                protein_id =protein_id,
                row=all_rows[i] if store_row else None,
                data_weight=all_weights[i] if data_weights is not None else 1.,
                features_generator=features_generator,
                features=all_features[i] if features_data is not None else None,
                atom_features=atom_features[i] if atom_features is not None else None,
                atom_descriptors=atom_descriptors[i] if atom_descriptors is not None else None,
                bond_features=bond_features[i] if bond_features is not None else None,
                overwrite_default_atom_features=args.overwrite_default_atom_features if args is not None else False,
                overwrite_default_bond_features=args.overwrite_default_bond_features if args is not None else False
            ) for i, (smiles, sequences, targets, smiles_id, protein_id) in
            tqdm(enumerate(zip(all_smiles, all_proteins, all_targets, all_smiles_id, all_protein_id)), total=len(all_smiles))
        ])

    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data


def get_data_from_smiles(smiles: List[List[str]],
                         skip_invalid_smiles: bool = True,
                         logger: Logger = None,
                         features_generator: List[str] = None) -> MoleculeDataset:
    debug = logger.debug if logger is not None else print

    data = MoleculeDataset([
        MoleculeDatapoint(
            smiles=smile,
            row=OrderedDict({'smiles': smile}),
            features_generator=features_generator
        ) for smile in smiles
    ])

    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data

"""
def split_data(data: MoleculeDataset,
               fold: int,
               split_type: str = 'random',
               sizes: Tuple[float, float, float] = (0.81, 0.09, 0.10),
               seed: int = 0,
               num_folds: int = 1,
               args: TrainArgs = None,
               logger: Logger = None):
    random = Random(seed)

    if args is not None:
        folds_file, val_fold_index, test_fold_index = \
            args.folds_file, args.val_fold_index, args.test_fold_index
    else:
        folds_file = val_fold_index = test_fold_index = None

    if split_type == 'random':
        indices = list(range(len(data)))
        train = []
        val = []
        train_val_size = int((sizes[0] + sizes[1]) * len(data))
        test = [data[i] for i in indices[train_val_size:]]
        val_size = int((sizes[1]) * len(data))
        for i in indices[:train_val_size]:
            if i not in indices[val_size * fold:val_size * (fold + 1)]:
                train.append(data[i])
            else:
                val.append(data[i])
        return MoleculeDataset(train), MoleculeDataset(val), MoleculeDataset(test)

    else:
        raise ValueError(f'split_type "{split_type}" not supported.')

"""
def split_data(data: MoleculeDataset,
               fold: int,
               split_type: str = 'random',
               sizes: Tuple[float, float, float] = (0.81, 0.09, 0.10),
               seed: int = 0,
               num_folds: int = 1,
               args: TrainArgs = None,
               logger: Logger = None,
               smiles_to_index: Dict[str, int] = None,
               sequence_to_index: Dict[str, int] = None):
    random = Random(seed)

    if args is not None:
        folds_file, val_fold_index, test_fold_index = \
            args.folds_file, args.val_fold_index, args.test_fold_index
    else:
        folds_file = val_fold_index = test_fold_index = None

    if split_type == 'random':
        indices = list(range(len(data)))
        train = []
        val = []
        test = []
        train_index = []
        val_index = []
        test_index = []

        train_val_size = int((sizes[0] + sizes[1]) * len(data))

        #构建测试集和测试集索引，标签
        for i in indices[train_val_size:]:
            datapoint = data[i]
            test.append(datapoint)
            # 添加药物索引, 蛋白质索引, 标签
            test_index.append((smiles_to_index[datapoint.smiles[0]], sequence_to_index[datapoint.sequences[0]], datapoint.targets[0]))

        val_size = int((sizes[1]) * len(data))
        for i in indices[:train_val_size]:
            datapoint = data[i] # 获取数据点
            if i not in indices[val_size * fold:val_size * (fold + 1)]:
                train.append(datapoint)
                # 添加药物索引, 蛋白质索引, 和标签
                train_index.append((smiles_to_index[datapoint.smiles[0]], sequence_to_index[datapoint.sequences[0]], datapoint.targets[0]))
            else:
                val.append(datapoint)
                # 添加药物索引, 蛋白质索引, 和标签
                val_index.append((smiles_to_index[datapoint.smiles[0]], sequence_to_index[datapoint.sequences[0]], datapoint.targets[0]))

        # 返回训练集、验证集、测试集及其对应的索引
        return (MoleculeDataset(train), train_index), \
               (MoleculeDataset(val), val_index), \
               (MoleculeDataset(test), test_index)

    else:
        raise ValueError(f'split_type "{split_type}" not supported.')


def split_data_cold_drug(data: MoleculeDataset,
                         fold: int,
                         split_type: str = 'cold_drug',
                         sizes: Tuple[float, float, float] = (0.81, 0.09, 0.10),
                         seed: int = 1024,
                         num_folds: int = 1,
                         args: TrainArgs = None,
                         logger: Logger = None,
                         smiles_to_index: Dict[str, int] = None,
                         sequence_to_index: Dict[str, int] = None,
                         cold_drug_ratio: float = 0.1):
    """
    将数据集划分为训练集、验证集和测试集，其中一部分药物（cold_drug_ratio比例）只在测试集中出现。

    参数:
        data: 分子数据集
        fold: 当前折数
        split_type: 划分类型，这里固定为'cold_drug'
        sizes: 训练集、验证集、测试集的比例
        seed: 随机种子
        num_folds: 交叉验证的折数
        args: 训练参数
        logger: 日志记录器
        smiles_to_index: SMILES字符串到索引的映射
        sequence_to_index: 序列到索引的映射
        cold_drug_ratio: 冷启动药物的比例

    返回:
        训练集、验证集、测试集及其对应的索引
    """
    random = Random(seed)

    if split_type != 'cold_drug':
        raise ValueError(f'split_type "{split_type}" not supported in this function. Use "cold_drug" instead.')

    # 统计所有药物及其出现的次数
    drug_counts = defaultdict(int)
    for i in range(len(data)):
        datapoint = data[i]
        drug_smiles = datapoint.smiles[0]
        drug_counts[drug_smiles] += 1

    # 获取所有唯一的药物
    unique_drugs = list(drug_counts.keys())
    random.shuffle(unique_drugs)

    # 确定冷启动药物的数量
    num_cold_drugs = int(len(unique_drugs) * cold_drug_ratio)
    cold_drugs = set(unique_drugs[:num_cold_drugs])
    warm_drugs = set(unique_drugs[num_cold_drugs:])

    if logger is not None:
        logger.info(f"Total unique drugs: {len(unique_drugs)}")
        logger.info(f"Cold drugs (only in test set): {num_cold_drugs}")
        logger.info(f"Warm drugs (in train/val sets): {len(warm_drugs)}")

    # 将数据点分为冷启动和非冷启动
    cold_indices = []
    warm_indices = []

    for i in range(len(data)):
        datapoint = data[i]
        if datapoint.smiles[0] in cold_drugs:
            cold_indices.append(i)
        else:
            warm_indices.append(i)

    random.shuffle(warm_indices)
    random.shuffle(cold_indices)

    # 计算训练集和验证集的大小
    train_size = int(sizes[0] / (sizes[0] + sizes[1]) * len(warm_indices))

    # 划分训练集和验证集
    train_indices = warm_indices[:train_size]
    val_indices = warm_indices[train_size:]
    test_indices = cold_indices  # 冷启动药物全部作为测试集

    # 创建数据集和索引
    train = []
    val = []
    test = []
    train_index = []
    val_index = []
    test_index = []

    for i in train_indices:
        datapoint = data[i]
        train.append(datapoint)
        train_index.append((smiles_to_index[datapoint.smiles[0]],
                            sequence_to_index[datapoint.sequences[0]],
                            datapoint.targets[0]))

    for i in val_indices:
        datapoint = data[i]
        val.append(datapoint)
        val_index.append((smiles_to_index[datapoint.smiles[0]],
                          sequence_to_index[datapoint.sequences[0]],
                          datapoint.targets[0]))

    for i in test_indices:
        datapoint = data[i]
        test.append(datapoint)
        test_index.append((smiles_to_index[datapoint.smiles[0]],
                           sequence_to_index[datapoint.sequences[0]],
                           datapoint.targets[0]))

    if logger is not None:
        logger.info(f"Train size: {len(train)}")
        logger.info(f"Val size: {len(val)}")
        logger.info(f"Test size: {len(test)}")

        # 验证冷启动药物是否只在测试集中
        train_drugs = {datapoint.smiles[0] for datapoint in train}
        val_drugs = {datapoint.smiles[0] for datapoint in val}
        test_drugs = {datapoint.smiles[0] for datapoint in test}

        cold_drugs_in_train = train_drugs.intersection(cold_drugs)
        cold_drugs_in_val = val_drugs.intersection(cold_drugs)

        logger.info(f"Cold drugs in train set: {len(cold_drugs_in_train)} (should be 0)")
        logger.info(f"Cold drugs in val set: {len(cold_drugs_in_val)} (should be 0)")
        logger.info(f"Cold drugs in test set: {len(test_drugs.intersection(cold_drugs))}")

    return (MoleculeDataset(train), train_index), \
           (MoleculeDataset(val), val_index), \
           (MoleculeDataset(test), test_index)


def split_data_cold_protein(data: MoleculeDataset,
                            fold: int,
                            split_type: str = 'cold_protein',
                            sizes: Tuple[float, float, float] = (0.81, 0.09, 0.10),
                            seed: int = 123,
                            num_folds: int = 1,
                            args: TrainArgs = None,
                            logger: Logger = None,
                            smiles_to_index: Dict[str, int] = None,
                            sequence_to_index: Dict[str, int] = None,
                            cold_protein_ratio: float = 0.1):
    """
    将数据集划分为训练集、验证集和测试集，其中一部分蛋白质（cold_protein_ratio比例）只在测试集中出现。

    参数:
        data: 分子数据集
        fold: 当前折数
        split_type: 划分类型，这里固定为'cold_protein'
        sizes: 训练集、验证集、测试集的比例
        seed: 随机种子
        num_folds: 交叉验证的折数
        args: 训练参数
        logger: 日志记录器
        smiles_to_index: SMILES字符串到索引的映射
        sequence_to_index: 序列到索引的映射
        cold_protein_ratio: 冷启动蛋白质的比例

    返回:
        训练集、验证集、测试集及其对应的索引
    """
    random = Random(seed)

    if split_type != 'cold_protein':
        raise ValueError(f'split_type "{split_type}" not supported in this function. Use "cold_protein" instead.')

    # 统计所有蛋白质及其出现的次数
    protein_counts = defaultdict(int)
    for i in range(len(data)):
        datapoint = data[i]
        protein_seq = datapoint.sequences[0]
        protein_counts[protein_seq] += 1

    # 获取所有唯一的蛋白质
    unique_proteins = list(protein_counts.keys())
    random.shuffle(unique_proteins)

    # 确定冷启动蛋白质的数量
    num_cold_proteins = int(len(unique_proteins) * cold_protein_ratio)
    cold_proteins = set(unique_proteins[:num_cold_proteins])
    warm_proteins = set(unique_proteins[num_cold_proteins:])

    if logger is not None:
        logger.info(f"总蛋白质数量: {len(unique_proteins)}")
        logger.info(f"冷启动蛋白质数量 (仅在测试集中): {num_cold_proteins}")
        logger.info(f"非冷启动蛋白质数量 (在训练/验证集中): {len(warm_proteins)}")

    # 将数据点分为冷启动和非冷启动
    cold_indices = []
    warm_indices = []

    for i in range(len(data)):
        datapoint = data[i]
        if datapoint.sequences[0] in cold_proteins:
            cold_indices.append(i)
        else:
            warm_indices.append(i)

    random.shuffle(warm_indices)
    random.shuffle(cold_indices)

    # 计算训练集和验证集的大小
    train_size = int(sizes[0] / (sizes[0] + sizes[1]) * len(warm_indices))

    # 划分训练集和验证集
    train_indices = warm_indices[:train_size]
    val_indices = warm_indices[train_size:]
    test_indices = cold_indices  # 冷启动蛋白质全部作为测试集

    # 创建数据集和索引
    train = []
    val = []
    test = []
    train_index = []
    val_index = []
    test_index = []

    for i in train_indices:
        datapoint = data[i]
        train.append(datapoint)
        train_index.append((smiles_to_index[datapoint.smiles[0]],
                            sequence_to_index[datapoint.sequences[0]],
                            datapoint.targets[0]))

    for i in val_indices:
        datapoint = data[i]
        val.append(datapoint)
        val_index.append((smiles_to_index[datapoint.smiles[0]],
                          sequence_to_index[datapoint.sequences[0]],
                          datapoint.targets[0]))

    for i in test_indices:
        datapoint = data[i]
        test.append(datapoint)
        test_index.append((smiles_to_index[datapoint.smiles[0]],
                           sequence_to_index[datapoint.sequences[0]],
                           datapoint.targets[0]))

    if logger is not None:
        logger.info(f"训练集大小: {len(train)}")
        logger.info(f"验证集大小: {len(val)}")
        logger.info(f"测试集大小: {len(test)}")

        # 验证冷启动蛋白质是否只在测试集中
        train_proteins = {datapoint.sequences[0] for datapoint in train}
        val_proteins = {datapoint.sequences[0] for datapoint in val}
        test_proteins = {datapoint.sequences[0] for datapoint in test}

        cold_proteins_in_train = train_proteins.intersection(cold_proteins)
        cold_proteins_in_val = val_proteins.intersection(cold_proteins)

        logger.info(f"训练集中的冷启动蛋白质数量: {len(cold_proteins_in_train)} (应为0)")
        logger.info(f"验证集中的冷启动蛋白质数量: {len(cold_proteins_in_val)} (应为0)")
        logger.info(f"测试集中的冷启动蛋白质数量: {len(test_proteins.intersection(cold_proteins))}")

    return (MoleculeDataset(train), train_index), \
           (MoleculeDataset(val), val_index), \
           (MoleculeDataset(test), test_index)


def get_class_sizes(data: MoleculeDataset) -> List[List[float]]:
    targets = data.targets()
    valid_targets = [[] for _ in range(data.num_tasks())]
    for i in range(len(targets)):
        for task_num in range(len(targets[i])):
            if targets[i][task_num] is not None:
                valid_targets[task_num].append(targets[i][task_num])

    class_sizes = []
    for task_targets in valid_targets:
        if set(np.unique(task_targets)) > {0, 1}:
            raise ValueError('Classification dataset must only contains 0s and 1s.')

        try:
            ones = np.count_nonzero(task_targets) / len(task_targets)
        except ZeroDivisionError:
            ones = float('nan')
            print('Warning: class has no targets')
        class_sizes.append([1 - ones, ones])

    return class_sizes


#  TODO: Validate multiclass dataset type.
def validate_dataset_type(data: MoleculeDataset, dataset_type: str) -> None:
    target_set = {target for targets in data.targets() for target in targets} - {None}
    classification_target_set = {0, 1}

    if dataset_type == 'classification' and not (target_set <= classification_target_set):
        raise ValueError('Classification data targets must only be 0 or 1 (or None). '
                         'Please switch to regression.')
    elif dataset_type == 'regression' and target_set <= classification_target_set:
        raise ValueError('Regression data targets must be more than just 0 or 1 (or None). '
                         'Please switch to classification.')


def validate_data(data_path: str) -> Set[str]:
    errors = set()
    header = get_header(data_path)

    with open(data_path) as f:
        reader = csv.reader(f)
        next(reader)

        smiles, targets = [], []
        for line in reader:
            smiles.append(line[0])
            targets.append(line[1:])

    if len(header) == 0:
        errors.add('Empty header')
    elif len(header) < 2:
        errors.add('Header must include task names.')

    mol = Chem.MolFromSmiles(header[0])
    if mol is not None:
        errors.add('First row is a SMILES string instead of a header.')

    for smile in tqdm(smiles, total=len(smiles)):
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            errors.add('Data includes an invalid SMILES.')

    num_tasks_set = set(len(mol_targets) for mol_targets in targets)
    if len(num_tasks_set) != 1:
        errors.add('Inconsistent number of tasks for each molecule.')

    if len(num_tasks_set) == 1:
        num_tasks = num_tasks_set.pop()
        if num_tasks != len(header) - 1:
            errors.add('Number of tasks for each molecule doesn\'t match number of tasks in header.')

    unique_targets = set(np.unique([target for mol_targets in targets for target in mol_targets]))

    if unique_targets <= {''}:
        errors.add('All targets are missing.')

    for target in unique_targets - {''}:
        try:
            float(target)
        except ValueError:
            errors.add('Found a target which is not a number.')

    return errors
