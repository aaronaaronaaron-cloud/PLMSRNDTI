import os
from typing import List, Union, Tuple
import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .dmpnn import DMPNN
from DTImodel.args import TrainArgs
from DTImodel.features import BatchMolGraph
from DTImodel.nn_utils import initialize_weights
from .GCNLayer import GCN_homo, GCN_bi, GCN_hete
from .pretrain_code.torch_data import read_csv
from .pretrain_code.dataprocessing import preprocess_adj, preprocess_adj_tensor, normalize_adj, normalize_adj_tensor, normalize_features


os.environ['CUDA_VISIBLE_DEVICES'] = '0'

class MHAtt(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(MHAtt, self).__init__()

        self.linear_v = nn.Linear(hid_dim, hid_dim)
        self.linear_k = nn.Linear(hid_dim, hid_dim)
        self.linear_q = nn.Linear(hid_dim, hid_dim)
        self.linear_merge = nn.Linear(hid_dim, hid_dim)
        self.hid_dim = hid_dim
        self.dropout = dropout
        self.nhead = n_heads

        self.dropout = nn.Dropout(dropout)
        self.hidden_size_head = int(self.hid_dim / self.nhead)

    def forward(self, v, k, q, mask):


        n_batches = q.size(0)
        v = self.linear_v(v).view(
            n_batches,
            -1,
            self.nhead,
            self.hidden_size_head
        ).transpose(1, 2)

        k = self.linear_k(k).view(
            n_batches,
            -1,
            self.nhead,
            self.hidden_size_head
        ).transpose(1, 2)

        q = self.linear_q(q).view(
            n_batches,
            -1,
            self.nhead,
            self.hidden_size_head
        ).transpose(1, 2)

        atted = self.att(v, k, q, mask)  # 1,8,1,64
        atted = atted.transpose(1, 2).contiguous().view(
            n_batches,
            -1,
            self.hid_dim
        )  # 1,1,512
        atted = self.linear_merge(atted)
        return atted

    def att(self, value, key, query, mask):

        d_k = query.size(-1)  # 64

        scores = torch.matmul(
            query, key.transpose(-2, -1)
        ) / math.sqrt(d_k)  # 1,8,1,1

        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        att_map = F.softmax(scores, dim=-1)
        att_map = self.dropout(att_map)

        return torch.matmul(att_map, value)


class DTA_TDA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(DTA_TDA, self).__init__()

        self.mhatt = MHAtt(hid_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, x, y, y_mask=None):

        # x as V while y as Q and K
        x = self.norm(x + self.dropout(self.mhatt(y, y, x, y_mask)))
        return x


class SA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(SA, self).__init__()

        self.mhatt = MHAtt(hid_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, x, mask=None):

        x = self.norm(x + self.dropout(
            self.mhatt(x, x, x, mask)
        ))

        return x


class Deep_inter_att(nn.Module):
    def __init__(self, dim, nhead, dropout):
        super(Deep_inter_att, self).__init__()
        self.sda = SA(dim, nhead, dropout)
        self.sta = SA(dim, nhead, dropout)
        self.dta = DTA_TDA(dim, nhead, dropout)
        self.tda = DTA_TDA(dim, nhead, dropout)

    def forward(self, drug_vector, protein_vector ):

        drug_vector = self.sda(drug_vector, None)  # self-attention
        protein_vector = self.sta(protein_vector, None)  # self-attention
        drug_covector = self.dta(drug_vector, protein_vector, None)  # drug-target-attention
        protein_covector = self.tda(protein_vector, drug_vector, None)  # target-drug-attention

        return drug_covector, protein_covector

class LinearAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, heads):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.heads = heads

        self.linear_first = torch.nn.Linear(self.input_dim, self.hidden_dim)
        self.linear_second = torch.nn.Linear(self.hidden_dim, self.heads)
        self.softmax = nn.Softmax(dim=-1)


    def forward(self, x, masks):
        sentence_att = F.tanh(self.linear_first(x))
        sentence_att = self.linear_second(sentence_att)
        sentence_att = sentence_att.transpose(1, 2)
        minus_inf = -9e15 * torch.ones_like(sentence_att)
        e = torch.where(masks > 0.5, sentence_att, minus_inf)  # (B,heads,seq_len)
        att = self.softmax(e)
        sentence_embed = att @ x
        avg_sentence_embed = torch.sum(sentence_embed, 1) / self.heads

        return avg_sentence_embed

class GCNLayer(nn.Module):
    def __init__(self, input_d, input_p, dim):
        super(GCNLayer, self).__init__()
        self.input_d = input_d
        self.input_p = input_p
        # self.lin_d = torch.nn.Linear(dim, dim)
        # self.lin_p = torch.nn.Linear(dim, dim)

        self.gcn_homo_d = GCN_homo(input_d, dim)
        self.gcn_homo_p = GCN_homo(input_p, dim)
        self.gcn_bi = GCN_bi(input_d + input_p, dim)
        self.gcn_hete = GCN_hete(input_d + input_p, dim)

    def forward(self, datasetF):

        """
        ##### sim-bi-hete
        x_d_dr1, x_d_dr2, x_d_dr3 = self.gcn_homo_d(datasetF['dd']['matrix'].cuda(),
                                                        datasetF['dd']['feature'].cuda())
        torch.cuda.empty_cache()
        y_p_pro1, y_p_pro2, y_p_pro3 = self.gcn_homo_p(datasetF['pp']['matrix'].cuda(),
                                                           datasetF['pp']['feature'].cuda())
        torch.cuda.empty_cache()
        dp1, dp2, dp3 = self.gcn_bi(datasetF['dp']['matrix'].cuda(),
                                                            datasetF['dp']['feature'].cuda())
        torch.cuda.empty_cache()
        ddpp1, ddpp2, ddpp3 = self.gcn_hete(datasetF['ddpp']['matrix'].cuda(),
                                                datasetF['ddpp']['feature'].cuda())
        torch.cuda.empty_cache()

        x_d_dr4 = dp1[:self.input_d, :]
        y_p_pro4 = dp1[self.input_d:, :]
        x_d_dr5 = dp2[:self.input_d, :]
        y_p_pro5 = dp2[self.input_d:, :]
        x_d_dr6 = dp3[:self.input_d, :]
        y_p_pro6 = dp3[self.input_d:, :]

        x_d_dr7 = ddpp1[:self.input_d, :]
        y_p_pro7 = ddpp1[self.input_d:, :]
        x_d_dr8 = ddpp2[:self.input_d, :]
        y_p_pro8 = ddpp2[self.input_d:, :]
        x_d_dr9 = ddpp3[:self.input_d, :]
        y_p_pro9 = ddpp3[self.input_d:, :]

        x_d_dr = torch.stack((x_d_dr1, x_d_dr2, x_d_dr3, x_d_dr4, x_d_dr5, x_d_dr6, x_d_dr7, x_d_dr8, x_d_dr9),
                                 0)  # torch.stack()的作用是在新的维度0上把n个同size的矩阵进行拼接.shape为9，n,512

        y_p_pro = torch.stack(
                (y_p_pro1, y_p_pro2, y_p_pro3, y_p_pro4, y_p_pro5, y_p_pro6, y_p_pro7, y_p_pro8, y_p_pro9), 0)

        """

        ##### sim-bi-hete

        x_d_dr1, x_d_dr2, x_d_dr3 = self.gcn_homo_d(datasetF['dd']['matrix'].cuda(),
                                                    datasetF['dd']['feature'].cuda())
        torch.cuda.empty_cache()
        y_p_pro1, y_p_pro2, y_p_pro3 = self.gcn_homo_p(datasetF['pp']['matrix'].cuda(),
                                                       datasetF['pp']['feature'].cuda())


        x_d_dr = torch.stack((x_d_dr1, x_d_dr2, x_d_dr3),
                             0)  # torch.stack()的作用是在新的维度0上把n个同size的矩阵进行拼接.shape为9，n,512

        y_p_pro = torch.stack(
            (y_p_pro1, y_p_pro2, y_p_pro3), 0)

        # print('x_d_dr.shape,y_p_pro.shape',x_d_dr.shape,y_p_pro.shape)

        x_d_dr = torch.transpose(x_d_dr, 0, 1)  # shape=(708,9,512)
        y_p_pro = torch.transpose(y_p_pro, 0, 1)  # shape=(1512,9,512)

        # print('x_d_dr, y_p_pro:', x_d_dr, y_p_pro)
        return x_d_dr, y_p_pro
class ConvNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ConvNet, self).__init__()
        self.conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=1)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = x.unsqueeze(1)  # 增加通道维度 (batch, 1, feature_dim)
        x = self.conv(x)
        x = x.squeeze(1)  # 去掉通道维度 (batch, feature_dim)
        x = self.fc(x)
        return x
class ConvFeatureExtractor(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_channels=64, dropout=0.3):
        super(ConvFeatureExtractor, self).__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, hidden_channels, kernel_size=3, padding=1),   # [B, C, L]
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),

            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),

            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1),  # 输出为 [B, C, 1]
            nn.Flatten()              # [B, C]
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, output_dim)
        )

    def forward(self, x):
        # 输入 x: [batch, input_dim]
        x = x.unsqueeze(1)  # [batch, 1, input_dim]
        x = self.feature_extractor(x)  # [batch, hidden_channels]
        x = self.classifier(x)         # [batch, output_dim]
        return x
class HMSAModel(nn.Module):

    def __init__(self, args: TrainArgs, input_d, input_p, dim, layer_output, layer_IA, nhead, dropout, DATASET, drug_protein_mat):

        super(HMSAModel, self).__init__()
        self.classification = args.dataset_type == 'classification'
        self.embedding_xt = nn.Embedding(args.vocab_size, args.prot_hidden * 2)

        self.CNN_SEQ = nn.Sequential(
            nn.Conv1d(in_channels=args.prot_hidden * 2, out_channels=512, kernel_size=4),
            nn.ReLU(),
            nn.Conv1d(in_channels=512, out_channels=args.hidden_size, kernel_size=4),
            nn.ReLU()
        )

        if self.classification:
            self.sigmoid = nn.Sigmoid()

        self.drug_num = input_d
        self.protein_num = input_p
        self.gcnlayer = GCNLayer(input_d, input_p, dim)
        ###self.Conv_d = ConvFeatureExtractor(input_dim=768, output_dim=self.drug_num)
        ###self.Conv_p = ConvFeatureExtractor(input_dim=640, output_dim=self.protein_num)
        self.cnn_d = ConvNet(input_dim=768, output_dim=self.drug_num)
        self.cnn_p = ConvNet(input_dim=640, output_dim=self.protein_num)
        self.DATASET = DATASET
        self.drug_protein_mat = drug_protein_mat
        self.LinearAtt_d = LinearAttention(self.drug_num, 32, 10)
        self.LinearAtt_p = LinearAttention(self.protein_num, 32, 10)

        # the number of attention layers
        self.layer_IA = layer_IA

        self.DIA_ModuleList = nn.ModuleList([Deep_inter_att(dim, nhead, dropout) for _ in range(layer_IA)])
        self.dr_lin = nn.Linear((layer_IA + 1) * dim, dim)
        self.pro_lin = nn.Linear((layer_IA + 1) * dim, dim)
        # the number of output layers
        self.layer_output = layer_output

        # self.W_out = nn.ModuleList([nn.Linear(2*dim, dim),nn.Linear(dim, 128),nn.Linear(128, 64)]) #mlp=4
        ###self.W_out = nn.ModuleList([nn.Linear(args.hidden_size + args.prot_hidden, dim), nn.Linear(dim, 128)])  # mlp=3
        self.W_out = nn.ModuleList([nn.Linear(2*dim + args.hidden_size + args.prot_hidden + input_d + input_p, dim), nn.Linear(dim, 128)])  # mlp=3

        self.W_interaction = nn.Linear(128, 2)


        ###self.fc1 = nn.Linear(args.hidden_size * 4, 1024)
        self.fc1 = nn.Linear(args.hidden_size * 4, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 512)
        self.fc4 = nn.Linear(512, 1)
        self.d1 = nn.Dropout(p=0.1)
        self.d2 = nn.Dropout(p=0.1)
        self.d3 = nn.Dropout(p=0.1)
        self.leaky = nn.LeakyReLU()
        self.create_encoder(args)

        initialize_weights(self)

    def create_encoder(self, args: TrainArgs):
        self.encoder = DMPNN(args)
        if args.checkpoint_frzn is not None:
            if args.freeze_first_only:
                for param in list(self.encoder.encoder.children())[0].parameters():
                    param.requires_grad = False
            else:
                for param in self.encoder.parameters():
                    param.requires_grad = False
    def cosine_similarity_matrix(self, A, B, eps=1e-8):
        A_norm = A / (A.norm(dim=1, keepdim=True) + eps)  # [m, d]
        B_norm = B / (B.norm(dim=1, keepdim=True) + eps)  # [n, d]
        return torch.mm(A_norm, B_norm.T)  # [m, n]
    def construct_net(self, DATASET, drug_protein_matrix):

        ###dir_input = ('../../dataset/' + DATASET)
        dir_input = "/home/bianjilong/wlm/DTImodel-DTI2/dataset/" + DATASET
        datasetF = dict()
        """
        ######### random #########

        drug_sim_matrix = read_csv(dir_input + '/drug_similarity.csv')
        top_N = 50

        filtered_matrix_d = np.zeros_like(drug_sim_matrix)

        # 对每一行保留 top-N 最大值的索引
        for i in range(drug_sim_matrix.shape[0]):
            # 获取当前行的 top-N 索引（不包含自身的话可加限制）
            top_indices = np.argsort(drug_sim_matrix[i])[::-1][:top_N]
            # 将这几个值保留，其余为0
            filtered_matrix_d[i, top_indices] = drug_sim_matrix[i, top_indices]
            drug_sim_matrix = filtered_matrix_d

        ################# drug-feature ########################

        drug_feature = torch.randn(self.drug_num, self.drug_num).numpy()
        drug_feature = torch.tensor(drug_feature, dtype=torch.float32).cuda()
        drug_feature = F.normalize(drug_feature, p=2, dim=1)

        drug_sim_matrix1 = preprocess_adj(drug_sim_matrix)

        datasetF['dd'] = {'matrix': drug_sim_matrix1, 'feature': drug_feature}

        protein_sim_matrix = read_csv(dir_input + '/protein_similarity.csv')
        top_N = 50

        filtered_matrix_p = np.zeros_like(protein_sim_matrix)

        # 对每一行保留 top-N 最大值的索引
        for i in range(protein_sim_matrix.shape[0]):
            # 获取当前行的 top-N 索引（不包含自身的话可加限制）
            top_indices = np.argsort(protein_sim_matrix[i])[::-1][:top_N]
            # 将这几个值保留，其余为0
            filtered_matrix_p[i, top_indices] = protein_sim_matrix[i, top_indices]
            protein_sim_matrix = filtered_matrix_p

        ### protein_feature = read_csv(dir_input + '/input1/dim/embeds_protein.csv')
        protein_feature = torch.randn(self.protein_num, self.protein_num).numpy()
        protein_feature = torch.tensor(protein_feature, dtype=torch.float32).cuda()
        protein_feature = F.normalize(protein_feature, p=2, dim=1)
        protein_sim_matrix1 = preprocess_adj(protein_sim_matrix).cuda()
        datasetF['pp'] = {'matrix': protein_sim_matrix1, 'feature': protein_feature}
        ###### cross #######
        """



        ################# drug-feature ########################
        drug_feature = read_csv(dir_input + '/embeds_drug.csv')
        drug_feature = torch.tensor(drug_feature, dtype=torch.float32).cuda()
        drug_feature = F.normalize(drug_feature, p=2, dim=1)

        drug_feature = self.cnn_d(drug_feature)
        #####drug_feature = self.Conv_d(drug_feature)
        drug_sim_matrix = read_csv(dir_input + '/drug_similarity.csv')
        ###drug_sim_matrix[drug_sim_matrix < 0.5] = 0.0

        top_N = 50

        filtered_matrix_d = np.zeros_like(drug_sim_matrix)

        # 对每一行保留 top-N 最大值的索引
        for i in range(drug_sim_matrix.shape[0]):
            # 获取当前行的 top-N 索引（不包含自身的话可加限制）
            top_indices = np.argsort(drug_sim_matrix[i])[::-1][:top_N]
            # 将这几个值保留，其余为0
            filtered_matrix_d[i, top_indices] = drug_sim_matrix[i, top_indices]
            drug_sim_matrix = filtered_matrix_d


        ###drug_sim_matrix = self.cosine_similarity_matrix(drug_feature, drug_feature).cpu()
        ###drug_sim_matrix = drug_sim_matrix.detach().numpy()

        drug_sim_matrix1 = preprocess_adj(drug_sim_matrix).cuda()
        ###drug_sim_matrix1 = preprocess_adj(drug_sim_matrix)
        ###drug_sim_matrix1 = torch.tensor(drug_sim_matrix, dtype=torch.float32).to(device)


        datasetF['dd'] = {'matrix': drug_sim_matrix1, 'feature': drug_feature}


        protein_feature = read_csv(dir_input + '/embeds_protein.csv')
        protein_feature = torch.tensor(protein_feature, dtype=torch.float32).cuda()
        protein_feature = F.normalize(protein_feature, p=2, dim=1)

        protein_feature = self.cnn_p(protein_feature)
        #####protein_feature = self.Conv_p(protein_feature)
        protein_sim_matrix = read_csv(dir_input + '/protein_similarity.csv')
        ###protein_sim_matrix[protein_sim_matrix < 0.8] = 0.0

        top_N = 50

        filtered_matrix_p = np.zeros_like(protein_sim_matrix)

        # 对每一行保留 top-N 最大值的索引
        for i in range(protein_sim_matrix.shape[0]):
            # 获取当前行的 top-N 索引（不包含自身的话可加限制）
            top_indices = np.argsort(protein_sim_matrix[i])[::-1][:top_N]
            # 将这几个值保留，其余为0
            filtered_matrix_p[i, top_indices] = protein_sim_matrix[i, top_indices]
            protein_sim_matrix = filtered_matrix_p


        ###protein_sim_matrix = self.cosine_similarity_matrix(protein_feature, protein_feature).cpu()
        ###protein_sim_matrix = protein_sim_matrix.detach().numpy()

        protein_sim_matrix1 = preprocess_adj(protein_sim_matrix).cuda()

        ###protein_sim_matrix1 = torch.tensor(protein_sim_matrix, dtype=torch.float32).to(device)

        datasetF['pp'] = {'matrix': protein_sim_matrix1, 'feature': protein_feature}


        drug_protein_matrix = torch.tensor(drug_protein_matrix, dtype=torch.float32).cuda()
        dp_matrix = torch.cat((
            torch.cat((torch.zeros(self.drug_num, self.drug_num).cuda(), drug_protein_matrix), dim=1),
            torch.cat((drug_protein_matrix.T, torch.zeros(self.protein_num, self.protein_num).cuda()), dim=1)
        ), dim=0)

        dp_matrix = preprocess_adj_tensor(dp_matrix)

        dp_feature = torch.cat((
            torch.cat((drug_feature, drug_protein_matrix), dim=1),
            torch.cat((drug_protein_matrix.T, protein_feature), dim=1)
        ), dim=0)

        dp_feature = F.normalize(dp_feature)

        datasetF['dp'] = {'matrix': dp_matrix,
                          'feature': dp_feature}

        drug_sim_matrix = torch.tensor(drug_sim_matrix, dtype=torch.float32).cuda()
        protein_sim_matrix = torch.tensor(protein_sim_matrix, dtype=torch.float32).cuda()

        ddpp_matrix = torch.cat((
            torch.cat((drug_sim_matrix, drug_protein_matrix), dim=1),
            torch.cat((drug_protein_matrix.T, protein_sim_matrix), dim=1)
        ), dim=0)

        ddpp_matrix = preprocess_adj_tensor(ddpp_matrix)


        datasetF['ddpp'] = {'matrix': ddpp_matrix,
                            'feature': dp_feature}

        return datasetF, drug_feature, protein_feature

    def forward(self,
                batch: Union[
                    List[List[str]], List[List[Chem.Mol]], List[List[Tuple[Chem.Mol, Chem.Mol]]], List[BatchMolGraph]],
                sequence_tensor: List[np.ndarray] = None,
                drug_index = None,
                protein_index = None,
                datasetF = None,
                d_feat = None,
                p_feat = None
                ):
        global drug_vector_co, protein_vector_co, drug_vector, protein_vector

        mpnn_out = self.encoder(batch)
        sequence_tensor = sequence_tensor.cuda()
        embedded_xt = self.embedding_xt(sequence_tensor).permute(0, 2, 1)
        out_conv = self.CNN_SEQ(embedded_xt)
        protein_tensor = out_conv.permute(0, 2, 1)


        x_d_dr, y_p_pro = self.gcnlayer(datasetF)  # GCN Module

        id0 = torch.tensor(drug_index, dtype=torch.long).cuda()
        id1 = torch.tensor(protein_index, dtype=torch.long).cuda()


        drugs = x_d_dr[id0, :, :]  # (1,9,512)
        proteins = y_p_pro[id1, :, :]  # (1,9,512)
        #d_feat = d_feat[id0, :]
        #p_feat = p_feat[id1, :]
        ###drugs = torch.cat([mpnn_out, drugs], 1)
        ###proteins = torch.cat([protein_tensor, proteins], 1)

        # DIA(Deep inteactive attention)
        for i in range(self.layer_IA):

            drug_vector, protein_vector = self.DIA_ModuleList[i](drugs, proteins)
            if i == 0:
                drug_vector_co, protein_vector_co = torch.cat([drugs, drug_vector], dim=-1), torch.cat(
                    [proteins, protein_vector], dim=-1)
            else:
                drug_vector_co, protein_vector_co = torch.cat([drug_vector_co, drug_vector], dim=-1), torch.cat(
                    [protein_vector_co, protein_vector], dim=-1)
                # print(drug_vector_co.shape, protein_vector_co.shape) #(1,9,512*4)


        drug_vector, protein_vector = self.dr_lin(drug_vector_co), self.pro_lin(protein_vector_co)  # (1,9,512)


        """
        drug_covector = torch.cat((mpnn_out, drug_vector), dim=1)
        protein_covector = torch.cat((protein_tensor, protein_vector), dim=1)
        drug_mpnn_max_pool = nn.MaxPool1d(drug_covector.size(1))
        protein_seq_max_pool = nn.MaxPool1d(protein_covector.size(1))
        drug_mpnn_flatten = drug_mpnn_max_pool((drug_covector).permute(0, 2, 1))
        protein_seq_flatten = protein_seq_max_pool((protein_covector).permute(0, 2, 1))
            
        pair = torch.cat((drug_mpnn_flatten.squeeze(2), protein_seq_flatten.squeeze(2)), dim=1)
        
        """


        drug_mpnn_max_pool = nn.MaxPool1d(mpnn_out.size(1))
        protein_seq_max_pool = nn.MaxPool1d(protein_tensor.size(1))
        drug_mpnn_flatten = drug_mpnn_max_pool((mpnn_out).permute(0, 2, 1))
        protein_seq_flatten = protein_seq_max_pool((protein_tensor).permute(0, 2, 1))
        drug_rep_max_pool = nn.MaxPool1d(drug_vector.size(1))
        protein_rep_max_pool = nn.MaxPool1d(protein_vector.size(1))
        drug_rep_flatten = drug_rep_max_pool((drug_vector).permute(0, 2, 1))
        protein_rep_flatten = protein_rep_max_pool((protein_vector).permute(0, 2, 1))
        # print(drug_mpnn_flatten.shape)
        # print(drug_rep_flatten.shape)
        #print(d_feat.shape)
        #exit(0)
        # exit(0)
        drug = torch.cat([drug_mpnn_flatten, drug_rep_flatten], 1)
        protein = torch.cat([protein_seq_flatten, protein_rep_flatten], 1)
        drug = drug.squeeze(2)
        protein = protein.squeeze(2)

        #drug = torch.cat((drug.squeeze(2), d_feat), 1)
        #protein = torch.cat((protein.squeeze(2), p_feat), 1)

        pair = torch.cat((drug, protein), dim=1)

        """
        drug_mpnn_max_pool = nn.MaxPool1d(mpnn_out.size(1))
        protein_seq_max_pool = nn.MaxPool1d(protein_tensor.size(1))
        drug_mpnn_flatten = drug_mpnn_max_pool((mpnn_out).permute(0, 2, 1))
        protein_seq_flatten = protein_seq_max_pool((protein_tensor).permute(0, 2, 1))

        pair = torch.cat((drug_mpnn_flatten.squeeze(2), protein_seq_flatten.squeeze(2)), dim=1)

        """
        f1 = self.d2(self.leaky(self.fc1(self.d1(pair))))
        f2 = self.d3(self.leaky(self.fc2(f1)))
        f3 = self.leaky(self.fc3(f2))
        predicted = self.fc4(f3)

        return predicted


