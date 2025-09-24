import torch
import torch.nn as nn
import pandas as pd

# 定义卷积网络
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

# 加载数据
path_d = "../../dataset/LuoDTI/input/dim/emb_drug.csv"
path_p = "../../dataset/LuoDTI/input/dim/emb_protein.csv"
drug_data = pd.read_csv(path_d, header=None).values.astype("float32")
protein_data = pd.read_csv(path_p, header=None).values.astype("float32")

# 转换为张量
drug_tensor = torch.tensor(drug_data)
protein_tensor = torch.tensor(protein_data)

# 创建模型
drug_model = ConvNet(input_dim=256, output_dim=708)
protein_model = ConvNet(input_dim=256, output_dim=1512)

# 进行特征降维
drug_emb = drug_model(drug_tensor).detach().numpy()
protein_emb = protein_model(protein_tensor).detach().numpy()

# 保存结果
path_out_d = "../../dataset/LuoDTI/input/dim/emb_d.csv"
path_out_p = "../../dataset/LuoDTI/input/dim/emb_p.csv"
pd.DataFrame(drug_emb).to_csv(path_out_d, header=None, index=False, float_format='%.6f')
pd.DataFrame(protein_emb).to_csv(path_out_p, header=None, index=False, float_format='%.6f')
