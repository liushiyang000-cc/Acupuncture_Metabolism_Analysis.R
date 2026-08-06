import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

class StrokeRecurrencePredictor(nn.Module):
    """
    多模态纵向融合网络 (Multi-modal Longitudinal Fusion Network)
    针对脑卒中患者复发预测设计的双流 LSTM 架构
    """
    def __init__(self, clin_input_dim, omic_input_dim, hidden_dim=64, num_layers=1, dropout=0.3):
        super().__init__()
        
        # 分支 1：临床特征提取流 (提取血压、NIHSS评分等随时间的变化)
        self.clin_lstm = nn.LSTM(
            input_size=clin_input_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 分支 2：组学特征提取流 (提取基因/代谢物随时间的变化)
        self.omic_lstm = nn.LSTM(
            input_size=omic_input_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 融合与分类头：拼接特征并降维输出
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2) # 输出2维，代表复发与不复发的对数概率 Logits
        )

    def forward(self, clinical_x, omics_x, seq_lens):
        # 核心技巧：pack_padded_sequence 让 LSTM 自动跳过为了对齐而补的 0
        packed_clin = pack_padded_sequence(clinical_x, seq_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_omic = pack_padded_sequence(omics_x, seq_lens.cpu(), batch_first=True, enforce_sorted=False)
        
        # 将打包后的数据喂给 LSTM
        _, (clin_hn, _) = self.clin_lstm(packed_clin)
        _, (omic_hn, _) = self.omic_lstm(packed_omic)
        
        # 提取 LSTM 在最后一个有效时间步的隐状态 (即总结了患者所有随访历史的最终“记忆”)
        clin_feat = clin_hn[-1]
        omic_feat = omic_hn[-1]
        
        # 晚期融合 (Late Fusion)：在特征维度进行拼接
        fused_feat = torch.cat([clin_feat, omic_feat], dim=1)
        
        # 传入分类器得出结论
        logits = self.classifier(fused_feat)
        
        return logits

if __name__ == "__main__":
    # ================= 模拟本地运行测试 =================
    # 假设我们有 2 个患者 (Batch=2)
    # 临床有 4 个特征，组学有 100 个特征，最多随访 5 次
    batch_size = 2
    max_seq_len = 5
    clin_features = 4
    omic_features = 100
    
    # 制造模拟的输入张量
    mock_clinical_x = torch.randn(batch_size, max_seq_len, clin_features)
    mock_omics_x = torch.randn(batch_size, max_seq_len, omic_features)
    
    # 假设第一个患者随访了 5 次，第二个患者只随访了 3 次
    mock_seq_lens = torch.tensor([5, 3])
    
    # 实例化网络
    print("正在初始化多模态网络结构...")
    model = StrokeRecurrencePredictor(clin_input_dim=clin_features, omic_input_dim=omic_features)
    
    # 模拟一次前向推理
    outputs = model(mock_clinical_x, mock_omics_x, mock_seq_lens)
    
    print("\n🎉 模型前向传播成功！")
    print(f"输出形状 (Batch, Num_Classes): {outputs.shape}")
    print(f"原始输出 (Logits): \n{outputs}")
