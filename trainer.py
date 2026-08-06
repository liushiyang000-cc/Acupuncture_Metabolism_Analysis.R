import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score

class ModelTrainer:
    """
    深度学习模型训练器，负责管理训练循环、梯度更新与指标评估
    """
    def __init__(self, model, learning_rate=0.001):
        # 自动检测是否有 GPU (CUDA)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        
        # 使用交叉熵损失函数。临床数据常有正负样本不平衡，后期可以在这里加 weights
        self.criterion = nn.CrossEntropyLoss() 
        # 使用 Adam 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_one_epoch(self, dataloader):
        """训练一个 Epoch (遍历一次完整数据集)"""
        self.model.train() # 开启训练模式 (启用 Dropout 等)
        total_loss = 0.0
        
        for batch in dataloader:
            # 1. 提取数据并推送到 GPU/CPU
            clin_x = batch['clinical_x'].to(self.device)
            omic_x = batch['omics_x'].to(self.device)
            seq_lens = batch['seq_lens']
            labels = batch['labels'].to(self.device)
            
            # 2. 清空上一轮的梯度
            self.optimizer.zero_grad()
            
            # 3. 前向传播 (Forward)
            outputs = self.model(clin_x, omic_x, seq_lens)
            
            # 4. 计算损失 (Loss)
            loss = self.criterion(outputs, labels)
            
            # 5. 反向传播与权重更新 (Backward & Step)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(dataloader)

    def evaluate(self, dataloader):
        """在验证集上评估模型性能"""
        self.model.eval() # 开启评估模式
        all_preds = []
        all_labels = []
        
        with torch.no_grad(): # 不计算梯度，节省显存
            for batch in dataloader:
                clin_x = batch['clinical_x'].to(self.device)
                omic_x = batch['omics_x'].to(self.device)
                seq_lens = batch['seq_lens']
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(clin_x, omic_x, seq_lens)
                
                # 将模型输出的 Logits 转换为概率值 (取复发类别 [1] 的概率)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                
                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算医学常用的 AUROC 指标
        try:
            auc_score = roc_auc_score(all_labels, all_preds)
        except ValueError:
            auc_score = 0.5 # 应对极端情况（如 batch 内只有一种类别）
            
        return auc_score
