# 纵向多模态缺血性脑卒中复发预测框架 🧠
*(Longitudinal Multi-modal Stroke Recurrence Prediction Framework)*

## 📌 项目简介
本项目旨在建立一个能够整合 **时间序列临床数据 (Longitudinal Clinical Data)** 与 **高维组学数据 (Omics Data)** 的深度学习预测模型。
核心挑战在于处理不同患者随访次数不一致（变长序列）的问题。本项目利用 PyTorch 的双流 LSTM 架构结合 `pack_padded_sequence` 技术，有效提取了患者的动态病程特征，用于精准预测缺血性脑卒中的复发风险。

## 🏗️ 核心架构
系统由三个核心模块解耦组成：
1. **`data_pipeline.py`**: 多模态数据融合与清洗管道。负责对齐异构时间点、缺失值稳健填补，并构建处理不等长序列的 `PyTorch Dataset` 与 `collate_fn`。
2. **`model_architecture.py`**: 基于双流 LSTM (Dual-stream LSTM) 的多模态编码器。分别提取临床与组学的时间依赖性，在隐空间进行特征晚期融合 (Late Fusion)。
3. **`trainer.py`**: 标准化训练引擎。管理 GPU 加速计算，并内置医学界首选的 AUROC 评估指标。

## ⚙️ 环境依赖
* Python >= 3.8
* PyTorch >= 1.12
* scikit-learn, pandas, numpy

## 🚀 快速启动
*(后续将提供整合的 `main.py` 启动脚本)*

核心组件使用示例：python
from data_pipeline import MultiModalPreprocessor, LongitudinalDataset, longitudinal_collate_fn
from model_architecture import StrokeRecurrencePredictor
from trainer import ModelTrainer
from torch.utils.data import DataLoader
# 1. 初始化模型
model = StrokeRecurrencePredictor(clin_input_dim=4, omic_input_dim=100)

# 2. 初始化训练器
trainer = ModelTrainer(model, learning_rate=1e-3)

# 3. 运行训练循环 (需自行组装 dataloader)
# loss = trainer.train_one_epoch(train_loader)
# auc = trainer.evaluate(val_loader)
## ✒️ 研发信息
* **负责人**: Shiyang Liu
* **机构**: Department of Biomedical Sciences, Universiti Malaysia Sabah
* **研究领域**: 多组学整合分析与深度学习在神经系统疾病中的应用
