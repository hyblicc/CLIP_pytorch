import torch
import torch.nn as nn
from torchvision import models
from transformers import DistilBertModel
import torch
import torch.nn.functional as F
import torch

from torchvision.models import vit_b_16  # 注意：torchvision 里 Tiny 不太好找，我们可以用小的 B-16 或者手动调整参数
class Transpose(nn.Module):
    def __init__(self, dim0, dim1):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return x.transpose(self.dim0, self.dim1)


class VisionEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        # 1. 直接加载 torchvision 的 ViT-Base 模型
        # 如果你已经下载了权重，可以设置 weights=None 然后 load_state_dict
        # 如果还没下载且网络报错，请参考上一步手动下载 .pth 文件
        self.model = vit_b_16(weights=None)

        # 2. 核心操作：掐掉分类头 (Head)
        # ViT 默认输出 1000 类的概率，我们只需要它中间的特征向量
        # Identity 层就像一根导线，把数据原样传过去，不进行分类计算
        self.model.heads = nn.Identity()

        # 3. 映射层：ViT-Base 的输出特征是 768 维，映射到 CLIP 的 512 维
        self.projection = nn.Linear(768, embed_dim)

    def forward(self, x):
        # x: [Batch, 3, 224, 224]
        # features: [Batch, 768]
        features = self.model(x)
        # return: [Batch, 512]
        return self.projection(features)


class TextEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        # 核心：从本地路径加载预训练模型
        self.transformer = DistilBertModel.from_pretrained("./distilbert_local")

        hidden_dim = self.transformer.config.dim  # DistilBERT 通常是 768
        self.projection = nn.Linear(hidden_dim, embed_dim)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # 提取 [CLS] token 的特征
        # last_hidden_state 形状: [Batch, Seq_Len, 768]
        cls_feature = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_feature)
# 实例化文本编码器
text_encoder = TextEncoder(embed_dim=512)

# 模拟输入 (Batch=32, Length=77)
dummy_input_ids = torch.randint(0, 1000, (32, 77))
dummy_mask = torch.ones(32, 77)

# 前向传播
text_output = text_encoder(dummy_input_ids, dummy_mask)

def clip_loss(image_embeddings, text_embeddings, temperature=0.07):
    # 1. 归一化：将向量长度拉成 1，确保点积计算的是余弦相似度
    image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=1)

    # 2. 计算相似度矩阵 (点积)
    # 形状: [batch_size, batch_size]
    logits = torch.matmul(image_embeddings, text_embeddings.T) / temperature

    # 3. 创建标签：每一行 i 应该对应第 i 个文本
    labels = torch.arange(image_embeddings.size(0)).to(image_embeddings.device)

    # 4. 计算交叉熵损失
    # 我们希望对角线上的值（匹配对）在 Softmax 中概率最高
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)

    return (loss_i + loss_t) / 2

import torch
from torch import optim
from torch.cuda.amp import GradScaler, autocast  # 显存救星：混合精度


# 1. 定义总模型类（将图像和文本编码器合体）
class MyCLIP(torch.nn.Module):
    def __init__(self, vision_encoder, text_encoder):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_encoder = text_encoder
        # 论文中的温度参数，初始设为 0.07
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

    def forward(self, image, input_ids, attention_mask):
        image_features = self.vision_encoder(image)
        text_features = self.text_encoder(input_ids, attention_mask)
        return image_features, text_features


# 2. 准备组件
device = "cuda" if torch.cuda.is_available() else "cpu"
vision_encoder = VisionEncoder(embed_dim=512)
text_encoder = TextEncoder(embed_dim=512)
model = MyCLIP(vision_encoder, text_encoder).to(device)

# 优化器：针对 Transformer 推荐使用 AdamW
optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
scaler = GradScaler()  # 配合混合精度使用


# 3. 训练一个 Epoch 的函数
def train_one_epoch(model, dataloader, optimizer, scaler, device):
    model.train()
    total_loss = 0

    for batch in dataloader:
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        optimizer.zero_grad()

        # 使用 autocast 开启混合精度计算，节省显存
        with autocast():
            img_emb, txt_emb = model(images, input_ids, attention_mask)
            loss = clip_loss(img_emb, txt_emb)  # 调用我们刚才写的 Loss

        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)
