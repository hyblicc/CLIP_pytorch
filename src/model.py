import torch.nn as nn
import torch
from torch import optim
from src.encoder import VisionEncoder, TextEncoder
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

# 优化器
optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
scaler = GradScaler()  # 配合混合精度使用
