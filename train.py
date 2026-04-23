import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm  # 进度条库，让训练不枯燥
from encoder import VisionEncoder,TextEncoder,MyCLIP,clip_loss
from data import load_captions,FlickrDataset
from data import tokenizer
# 1. 基础配置
device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32  # 如果显存报错 (OOM)，改为 16
EPOCHS = 10
LEARNING_RATE = 5e-5


def main():
    # --- 数据准备 ---
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    caption_map = load_captions("datasets/archive/captions.txt")
    dataset = FlickrDataset(caption_map, image_dir='datasets/archive/Images', tokenizer=tokenizer, transform=transform)
    # Windows 下 num_workers 设为 2 比较稳妥
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    # --- 模型初始化 ---
    vision_model = VisionEncoder(embed_dim=512)
    text_model = TextEncoder(embed_dim=512)
    model = MyCLIP(vision_model, text_model).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler()  # 混合精度训练

    # --- 核心训练循环 ---
    print(f"开始在 {device} 上训练...")
    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        epoch_loss = 0

        for batch in pbar:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            optimizer.zero_grad()

            # 使用混合精度，节省 2060 的显存
            with torch.cuda.amp.autocast():
                img_emb, txt_emb = model(images, input_ids, attention_mask)
                loss = clip_loss(img_emb, txt_emb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        # 每个 Epoch 结束后保存模型权重
        torch.save(model.state_dict(), f"clip_model_epoch_{epoch + 1}.pth")
        print(f"Epoch {epoch + 1} 平均损失: {epoch_loss / len(dataloader):.4f}")


if __name__ == '__main__':
    main()