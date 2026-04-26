import torch
from PIL import Image
from torchvision import transforms
from src.encoder import VisionEncoder, TextEncoder, MyCLIP
from src.data import tokenizer
import os

# 1. 加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MyCLIP(VisionEncoder(512), TextEncoder(512)).to(device)
# 加载你训练出来的权重
model.load_state_dict(torch.load("clip_model_epoch_1.pth", map_location=device))
model.eval()

# 2. 图像预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])


def search(text, image_folder, top_k=3):
    # 编码文本
    text_inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
    with torch.no_grad():
        text_emb = model.text_encoder(text_inputs['input_ids'], text_inputs['attention_mask'])

    img_names = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png'))]
    scores = []

    for name in img_names:
        img = Image.open(os.path.join(image_folder, name)).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            img_emb = model.vision_encoder(img_tensor)

        # 计算相似度
        score = (img_emb @ text_emb.T).item()
        scores.append((name, score))

    # 排序并返回结果
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# 测试：输入你想搜的内容
result = search("a dog running on the grass", "datasets/archive/Images")
print(f"搜索结果: {result}")