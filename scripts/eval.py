import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

from src.model import MyCLIP
from src.encoder import VisionEncoder, TextEncoder
from src.data import load_captions, FlickrDataset, tokenizer

# Configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "clip_model_epoch_10.pth"
CAPTIONS_PATH = "../datasets/archive/captions.txt"
IMAGE_DIR = "../datasets/archive/Images"
BATCH_SIZE = 64
TOP_K_LIST = [1, 5, 10]


def load_model(model_path):
    model = MyCLIP(VisionEncoder(512), TextEncoder(512)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"模型加载成功: {model_path}")
    return model


@torch.no_grad()
def extract_embeddings(model, dataloader):
    """
    Extract all image and text embeddings and return tensors:
      image_embs: [N, D]
      text_embs:  [N, D]
    """
    model.eval()
    img_embs, txt_embs = [], []

    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        img_emb, txt_emb = model(images, input_ids, attention_mask)

        img_emb = F.normalize(img_emb, dim=1)
        txt_emb = F.normalize(txt_emb, dim=1)

        img_embs.append(img_emb.cpu())
        txt_embs.append(txt_emb.cpu())

    image_embs = torch.cat(img_embs, dim=0)
    text_embs = torch.cat(txt_embs, dim=0)

    return image_embs, text_embs


def compute_recall_at_k(similarity_matrix, top_k_list):
    """
    similarity_matrix: [N, N], row i column j = similarity(text_i, image_j)
    Returns dict of R@k values.
    """
    n = similarity_matrix.size(0)
    results = {}
    ranked = similarity_matrix.argsort(dim=1, descending=True)  # [N, N]

    for k in top_k_list:
        correct = 0
        for i in range(n):
            # check if the correct image index (i) is among top-k for text i
            if (ranked[i, :k] == i).any():
                correct += 1
        recall = correct / n if n > 0 else 0.0
        results[f'R@{k}'] = round(recall, 4)

    return results


def evaluate(model, dataloader):
    print("─" * 40)

    # 1. Extract embeddings
    image_embs, text_embs = extract_embeddings(model, dataloader)

    # 2. similarity matrix [N, N]
    similarity = text_embs @ image_embs.T

    print(f"\n评估集大小: {similarity.size(0)} 个样本\n")

    # Text -> Image
    t2i = compute_recall_at_k(similarity, TOP_K_LIST)
    print(" 文本->图像 检索 (Text-to-Image):")
    for k, v in t2i.items():
        print(f"   {k}: {v:.2%}")

    # Image -> Text
    i2t = compute_recall_at_k(similarity.T, TOP_K_LIST)
    print("\n  图像->文本 检索 (Image-to-Text):")
    for k, v in i2t.items():
        print(f"   {k}: {v:.2%}")

    avg_r1 = (t2i.get('R@1', 0) + i2t.get('R@1', 0)) / 2
    print(f"\n 平均 R@1: {avg_r1:.2%}")
    print("─" * 40)

    return {'t2i': t2i, 'i2t': i2t, 'avg_R@1': avg_r1}


def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    caption_map = load_captions(CAPTIONS_PATH)
    dataset = FlickrDataset(caption_map, IMAGE_DIR, tokenizer, transform=transform)

    val_size = int(len(dataset) * 0.1)
    val_dataset = Subset(dataset, range(len(dataset) - val_size, len(dataset)))

    dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = load_model(MODEL_PATH)
    evaluate(model, dataloader)


if __name__ == '__main__':
    main()