from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import Dataset
from transformers import CLIPTokenizer
from PIL import Image
import random
import os
from torchvision.models import vit_b_16
from transformers import DistilBertModel, DistilBertTokenizer
captions_dir = "datasets/archive/captions.txt"
tokenizer = DistilBertTokenizer.from_pretrained("./distilbert_local")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

def load_captions(file_path):
    caption_map = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split(',', 1) #
            if len(parts) == 2:
                img_name, caption = parts
                if img_name not in caption_map:
                    caption_map[img_name] = []
                caption_map[img_name].append(caption.lower().strip())
    return caption_map


class FlickrDataset(Dataset):
    def __init__(self, caption_map, image_dir, tokenizer, transform=None, max_length=77):
        self.image_names = list(caption_map.keys())
        self.caption_map = caption_map
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        caption = random.choice(self.caption_map[img_name])

        # text
        tokens = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # image
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'input_ids': tokens['input_ids'].squeeze(0),  # 去掉多余的维度
            'attention_mask': tokens['attention_mask'].squeeze(0)
        }



def main():
    dataset = FlickrDataset(load_captions(captions_dir), captions_dir, tokenizer)
    print(dataset)
if __name__ == '__main__':
    main()