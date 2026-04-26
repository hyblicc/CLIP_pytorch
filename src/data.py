"""
Stable dataset utilities for the CLIP project.

Changes made:
- Use csv.reader to safely parse caption lines (handles commas in captions).
- Provide a get_tokenizer() that tries a local tokenizer directory and falls back to Hugging Face.
- __getitem__ returns 'image_id' (used by eval scripts).
- Avoid opening images twice and raise clear errors when missing.
"""

from pathlib import Path
import csv
import os
import random
from PIL import Image
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer

DEFAULT_TOKENIZER_DIR = "./distilbert_local"

def get_tokenizer(local_dir: str = DEFAULT_TOKENIZER_DIR):
    """
    Try to load a locally-downloaded tokenizer first (recommended for offline usage).
    If the local directory doesn't exist, fall back to the remote model (internet required).
    """
    local_path = Path(local_dir)
    if local_path.exists():
        return DistilBertTokenizer.from_pretrained(local_dir)
    else:
        # fallback to a standard pre-trained tokenizer (requires Internet)
        return DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# module-level tokenizer (you can override in code by calling get_tokenizer yourself)
tokenizer = get_tokenizer()

def load_captions(file_path: str, has_header: bool = True):
    """
    Load captions from a CSV-like file.
    Each row: image_name, caption (if caption contains commas, they are preserved).
    Returns: dict image_name -> list of captions
    """
    caption_map = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        if has_header:
            try:
                next(reader)
            except StopIteration:
                return caption_map
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                continue
            img_name = row[0].strip()
            caption = ",".join(row[1:]).strip().lower()
            if not img_name:
                continue
            caption_map.setdefault(img_name, []).append(caption)
    return caption_map


class FlickrDataset(Dataset):
    """
    Dataset returning a single random caption per image.

    Returns a dict with keys:
      - 'image': Tensor (after transform)
      - 'input_ids': torch.LongTensor
      - 'attention_mask': torch.LongTensor
      - 'image_id': str (image filename)
    """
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
        img_path = os.path.join(self.image_dir, img_name)

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        # image
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # caption (randomly pick one if multiple)
        caption = random.choice(self.caption_map.get(img_name, [""]))

        # tokenize
        tokens = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            'image': image,
            'input_ids': tokens['input_ids'].squeeze(0),
            'attention_mask': tokens['attention_mask'].squeeze(0),
            'image_id': img_name
        }