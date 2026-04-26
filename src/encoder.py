import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vit_b_16
from transformers import DistilBertModel

class Transpose(nn.Module):
    def __init__(self, dim0, dim1):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return x.transpose(self.dim0, self.dim1)


class VisionEncoder(nn.Module):
    def __init__(self, embed_dim=512, weights=None):
        """
        embed_dim: output dimension (CLIP embedding dim)
        weights: if None, will try to construct model without pretrained weights.
                 Pass torchvision weights enum if you want pretrained weights.
        """
        super().__init__()
        # If weights is None, model will be constructed without pretrained weights.
        self.model = vit_b_16(weights=weights)
        # Remove classification head
        self.model.heads = nn.Identity()
        # Map ViT's 768->embed_dim
        self.projection = nn.Linear(768, embed_dim)

    def forward(self, x):
        features = self.model(x)  # [B, 768]
        return self.projection(features)


class TextEncoder(nn.Module):
    def __init__(self, embed_dim=512, pretrained_dir: str = "./distilbert_local"):
        super().__init__()
        # load from local dir if available, otherwise rely on HF cache (may require internet)
        try:
            self.transformer = DistilBertModel.from_pretrained(pretrained_dir)
        except Exception:
            # fallback to remote model
            self.transformer = DistilBertModel.from_pretrained("distilbert-base-uncased")

        hidden_dim = self.transformer.config.dim
        self.projection = nn.Linear(hidden_dim, embed_dim)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token is at index 0
        cls_feature = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_feature)


def clip_loss(image_embeddings, text_embeddings, temperature=0.07):
    """
    Symmetric cross entropy loss used by CLIP.
    """
    image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=1)

    logits = torch.matmul(image_embeddings, text_embeddings.T) / temperature
    labels = torch.arange(image_embeddings.size(0)).to(image_embeddings.device)

    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2