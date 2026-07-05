import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
import torch.cuda.amp as amp

from configs.attributes import ATTRIBUTES, PROMPT_MAP


class CLIPBackbone(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()

        self.device = device

        model_path = os.environ.get(
            "CLIP_MODEL_PATH",
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "ViT-B-16.pt",
            ),
        )
        if not os.path.isfile(model_path):
            model_path = "/users/student/pg/pg23/vaibhav.rathore/dattaraj/PerceptPAR/ViT-B-16.pt"
        self.model, _ = clip.load(model_path, device=device)
        self.model.eval()

        # Freeze CLIP
        for p in self.model.parameters():
            p.requires_grad = False

        # -------- Attribute embeddings --------
        self.register_buffer("attr_embeddings", self._build_attr_embeddings())

    def _build_attr_embeddings(self):
        prompts = [PROMPT_MAP[attr] for attr in ATTRIBUTES]

        text_tokens = clip.tokenize(prompts).to(self.device)

        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)

        text_features = F.normalize(text_features, dim=-1)

        return text_features  # [K, D]

    def encode_image(self, image):
        """
        Returns full token sequence: [B, N+1, D]
        """

        with torch.no_grad():
            with torch.amp.autocast("cuda"):

                x = self.model.visual.conv1(image)

                x = x.reshape(x.shape[0], x.shape[1], -1)
                x = x.permute(0, 2, 1)

                cls_token = self.model.visual.class_embedding.to(x.dtype)
                cls_tokens = cls_token.unsqueeze(0).unsqueeze(0).expand(x.shape[0], -1, -1)

                x = torch.cat([cls_tokens, x], dim=1)

                x = x + self.model.visual.positional_embedding
                x = self.model.visual.ln_pre(x)

                x = x.permute(1, 0, 2)
                x = self.model.visual.transformer(x)
                x = x.permute(1, 0, 2)

                x = self.model.visual.ln_post(x)

                if self.model.visual.proj is not None:
                    x = x @ self.model.visual.proj

                x = torch.nn.functional.normalize(x, dim=-1)

        return x

    def get_patch_features(self, image):
        """
        image: [B, 3, H, W]

        returns:
            patches: [B, N, D]
            cls: [B, D]
        """

        tokens = self.encode_image(image)

        cls = tokens[:, 0]
        patches = tokens[:, 1:]

        return patches, cls