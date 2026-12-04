"""LoRA-tuned transformer encoder producing the usage centroids' features."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer

from data_build.wsd_utils.encode import LAYERS  # the features of the precomputed vectors and usage centroids
from WSD.config import EncoderConfig


class EncoderBackbone(nn.Module):
    """Target-word vector = mean over its subwords of the mean of the last 4 hidden layers, L2-normalised."""

    def __init__(self, config: EncoderConfig, lora_dropout: float = 0.1, bf16: bool = True):
        super().__init__()
        model = AutoModel.from_pretrained(config.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.hidden_size = int(model.config.hidden_size)
        self.bf16 = bool(bf16)
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=int(config.lora_r),
            lora_alpha=int(config.lora_alpha),
            lora_dropout=float(lora_dropout),
            bias="none",
            target_modules=["query", "key", "value"],
        )
        self.model = get_peft_model(model, lora_cfg)

    def forward(self, input_ids, attention_mask, target_mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and input_ids.is_cuda):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = torch.stack([out.hidden_states[l] for l in LAYERS]).mean(0).float()
        m = target_mask.to(hidden.device).float()
        emb = (hidden * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(emb, dim=-1)
