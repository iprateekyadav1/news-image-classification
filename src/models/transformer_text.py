import torch
import torch.nn as nn
from transformers import AutoModel


class TransformerTextClassifier(nn.Module):
    """Transformer-based text classifier using a pretrained model (e.g., DistilBERT).

    Expects input_ids and attention_mask as in HuggingFace.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased", num_classes: int = 4):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_size = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # DistilBERT: outputs.last_hidden_state, take [CLS]-like token at index 0
        if hasattr(outputs, "last_hidden_state"):
            cls_token = outputs.last_hidden_state[:, 0, :]
        else:
            # Fallback to pooled_output if available (e.g., BERT)
            cls_token = outputs.pooler_output

        cls_token = self.dropout(cls_token)
        logits = self.classifier(cls_token)
        return logits
