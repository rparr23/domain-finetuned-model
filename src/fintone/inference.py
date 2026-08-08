from pathlib import Path

import torch
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer

from fintone.metrics import LABELS
from fintone.schema import Label, Prediction


class FinTonePredictor:
    def __init__(self, model_path: str | Path, model_version: str = "local") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoPeftModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        self.version = model_version

    @torch.inference_mode()
    def predict(self, text: str) -> Prediction:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        probabilities = torch.softmax(self.model(**inputs).logits[0], dim=-1).cpu().tolist()
        index = int(max(range(3), key=probabilities.__getitem__))
        return Prediction(
            label=Label(LABELS[index]),
            probabilities={
                Label(name): value for name, value in zip(LABELS, probabilities, strict=True)
            },
            model_version=self.version,
        )
