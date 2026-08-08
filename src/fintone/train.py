import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from fintone.io import read_jsonl
from fintone.metrics import LABELS, classification_metrics
from fintone.schema import DomainRecord


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    set_seed(config["seed"])
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    records = {
        name: read_jsonl(Path(config["dataset_dir"]) / f"{name}.jsonl", DomainRecord)
        for name in ("train", "validation")
    }
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])

    def make_dataset(split: list[DomainRecord]) -> Dataset:
        dataset = Dataset.from_list(
            [{"text": r.text, "label": label_to_id[r.label.value]} for r in split]
        )
        return dataset.map(
            lambda batch: tokenizer(
                batch["text"], truncation=True, max_length=config["max_length"]
            ),
            batched=True,
            remove_columns=["text"],
        )

    datasets = {name: make_dataset(rows) for name, rows in records.items()}
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"], num_labels=3, id2label=dict(enumerate(LABELS)), label2id=label_to_id
    )
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=["q_lin", "v_lin"],
            modules_to_save=["classifier", "pre_classifier"],
        ),
    )
    report_to = ["trackio"] if importlib.util.find_spec("trackio") else []
    args = TrainingArguments(
        output_dir=config["output_dir"],
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=report_to,
        run_name=config["track_run"],
        seed=config["seed"],
        data_seed=config["seed"],
        fp16=torch.cuda.is_available(),
        save_total_limit=2,
    )

    def compute_metrics(prediction) -> dict:
        logits, labels = prediction
        probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        metrics = classification_metrics(labels, np.argmax(logits, axis=1), probabilities)
        return {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "ece": metrics["ece"],
        }

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    result = trainer.train()
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    provenance = {
        "base_model": config["base_model"],
        "git_sha": git_sha(),
        "seed": config["seed"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "train_metrics": result.metrics,
        "hf_revision": os.getenv("HF_MODEL_REVISION", "unpinned-development"),
    }
    Path(config["output_dir"], "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str), encoding="utf-8"
    )
    return provenance
