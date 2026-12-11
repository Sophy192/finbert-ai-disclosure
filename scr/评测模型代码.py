"""评估本地 FinBERT 二分类模型。

对外标签：1 = 象征性 AI 披露，2 = 实质性 AI 披露。
模型内部标签：0 = 象征性，1 = 实质性。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_MODEL = PROJECT_DIR / "4.训练模型" / "最终模型"
DEFAULT_TEST = (
    PROJECT_DIR
    / "3 标注AI句子和构建模型训练集"
    / "模型训练数据"
    / "2轮"
    / "test_balanced.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "evaluation"
TEXT_COLUMN = "AI_Sentence"
LABEL_COLUMN = "Label"
CLASS_NAMES = ["象征性AI披露", "实质性AI披露"]


def load_tokenizer(model_dir: Path):
    """优先按标准格式加载；缺少 vocab.txt 时回退到 tokenizer.json。"""
    try:
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    except Exception:
        tokenizer_file = model_dir / "tokenizer.json"
        if not tokenizer_file.exists():
            raise
        return PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_file),
            unk_token="[UNK]",
            sep_token="[SEP]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            mask_token="[MASK]",
        )


def normalize_labels(series: pd.Series) -> np.ndarray:
    """同时兼容数据文件中的 0/1 和 1/2 两种标签口径。"""
    numeric = pd.to_numeric(series, errors="raise").astype(int)
    unique = set(numeric.dropna().unique().tolist())
    if unique <= {0, 1}:
        return numeric.to_numpy()
    if unique <= {1, 2}:
        return (numeric - 1).to_numpy()
    raise ValueError(f"{LABEL_COLUMN} 只能使用 0/1 或 1/2，实际发现：{sorted(unique)}")


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length: int):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )


def collate_batch(items):
    return {key: torch.cat([item[key] for item in items], dim=0) for key in items[0]}


def predict(model, loader, device):
    predictions, probabilities = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)
            predictions.extend(probs.argmax(dim=-1).cpu().numpy().tolist())
            probabilities.extend(probs.cpu().numpy().tolist())
    return np.asarray(predictions), np.asarray(probabilities)


def parse_args():
    parser = argparse.ArgumentParser(description="评估 FinBERT AI 披露分类模型")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="本地模型文件夹")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST, help="测试集 CSV 或 XLSX")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"模型文件夹不存在：{args.model}")
    if not args.test.exists():
        raise FileNotFoundError(f"测试集不存在：{args.test}")

    df = pd.read_excel(args.test) if args.test.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(args.test)
    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"测试集缺少字段：{sorted(missing)}")
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    df = df[df[TEXT_COLUMN].ne("")].reset_index(drop=True)
    labels = normalize_labels(df[LABEL_COLUMN])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True).to(device)
    loader = DataLoader(
        TextDataset(df[TEXT_COLUMN], tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )
    preds, probs = predict(model, loader, device)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    macro_f1 = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)[2]
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    metrics = {
        "samples": int(len(df)),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(macro_f1),
        "precision_substantive": float(precision),
        "recall_substantive": float(recall),
        "f1_substantive": float(f1),
        "device": str(device),
        "label_mapping": {"1": "象征性AI披露", "2": "实质性AI披露"},
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(cm, index=["真实_象征性", "真实_实质性"], columns=["预测_象征性", "预测_实质性"]).to_csv(
        args.output_dir / "confusion_matrix.csv", encoding="utf-8-sig"
    )
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4, zero_division=0)
    (args.output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    result = df.copy()
    result["True_Label"] = labels + 1
    result["Predicted_Label"] = preds + 1
    result["Predicted_Class"] = np.where(preds == 0, CLASS_NAMES[0], CLASS_NAMES[1])
    result["Probability_Symbolic"] = probs[:, 0]
    result["Probability_Substantive"] = probs[:, 1]
    result["Confidence"] = probs.max(axis=1)
    result["Correct"] = labels == preds
    result.to_excel(args.output_dir / "test_predictions.xlsx", index=False)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\n结果已保存到：{args.output_dir}")


if __name__ == "__main__":
    main()

