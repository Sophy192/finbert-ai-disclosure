"""调用本地 FinBERT 模型，对候选 AI 句子 Excel 进行 1/2 分类。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_MODEL = PROJECT_DIR / "4.训练模型" / "最终模型"
TEXT_COLUMN = "AI_Sentence"
CLASS_NAMES = np.array(["象征性AI披露", "实质性AI披露"])


def load_tokenizer(model_dir: Path):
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


def parse_args():
    parser = argparse.ArgumentParser(description="预测候选AI句子的披露类型")
    parser.add_argument("input", type=Path, help="候选句子 Excel/CSV，必须包含 AI_Sentence 字段")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="本地模型文件夹")
    parser.add_argument("--output", type=Path, default=None, help="输出 Excel/CSV 路径")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"输入文件不存在：{args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"模型文件夹不存在：{args.model}")

    df = pd.read_excel(args.input) if args.input.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(args.input)
    if TEXT_COLUMN not in df.columns:
        raise ValueError(f"输入文件缺少 {TEXT_COLUMN} 字段；现有字段：{list(df.columns)}")

    valid = df[TEXT_COLUMN].notna() & df[TEXT_COLUMN].astype(str).str.strip().ne("")
    texts = df.loc[valid, TEXT_COLUMN].astype(str).str.strip().tolist()
    if not texts:
        raise ValueError("输入文件中没有可预测的 AI_Sentence。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True).to(device)
    loader = DataLoader(
        TextDataset(texts, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
    )

    all_probs = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            probs = torch.softmax(model(**batch).logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    internal_preds = probs.argmax(axis=1)

    # 对外统一使用：1=象征性，2=实质性。
    df["Predicted_Label"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["Predicted_Class"] = pd.NA
    df["Probability_Symbolic"] = np.nan
    df["Probability_Substantive"] = np.nan
    df["Confidence"] = np.nan
    df.loc[valid, "Predicted_Label"] = internal_preds + 1
    df.loc[valid, "Predicted_Class"] = CLASS_NAMES[internal_preds]
    df.loc[valid, "Probability_Symbolic"] = probs[:, 0]
    df.loc[valid, "Probability_Substantive"] = probs[:, 1]
    df.loc[valid, "Confidence"] = probs.max(axis=1)

    output = args.output or args.input.with_name(f"{args.input.stem}_predicted.xlsx")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        df.to_csv(output, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(output, index=False)

    counts = df["Predicted_Label"].value_counts(dropna=False).sort_index()
    print(f"设备：{device}")
    print(f"有效句子：{valid.sum():,}")
    print(f"象征性（标签1）：{int(counts.get(1, 0)):,}")
    print(f"实质性（标签2）：{int(counts.get(2, 0)):,}")
    print(f"输出文件：{output}")


if __name__ == "__main__":
    main()

