# ========== 先运行这行安装依赖 ==========
!pip install sentencepiece -q

# ========== 完整训练代码（平衡数据集 + 5轮 + 双指标）==========
import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

print("1. 正在读取平衡后的数据...")
train_df = pd.read_csv('train_balanced.csv')
val_df = pd.read_csv('val_balanced.csv')
test_df = pd.read_csv('test_balanced.csv')

train_df = train_df[['AI_Sentence', 'Label']].rename(columns={'AI_Sentence': 'text', 'Label': 'label'})
val_df = val_df[['AI_Sentence', 'Label']].rename(columns={'AI_Sentence': 'text', 'Label': 'label'})
test_df = test_df[['AI_Sentence', 'Label']].rename(columns={'AI_Sentence': 'text', 'Label': 'label'})

train_df['label'] = train_df['label'] - 1
val_df['label'] = val_df['label'] - 1
test_df['label'] = test_df['label'] - 1

print(f"训练集: {len(train_df)}条 | 象征性: {len(train_df[train_df['label']==0])} | 实质性: {len(train_df[train_df['label']==1])}")
print(f"验证集: {len(val_df)}条 | 象征性: {len(val_df[val_df['label']==0])} | 实质性: {len(val_df[val_df['label']==1])}")
print(f"测试集: {len(test_df)}条 | 象征性: {len(test_df[test_df['label']==0])} | 实质性: {len(test_df[test_df['label']==1])}")

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)

print("\n2. 正在加载模型...")
model_name = "yiyanghkust/finbert-tone"

tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("3. 分词中...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# class weights
device = 'cuda' if torch.cuda.is_available() else 'cpu'
weights_tensor = torch.tensor([1.0, 10.0], dtype=torch.float).to(device)
print(f"\n类别权重: 象征性=1.0, 实质性=10.0")

from torch import nn
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=weights_tensor)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# 🔥 改动1：同时输出macro和binary
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    
    # macro: 两类平均（参考）
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    # binary: 只看实质性（核心）
    p_binary, r_binary, f1_binary, _ = precision_recall_fscore_support(
        labels, preds, average='binary', pos_label=1, zero_division=0
    )
    
    return {
        'accuracy': round(acc, 4),
        'f1_macro': round(f1_macro, 4),
        'f1_substantive': round(f1_binary, 4),
        'precision_substantive': round(p_binary, 4),
        'recall_substantive': round(r_binary, 4),
    }

# 🔥 改动2：epochs=5
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir='./logs',
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_substantive",
)

trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

print("\n🚀 开始训练 (5轮)...")
trainer.train()

print("\n🏆 测试集评估...")
eval_results = trainer.evaluate(tokenized_test)

predictions = trainer.predict(tokenized_test)
preds = predictions.predictions.argmax(-1)
labels = predictions.label_ids
cm = confusion_matrix(labels, preds)

print("\n" + "=" * 60)
print("🎯 测试结果")
print("=" * 60)
print(f"\n准确率: {eval_results['eval_accuracy']*100:.2f}%")
print(f"F1 (两类平均/macro): {eval_results['eval_f1_macro']*100:.2f}%")
print(f"F1 (实质性/binary): {eval_results['eval_f1_substantive']*100:.2f}%")
print(f"精确率(实质性): {eval_results['eval_precision_substantive']*100:.2f}%")
print(f"召回率(实质性): {eval_results['eval_recall_substantive']*100:.2f}%")

print(f"\n混淆矩阵:")
print(f"           预测:象征性  预测:实质性")
print(f"真实:象征性    {cm[0,0]:>6}      {cm[0,1]:>6}")
print(f"真实:实质性    {cm[1,0]:>6}      {cm[1,1]:>6}")

print(f"\n预测统计: 象征性={(preds==0).sum()} | 实质性={(preds==1).sum()}")

trainer.save_model("./finbert_final")
tokenizer.save_pretrained("./finbert_final")
!zip -r finbert_final.zip ./finbert_final
print("\n✅ 完成!")