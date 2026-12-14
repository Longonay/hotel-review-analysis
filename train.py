"""BERT 中文情感分析微调（在 Kaggle 等 GPU 环境运行）

数据集：ChnSentiCorp（lansinuote/ChnSentiCorp），1=好评 0=差评
模型：google-bert/bert-base-chinese，微调 3 epoch，测试集准确率 94.5%
"""
import torch
import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

print(torch.cuda.get_device_name(0))
ds = load_dataset("lansinuote/ChnSentiCorp")
print(ds)

model_name = "google-bert/bert-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(batch):
    # padding="max_length" 必不可少：评论长短不一，不填充无法拼 batch
    return tokenizer(batch["text"], truncation=True,
                     max_length=128, padding="max_length")


ds = ds.map(tokenize, batched=True)
ds = ds.rename_column("label", "labels")
ds.set_format("torch", columns=["input_ids", "attention_mask",
                                "token_type_ids", "labels"])

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)


def metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"accuracy": accuracy_score(p.label_ids, preds)}


args = TrainingArguments(
    output_dir="./sentiment_model",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=50,
    report_to=[],
)

trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                  eval_dataset=ds["validation"], compute_metrics=metrics)
trainer.train()
print("测试集结果:", trainer.evaluate(ds["test"]))
trainer.save_model("./sentiment_model")
tokenizer.save_pretrained("./sentiment_model")

# 导出 ONNX（供轻量服务器推理）：
#   pip install onnx onnxscript
#   model = model.cpu(); model.eval()
#   dummy = {k: torch.ones(1, 128, dtype=torch.long)
#            for k in ["input_ids", "attention_mask", "token_type_ids"]}
#   torch.onnx.export(model, tuple(dummy.values()), "deploy_model/model.onnx",
#       input_names=list(dummy), output_names=["logits"],
#       dynamic_axes={k: {0: "batch", 1: "seq"} for k in dummy}
#                    | {"logits": {0: "batch"}},
#       opset_version=17, dynamo=False)
# 注意：模型必须先 .cpu()，否则与 CPU 假数据设备不一致会导出失败。
