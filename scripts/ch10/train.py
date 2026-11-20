# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
"""ch10 训练:RoBERTa-wwm-ext 全参微调,17 类多标签(BCEWithLogitsLoss)。
运行:make ch10-train。设备自适应 cuda→mps→cpu(Trainer 自动挑);正则化 weight_decay + 早停盯验证集 micro-F1。
HF 下载不通时:HF_ENDPOINT=https://hf-mirror.com make ch10-train。"""
import json
import pathlib

import numpy as np
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainerCallback,
                          TrainingArguments, default_data_collator)

from app.core.taxonomy import ID2LABEL, LABEL2ID, NUM_CLASSES

BASE = "hfl/chinese-roberta-wwm-ext"
DATA = pathlib.Path("data/ch10/dataset")
OUT = pathlib.Path("data/ch10/model")


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(samples: list[dict], tokenizer) -> list[dict]:
    enc = tokenizer([s["text"] for s in samples], truncation=True,
                    padding="max_length", max_length=128)#文本编码部分：超过 128 个 token 的文本会被截断，不足 128 个 token 的文本会被填充到 128，每条文本统一编码成 128 长度
    items = []
    for i, s in enumerate(samples):
        vec = [0.0] * NUM_CLASSES                 # float 向量:BCEWithLogitsLoss 要求
        for lb in s["labels"]:
            vec[LABEL2ID[lb]] = 1.0
        items.append({"input_ids": enc["input_ids"][i],#每条文本对应的 token id 序列
                      "attention_mask": enc["attention_mask"][i],# 哪些位置是真实 token，哪些是 padding
                      "token_type_ids": enc["token_type_ids"][i],#RoBERTa 一般不太依赖它，但这里仍然保留
                      "labels": vec})#vec 是多标签分类的标签向量，每个位置代表一个类目，1 表示存在，0 表示不存在
    return items


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)#把 logits 映射到 (0, 1) 区间，表示每个标签存在的概率，概率 ≥ 0.5 判为存在，否则判为不存在，变成 0 或 1，形成 multi-hot 预测向量
    return {"micro_f1": f1_score(labels, preds, average="micro", zero_division=0),#把所有类目的判断混在一起，算一个总分 F1 = 2 × Precision × Recall / (Precision + Recall)
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}#每个类目先单独算分，再取平均


class BestInMemory(TrainerCallback):
    """最优权重快照进内存,全程零磁盘 checkpoint。
    本机磁盘只剩几百 MB:Trainer 的 save/rotate 峰值要 2-3 份权重(实测两次撞满盘),
    改为 on_evaluate 时把更优的 state_dict 复制到 CPU 内存,训练完回填、只落一次盘。"""

    def __init__(self, model):
        self.model = model
        self.best_metric = -1.0
        self.best_state = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        score = (metrics or {}).get("eval_micro_f1", -1.0)
        if score > self.best_metric:#判断是否更优
            self.best_metric = score
            self.best_state = {k: v.detach().to("cpu", copy=True)
                               for k, v in self.model.state_dict().items()}#把最优权重复制到内存


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE)#加载分类器
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=NUM_CLASSES, problem_type="multi_label_classification",#告诉模型这是多标签分类
        id2label=ID2LABEL, label2id=LABEL2ID)#加载多标签分类模型
    train_ds = encode(load_jsonl(DATA / "train.jsonl"), tokenizer)
    val_ds = encode(load_jsonl(DATA / "val.jsonl"), tokenizer)
    args = TrainingArguments(
        output_dir="data/ch10/checkpoints",       # 只放训练日志,save_strategy=no 不写权重     训练日志、临时文件默认输出目录
        eval_strategy="epoch",                    # v5 参数名,不是 evaluation_strategy   每训练完一个 epoch，就在验证集上评估一次
        save_strategy="no",                       # 零磁盘 checkpoint,最优权重走 BestInMemory   训练过程中不自动保存模型权重
        learning_rate=2e-5,#学习率，微调 BERT/RoBERTa 常用值
        per_device_train_batch_size=16,#每个设备训练时一次处理 16 条样本
        per_device_eval_batch_size=64,#每个设备评估时一次处理 64 条样本
        num_train_epochs=8,#最多训练 8 轮
        weight_decay=0.01,                        # 正则化防过拟合，权重衰减，相当于 L2 正则化，防止过拟合
        metric_for_best_model="micro_f1",         # EarlyStopping 盯它，用 micro_f1 判断哪个模型更好
        greater_is_better=True,#micro_f1 越大越好，所以设为 True
        logging_steps=20,#每 20 步打印一次训练日志
        report_to="none",#不向 WandB、TensorBoard 等平台上报日志
    )
    best_cb = BestInMemory(model)
    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer,               # 指定分词器，用于日志、保存配置等；v5 版本里不再用 tokenizer=
        data_collator=default_data_collator,#把多个样本拼成一个 batch 的整理函数
        compute_metrics=compute_metrics,#评估时计算 micro_f1、macro_f1 的函数
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2), best_cb],#训练过程中挂载的回调函数列表：如果验证集 micro_f1 连续 2 次评估没有提升，就提前停止训练。负责在每次评估后把更优的权重保存到内存。
    )
    trainer.train()
    if best_cb.best_state is not None:            # 回填验证集最优权重(替代 load_best_model_at_end)
        model.load_state_dict(best_cb.best_state)
        print(f"回填最优权重:验证集 micro-F1 {best_cb.best_metric:.4f}")
    # 验证集上扫全局最优阈值(0.30~0.70 步进 0.05)
    logits = trainer.predict(val_ds).predictions#在验证集上重新预测
    probs = 1 / (1 + np.exp(-logits))
    gold = np.array([d["labels"] for d in val_ds])
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.05):#遍历候选阈值
        f1 = f1_score(gold, (probs >= t).astype(int), average="micro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = round(float(t), 2), float(f1)#在验证集上从 0.30 到 0.70 逐个尝试阈值，哪个阈值让 micro-F1 最高，就选哪个作为最终推理时的分类阈值。
    OUT.mkdir(parents=True, exist_ok=True)#创建输出目录
    trainer.save_model(OUT)#保存模型
    tokenizer.save_pretrained(OUT)#保存分词器
    (OUT / "threshold.json").write_text(
        json.dumps({"threshold": best_t, "val_micro_f1": best_f1}))
    print(f"最优阈值 {best_t},验证集 micro-F1 {best_f1:.4f};模型已存 {OUT}")#保存最优阈值


if __name__ == "__main__":
    main()
