# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
"""ch10 ONNX 导出:torch 模型 → onnx(变长 batch/seq),导出后跑测试集校验与 torch 预测完全一致。
注意:torch 2.9+ 的 torch.onnx.export 默认 dynamo=True,导 HF 模型此处显式 dynamo=False
走 TorchScript 导出器 + dynamic_axes 稳定路线(Context7 查证)。运行:make ch10-export。
落 reports/export_report.json 给验收页读(/acceptance):校验条数、不一致条数、产物大小。"""
import datetime as dt
import json
import pathlib
import shutil

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = pathlib.Path("data/ch10/model")
OUT = pathlib.Path("data/ch10/onnx")
TEST = pathlib.Path("data/ch10/dataset/test.jsonl")
REPORTS = pathlib.Path("data/ch10/reports")


def _write_report(checked: int, mismatch: int) -> None:
    """一致性校验的结论落盘;失败也写,验收页要能看见「上次导出没过」而不是一片空白。"""
    onnx_path = OUT / "model.onnx"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "export_report.json").write_text(json.dumps({
        "ran_at": dt.datetime.now().isoformat(timespec="seconds"),
        "checked": checked, "mismatch": mismatch, "passed": mismatch == 0,
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size if onnx_path.exists() else 0,
        "opset": 17,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


class LogitsWrapper(torch.nn.Module):
    """HF 模型输出是 ModelOutput dict,导出前包一层只回 logits 张量。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    wrapper = LogitsWrapper(model)#HF 模型的 forward 默认返回一个 ModelOutput 对象，里面包含 logits、loss 等字段。ONNX 导出时最好只输出张量，所以用 LogitsWrapper 包一层，让导出图只输出 logits。
    sample = tokenizer(["买大了想退", "快递到哪了"], padding=True, return_tensors="pt")
    dyn = {0: "batch", 1: "seq"}
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
        str(OUT / "model.onnx"),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": dyn, "attention_mask": dyn,
                      "token_type_ids": dyn, "logits": {0: "batch"}},#声明动态维度：0=batch 表示 batch 大小可变，1=seq 表示序列长度可变
        dynamo=False,
        opset_version=17,
    )#输入：三个数字数组,输出：一个 logits 数组
    tokenizer.save_pretrained(OUT)          # 带出 tokenizer.json 给轻运行时用,ONNX 模型本身只保存计算图和权重，不包含分词器和阈值。所以这里把：tokenizer.json 等分词器文件复制到 ONNX 目录；
    shutil.copy(MODEL_DIR / "threshold.json", OUT / "threshold.json")#训练阶段搜索出的最优 threshold.json 也一起带过去。

    # 一致性校验:测试集全量,ONNX 与 torch 的过线标签必须完全一致。
    # 参照模型必须重新加载:tracing 会把 transformers v5 masking_utils 的分支
    # 打成常量、污染进程内已有模型(实测被污染的参照 logits 差到 1.88,而文件本身没问题)
    ref = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    ref.eval()
    threshold = json.loads((OUT / "threshold.json").read_text())["threshold"]#从 threshold.json 里读出之前搜索得到的最优阈值；
    texts = [json.loads(l)["text"]
             for l in TEST.read_text(encoding="utf-8").splitlines() if l.strip()]#从测试集里逐行读取 text 字段，作为一致性校验的数据。
    sess = ort.InferenceSession(str(OUT / "model.onnx"),
                                providers=["CPUExecutionProvider"])#初始化 ONNX Runtime 推理会话
    mismatch = 0
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i:i + 32], truncation=True, padding=True,
                            max_length=128, return_tensors="pt")#用同一套分词规则编码，保证 PyTorch 和 ONNX 的输入完全一致。
            t_logits = ref(**enc).logits.numpy()#干净 PyTorch 模型的输出；
            (o_logits,) = sess.run(["logits"], {k: v.numpy() for k, v in enc.items()})#ONNX Runtime 的输出。
            assert np.allclose(t_logits, o_logits, atol=1e-3), "logits 超容差"#第一层校验：logits 数值接近
            t_pred = (1 / (1 + np.exp(-t_logits)) >= threshold)#第二层校验：过线标签完全一致
            o_pred = (1 / (1 + np.exp(-o_logits)) >= threshold)
            mismatch += int((t_pred != o_pred).any(axis=1).sum())#如果某条样本在任意一个标签上预测不同，就计为一条不一致。
    _write_report(len(texts), mismatch)
    if mismatch:
        raise SystemExit(f"ONNX 与 torch 预测不一致 {mismatch} 条,导出失败")
    print(f"ONNX 导出并校验通过({len(texts)} 条预测完全一致):{OUT}/model.onnx")


if __name__ == "__main__":
    main()
