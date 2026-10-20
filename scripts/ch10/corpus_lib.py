# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
"""ch10 数据流水线纯函数:脱敏、去重、分层划分。不碰网络与 DB,可单测。"""
import random
import re

from app.core.taxonomy import LABEL2ID

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")   # 前后不能还是数字:防止咬掉长单号的子串
_LONG_DIGITS = re.compile(r"\d{10,}")            # 订单号/运单号一类长数字串
_WX_QQ = re.compile(r"(微信|weixin|wx|QQ|qq)[号:: ]*[A-Za-z0-9_-]{5,}\s?")


def desensitize(text: str) -> str:
    """脱敏:手机号 → [手机号],长数字单号 → [单号],微信/QQ 号 → 前缀+[账号]。
    商品型号(如 MH-LP100,字母开头短串)不匹配上述模式,不受影响。"""
    text = _PHONE.sub("[手机号]", text)
    text = _LONG_DIGITS.sub("[单号]", text)
    text = _WX_QQ.sub(lambda m: m.group(1) + "[账号]", text)
    return text


def dedupe(samples: list[dict]) -> list[dict]:
    """按 text 精确去重,保序取首见;顺带 strip 掉首尾空白。"""
    seen: set[str] = set()
    out: list[dict] = []
    for s in samples:
        t = s["text"].strip()
        if t and t not in seen:
            seen.add(t)
            out.append({**s, "text": t})
    return out


def split_dataset(samples: list[dict], seed: int = 42) -> tuple[list, list, list]:
    """80/10/10 分层划分:按标签组合分层;组合样本 <10 条的并进其 label id 最小
    标签的单标签层,保证小类目不至于在验证/测试里绝迹。层内 <3 条全给训练集。"""
    rng = random.Random(seed)
    combos: dict[tuple, list[dict]] = {}
    for s in samples:
        key = tuple(sorted(s["labels"], key=LABEL2ID.get))#为字典 s 中的标签列表进行排序，并将其转换 e为一个可以作为字典键（Key）的元组（Tuple）。 保证无论原始顺序如何，相同的标签组合排序后的结果完全一致。
        combos.setdefault(key, []).append(s)#根据样本的标签组合（忽略顺序），将所有样本进行归类分组。
    strata: dict[tuple, list[dict]] = {}
    for key, items in combos.items():#包含所有“键值对”的迭代器
        target = key if len(items) >= 10 else (min(key, key=LABEL2ID.get),)
        strata.setdefault(target, []).extend(items)#对样本较少的“稀有标签组合”进行降级合并，以确保最终每个分组（Strata）里的样本量不会太少。
    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for key in sorted(strata):#将字典 strata 的所有“键”（Keys）提取出来，并按照从小到大的顺序进行排序，最终返回一个排序后的列表。            
        items = strata[key]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * 0.1)) if n >= 3 else 0
        n_val = max(1, round(n * 0.1)) if n >= 3 else 0
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    return train, val, test
