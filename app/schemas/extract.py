# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, description="用户的售后描述原文")


class RequestType(str, Enum):
    REFUND = "退款"
    EXCHANGE = "换货"
    REPAIR = "维修"
    COMPLAINT = "投诉"
    OTHER = "其他"


class AfterSalesTicket(BaseModel):#模型没提取到订单号，却返回了 "null"、"无" 等字符串时，把这些表示“没有”的写法统一转换成 Python 的 None。
    """从用户售后描述中提取的结构化工单。"""

    order_id: str | None = Field(
        default=None, description="订单号,原文未出现则为 null,禁止编造"
    )
    request_type: RequestType = Field(description="用户诉求类型")
    expected_solution: str = Field(description="用户期望的处理方案,一句话概括")

    @field_validator("order_id", mode="before")#为 order_id 字段注册一个校验函数。mode="before" 表示：先处理输入值，再让 Pydantic 按字段定义进行类型校验。
    @classmethod
    def _normalize_missing_order_id(cls, v: object) -> object:#cls 代表所属的类，这里没有用到。v 是传进来的原始字段值。object 表示输入和返回值可能是各种类型，并不限于字符串。
        # 模型偶尔把"没有订单号"表达成占位字符串而非省略参数,统一归一为 None
        if isinstance(v, str) and v.strip().lower() in {"", "null", "none", "n/a", "无"}:
            return None
        return v
