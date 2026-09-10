import json
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-V4-Flash",
    base_url="https://api.siliconflow.cn/v1",
    api_key="sk-rbnyswpvpashatjvrqhnpbhqtmwzuxlehqsifqmztijidjsk",
)

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


# 1. 声明你要什么形状的数据
class AftersaleNote(BaseModel):
    product: str  = Field(description="用户提到的商品名称")
    issue:   str  = Field(description="用户遇到的问题，简短描述")
    urgent:  bool = Field(description="用户是否表达了紧急、着急的意思")

# 2. 把这个形状焊到模型上
structured_llm = llm.with_structured_output(AftersaleNote)

# 3. 调用
text = "东西挺好的就是发货慢了点，不过也不急"
note = structured_llm.invoke(f"从这段售后留言里提取信息：{text}")

print(type(note))     # <class '__main__.AftersaleNote'>
print(note.product)   # 蓝牙耳机
print(note.issue)     # 右耳无声
print(note.urgent)    # True   ← 注意是 Python 的 bool，不是字符串

if note.urgent:
    print("→ 派加急工单")