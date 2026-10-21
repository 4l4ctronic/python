# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
import logging

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.runnables import Runnable

from app.core.llm import get_chat_model
from app.core.prompts import EXTRACT_PROMPT
from app.schemas.extract import AfterSalesTicket, ExtractRequest

logger = logging.getLogger(__name__)
router = APIRouter()#创建一个API路由器，用于定义和管理API端点。


def get_extractor() -> Runnable:#返回一个Runnable对象，这个对象是EXTRACT_PROMPT和模型组合在一起的,Runnable是LangChain的抽象概念，表示一个可执行的组件。
    model = get_chat_model()
    return EXTRACT_PROMPT | model.with_structured_output(AfterSalesTicket)#|是LangChain的管道操作符，用于将两个组件连接在一起。with_structured_output结构化输出


@router.post("/api/extract", response_model=AfterSalesTicket)#定义一个POST请求的端点，用于提取售后工单。
async def extract(
    req: ExtractRequest, extractor: Runnable = Depends(get_extractor)#Depends是FastAPI的依赖注入机制，用于自动获取依赖项。
) -> AfterSalesTicket:
    try:
        return await extractor.ainvoke({"text": req.text})#调用Runnable对象，传入请求参数，返回结果。
    except Exception as exc:
        logger.exception("结构化提取失败")
        raise HTTPException(status_code=502, detail="上游模型暂时不可用,请稍后重试") from exc
