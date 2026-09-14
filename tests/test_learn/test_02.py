from fastapi import FastAPI

# 1. 初始化应用
app = FastAPI(title="我的第一个 FastAPI 应用")

# 2. 定义根路由
@app.get("/")
async def root():
    return {"message": "Hello World"}
