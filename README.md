# 多联 Agent

一个基于 Streamlit 的多 Agent 演示项目。

它会把用户任务拆解成结构化子任务，再交给内容 Agent、数据 Agent 和总结 Agent 协同完成，并支持：

- 结构化 JSON 拆任务
- 子任务并行执行
- 最终结果流式展示
- 导出 Markdown 报告

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 配置环境变量

复制 `.env.example` 为 `.env`，然后填写：

```env
OPENAI_API_KEY=your_api_key_here
```

3. 启动应用

```bash
streamlit run app.py
```

## 文件说明

- `app.py`: Streamlit 页面和多 Agent 协同逻辑
- `requirements.txt`: Python 依赖
- `.env.example`: 环境变量示例
