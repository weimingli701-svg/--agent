import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

TaskType = Literal["content", "data"]


@dataclass
class AgentTask:
    title: str
    task_type: TaskType
    goal: str


@dataclass
class AgentResult:
    agent_name: str
    task: AgentTask
    output: str


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY，请先在 .env 中配置。")
    return OpenAI(api_key=api_key)


def safe_json_loads(text: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3:
            raw = "\n".join(lines[1:-1]).strip()
    return json.loads(raw)


def build_markdown_report(original_task: str, output: dict[str, object]) -> str:
    sections = [f"# Multi-Agent 执行报告\n", f"## 原始任务\n{original_task}\n"]

    sections.append("## 拆解任务\n")
    for index, sub_task in enumerate(output["sub_tasks"], start=1):
        sections.append(
            f"{index}. **{sub_task.title}**\n"
            f"   - 类型：`{sub_task.task_type}`\n"
            f"   - 目标：{sub_task.goal}\n"
        )

    sections.append("## Agent 输出\n")
    for index, result in enumerate(output["results"], start=1):
        sections.append(
            f"### {index}. {result.agent_name} | {result.task.title}\n"
            f"- 类型：`{result.task.task_type}`\n\n"
            f"{result.output}\n"
        )

    sections.append(f"## 最终方案\n{output['final_result']}\n")
    sections.append("## 执行日志\n")
    for line in output["logs"]:
        sections.append(f"- {line}\n")

    return "\n".join(sections)


class BaseAgent:
    def __init__(self, client: OpenAI, model: str, temperature: float, name: str, role: str):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.name = name
        self.role = role

    def run(self, task: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": f"你是{self.name}，角色是：{self.role}"},
                {"role": "user", "content": task},
            ],
        )
        return response.choices[0].message.content or ""

    def stream(self, task: str):
        stream = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": f"你是{self.name}，角色是：{self.role}"},
                {"role": "user", "content": task},
            ],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield delta


class ManagerAgent(BaseAgent):
    def split_task(self, task: str) -> list[AgentTask]:
        prompt = f"""
请将下面的任务拆解为 3 到 6 个明确的子任务，并只输出 JSON。

要求：
1. task_type 只能是 "content" 或 "data"
2. title 要简短
3. goal 要说明该子任务的目标和输出重点
4. 不要输出 Markdown，不要输出额外解释

任务：
{task}

输出 JSON 格式：
{{
  "tasks": [
    {{
      "title": "子任务标题",
      "task_type": "content",
      "goal": "具体目标"
    }}
  ]
}}
"""
        parsed = safe_json_loads(self.run(prompt))
        tasks: list[AgentTask] = []
        for item in parsed.get("tasks", []):
            task_type = item.get("task_type", "").strip()
            if task_type not in {"content", "data"}:
                continue
            tasks.append(
                AgentTask(
                    title=item.get("title", "未命名子任务").strip() or "未命名子任务",
                    task_type=task_type,
                    goal=item.get("goal", "").strip() or "请完成该子任务。",
                )
            )
        return tasks


class ContentAgent(BaseAgent):
    def execute_task(self, task: AgentTask) -> str:
        prompt = f"""
请完成下面的内容类子任务。

子任务标题：{task.title}
目标：{task.goal}

输出要求：
1. 内容具体可执行
2. 如果适合，请用小标题和要点组织
3. 优先给出适合直接落地的方案
"""
        return self.run(prompt)


class DataAgent(BaseAgent):
    def execute_task(self, task: AgentTask) -> str:
        prompt = f"""
请完成下面的数据分析类子任务。

子任务标题：{task.title}
目标：{task.goal}

输出要求：
1. 给出清晰的分析逻辑
2. 如果缺少真实数据，请基于合理假设进行分析，并明确说明是假设
3. 结论尽量可用于业务决策
"""
        return self.run(prompt)


class ReviewAgent(BaseAgent):
    def build_prompt(self, original_task: str, results: list[AgentResult]) -> str:
        compiled = "\n\n".join(
            [
                f"Agent：{result.agent_name}\n"
                f"子任务：{result.task.title}\n"
                f"类型：{result.task.task_type}\n"
                f"目标：{result.task.goal}\n"
                f"结果：{result.output}"
                for result in results
            ]
        )
        return f"""
请对以下多个 Agent 的结果做最终整合，输出一份完整、清晰、可执行的最终方案。

原始任务：
{original_task}

各 Agent 输出：
{compiled}

输出要求：
1. 结构清晰
2. 保留关键分析结论
3. 把内容建议整理成统一方案
4. 如有必要，补充执行优先级和注意事项
"""

    def summarize(self, original_task: str, results: list[AgentResult]) -> str:
        return self.run(self.build_prompt(original_task, results))

    def summarize_stream(self, original_task: str, results: list[AgentResult]):
        yield from self.stream(self.build_prompt(original_task, results))


class MultiAgentSystem:
    def __init__(self, client: OpenAI, model: str, temperature: float):
        self.manager = ManagerAgent(client, model, temperature, "任务管理Agent", "负责拆解任务")
        self.content_agent = ContentAgent(client, model, temperature, "内容Agent", "负责文案和内容生成")
        self.data_agent = DataAgent(client, model, temperature, "数据Agent", "负责分析和数据处理")
        self.reviewer = ReviewAgent(client, model, temperature, "总结Agent", "负责汇总所有结果")

    def _run_single_task(self, sub_task: AgentTask) -> AgentResult:
        if sub_task.task_type == "content":
            output = self.content_agent.execute_task(sub_task)
            return AgentResult("内容Agent", sub_task, output)

        output = self.data_agent.execute_task(sub_task)
        return AgentResult("数据Agent", sub_task, output)

    def plan(self, task: str) -> list[AgentTask]:
        return self.manager.split_task(task)

    def run_parallel_tasks(self, sub_tasks: list[AgentTask]):
        indexed_results: dict[int, AgentResult] = {}
        max_workers = min(4, len(sub_tasks))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(self._run_single_task, sub_task): index
                for index, sub_task in enumerate(sub_tasks)
            }

            for future in as_completed(future_map):
                index = future_map[future]
                yield index, future.result()

    def execute(self, task: str) -> dict[str, object]:
        logs: list[str] = []
        logs.append("任务管理Agent：开始拆解任务")
        sub_tasks = self.plan(task)

        if not sub_tasks:
            return {
                "sub_tasks": [],
                "results": [],
                "final_result": "没有解析到可执行的子任务，请调整任务描述后重试。",
                "logs": logs + ["任务管理Agent：未生成有效子任务"],
            }

        logs.append(f"任务管理Agent：生成了 {len(sub_tasks)} 个子任务")
        logs.append("内容Agent/数据Agent：开始并行执行子任务")
        indexed_results: dict[int, AgentResult] = {}

        for index, result in self.run_parallel_tasks(sub_tasks):
            sub_task = sub_tasks[index]
            indexed_results[index] = result
            logs.append(f"完成子任务 {index + 1}：{sub_task.title} [{sub_task.task_type}]")

        results = [indexed_results[index] for index in range(len(sub_tasks))]

        logs.append("总结Agent：开始整合结果")
        final_result = self.reviewer.summarize(task, results)
        logs.append("总结Agent：整合完成")

        return {
            "sub_tasks": sub_tasks,
            "results": results,
            "final_result": final_result,
            "logs": logs,
        }


st.set_page_config(page_title="Multi-Agent Demo", page_icon="🤖", layout="wide")

if "run_output" not in st.session_state:
    st.session_state.run_output = None
if "current_task" not in st.session_state:
    st.session_state.current_task = ""


def render_subtasks(container, sub_tasks: list[AgentTask]) -> None:
    container.subheader("拆解任务")
    for index, sub_task in enumerate(sub_tasks, start=1):
        container.markdown(
            f"**{index}. {sub_task.title}**  \n"
            f"类型：`{sub_task.task_type}`  \n"
            f"目标：{sub_task.goal}"
        )


def render_results(container, results: list[AgentResult]) -> None:
    container.subheader("Agent 输出")
    for index, result in enumerate(results, start=1):
        with container.expander(f"{index}. {result.agent_name} | {result.task.title}", expanded=False):
            st.caption(f"类型：{result.task.task_type}")
            st.write(result.output)


def run_with_live_updates(task: str, model: str, temperature: float) -> dict[str, object]:
    client = get_client()
    system = MultiAgentSystem(client, model=model, temperature=temperature)
    logs: list[str] = []

    status = st.status("正在执行多 Agent 流程...", expanded=True)
    subtasks_container = st.container()
    results_container = st.container()
    final_container = st.container()
    log_container = st.container()

    status.write("任务管理Agent：开始拆解任务")
    logs.append("任务管理Agent：开始拆解任务")
    sub_tasks = system.plan(task)

    if not sub_tasks:
        logs.append("任务管理Agent：未生成有效子任务")
        status.update(label="执行失败", state="error", expanded=True)
        with log_container.expander("执行日志", expanded=True):
            for line in logs:
                st.write(f"- {line}")
        return {
            "sub_tasks": [],
            "results": [],
            "final_result": "没有解析到可执行的子任务，请调整任务描述后重试。",
            "logs": logs,
        }

    logs.append(f"任务管理Agent：生成了 {len(sub_tasks)} 个子任务")
    status.write(f"任务管理Agent：生成了 {len(sub_tasks)} 个子任务")
    render_subtasks(subtasks_container, sub_tasks)

    logs.append("内容Agent/数据Agent：开始并行执行子任务")
    status.write("内容Agent/数据Agent：开始并行执行子任务")
    indexed_results: dict[int, AgentResult] = {}

    for index, result in system.run_parallel_tasks(sub_tasks):
        indexed_results[index] = result
        ordered_results = [indexed_results[i] for i in sorted(indexed_results)]
        logs.append(f"完成子任务 {index + 1}：{result.task.title} [{result.task.task_type}]")
        status.write(f"完成子任务 {index + 1}：{result.task.title} [{result.task.task_type}]")
        render_results(results_container, ordered_results)

    results = [indexed_results[index] for index in range(len(sub_tasks))]

    logs.append("总结Agent：开始整合结果")
    status.write("总结Agent：开始整合结果")
    final_container.subheader("最终方案")
    final_placeholder = final_container.empty()
    final_text = ""
    for chunk in system.reviewer.summarize_stream(task, results):
        final_text += chunk
        final_placeholder.write(final_text)

    logs.append("总结Agent：整合完成")
    status.write("总结Agent：整合完成")
    status.update(label="执行完成", state="complete", expanded=False)

    with log_container.expander("执行日志", expanded=False):
        for line in logs:
            st.write(f"- {line}")

    return {
        "sub_tasks": sub_tasks,
        "results": results,
        "final_result": final_text,
        "logs": logs,
    }

st.title("Multi-Agent 协同演示")
st.caption("用结构化拆任务的方式，让内容 Agent、数据 Agent 和总结 Agent 协同完成任务。")

with st.sidebar:
    st.header("参数设置")
    model = st.selectbox("模型", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"], index=0)
    temperature = st.slider("温度", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    st.toggle("并行执行子任务", value=True, disabled=True)
    st.caption("当前版本默认启用并行执行，可加快内容和数据子任务的整体耗时。")
    st.header("使用说明")
    st.markdown(
        """
1. 在 `.env` 中配置 `OPENAI_API_KEY`
2. 安装依赖：`pip install -r requirements.txt`
3. 运行：`streamlit run app.py`
4. 点击开始执行后，可查看拆解任务、每个 Agent 输出和执行日志
"""
    )

left, right = st.columns([1.1, 0.9])

with left:
    default_task = "为一个健身品牌制定一周的小红书运营方案，并分析目标用户"
    task = st.text_area("请输入任务", value=default_task, height=160)
    run_clicked = st.button("开始执行", type="primary", use_container_width=True)

with right:
    st.subheader("建议输入")
    st.markdown(
        """
- 为一款新品写上市传播方案，并分析核心用户
- 为一家咖啡店设计短视频内容日历，并分析竞争对手
- 为一个 AI 工具制定增长计划，并分析目标市场
"""
    )

if run_clicked:
    try:
        st.session_state.current_task = task
        st.session_state.run_output = run_with_live_updates(task, model=model, temperature=temperature)
    except Exception as exc:
        st.session_state.run_output = {"error": str(exc)}

output = st.session_state.run_output

if output:
    if "error" in output:
        st.error(f"运行失败：{output['error']}")
    elif not run_clicked:
        st.success("执行完成，已生成拆解任务、Agent 输出和最终方案。")
        render_subtasks(st.container(), output["sub_tasks"])
        render_results(st.container(), output["results"])
        final_container = st.container()
        final_container.subheader("最终方案")
        final_container.write(output["final_result"])

        report = build_markdown_report(st.session_state.current_task, output)
        st.download_button(
            "下载 Markdown 报告",
            data=report,
            file_name="multi_agent_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

        with st.expander("执行日志", expanded=False):
            for line in output["logs"]:
                st.write(f"- {line}")
