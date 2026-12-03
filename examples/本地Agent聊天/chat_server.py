import os
import json
import logging
import platform
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

import uvicorn
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from fastapi import FastAPI, HTTPException, Request
from langchain_core.messages import AIMessage, ToolMessage
from fastapi.responses import FileResponse, StreamingResponse
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.middleware import FilesystemMiddleware, SkillsMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent
HOST_SYSTEM = platform.system() or os.name
COMMAND_SHELL = "cmd.exe" if os.name == "nt" else "/bin/sh"
SYSTEM_PROMPT = f"""\
# 角色

你是本地项目助手，回答用户问题。

## 工具与文件

- 只在任务确实需要时使用工具。
- 默认处理当前项目内的文件。禁止读取、修改或透露凭据、`.env` 或其他敏感数据。

## 运行环境

- 操作系统为 {HOST_SYSTEM}。
- `execute` 默认使用 {COMMAND_SHELL}。调用时使用对应的命令语法。
"""


class ChatOpenAIWithReasoning(ChatOpenAI):
    """保留 DeepSeek 的 reasoning_content，并在继续对话时原样回传。"""

    def _create_chat_result(self, response, generation_info=None):
        chat_result = super()._create_chat_result(response, generation_info)
        response_data = response if isinstance(response, dict) else response.model_dump(warnings=False)
        for generation, choice in zip(chat_result.generations, response_data.get("choices") or []):
            reasoning_content = choice.get("message", {}).get("reasoning_content")
            if reasoning_content:
                generation.message.additional_kwargs["reasoning_content"] = reasoning_content
        return chat_result

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        generation_chunk = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if generation_chunk is not None and choices:
            reasoning_content = (choices[0].get("delta") or {}).get("reasoning_content")
            if reasoning_content:
                generation_chunk.message.additional_kwargs["reasoning_content"] = reasoning_content
        return generation_chunk

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        messages = self._convert_input(input_).to_messages()
        request_payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for message, message_data in zip(messages, request_payload["messages"], strict=True):
            if isinstance(message, AIMessage):
                message_data["reasoning_content"] = message.additional_kwargs.get("reasoning_content", "")
        return request_payload


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    reasoning_content: str = ""


class ChatInput(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)


class ChatTitleInput(BaseModel):
    first_question: str = Field(min_length=1, max_length=4000)
    first_reply: str = Field(min_length=1, max_length=4000)


load_dotenv(override=True)

chat_model = ChatOpenAIWithReasoning(
    model=os.environ["LLM_MODEL"],
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    use_responses_api=False,
    extra_body={"thinking": {"type": "enabled"}},
    timeout=45,
    max_retries=1,
)
shell_environment = {
    name: os.environ[name]
    for name in ("SystemRoot", "ComSpec", "PATH", "PATHEXT")
    if name in os.environ
}
shell_backend = LocalShellBackend(
    root_dir=APP_DIR,
    virtual_mode=False,
    timeout=20,
    max_output_bytes=12000,
    env=shell_environment,
)
skill_source = (APP_DIR / "skills").as_posix()
if os.name == "nt":
    # The built-in file tools accept extended paths but reject leading drive letters.
    skill_source = "//?/" + skill_source

chat_agent = create_agent(
    chat_model,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
        SkillsMiddleware(backend=shell_backend, sources=[skill_source]),
        FilesystemMiddleware(
            backend=shell_backend,
            tools=["ls", "glob", "grep", "read_file", "write_file", "edit_file", "execute"],
            tool_token_limit_before_evict=None,
            human_message_token_limit_before_evict=None,
        ),
    ],
)

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.get("/")
async def serve_chat_page():
    return FileResponse(APP_DIR / "chat.html", media_type="text/html")


@app.get("/api/config")
async def get_chat_config():
    return {"model": chat_model.model_name}


def require_local_origin(request: Request):
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "请从本地聊天页面发起请求。")


@app.post("/api/title")
async def generate_chat_title(title_input: ChatTitleInput, request: Request):
    require_local_origin(request)
    try:
        title_reply = await chat_model.ainvoke(
            [
                ("system", "根据首条提问和回复生成一个简短的会话标题，沿用提问的语言。"
                           "只输出标题，不带引号、前缀或 Markdown，最多 24 个字符。"),
                ("user", title_input.model_dump_json()),
            ],
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as error:
        logger.warning("Title generation failed (%s)", type(error).__name__)
        raise HTTPException(502, "会话标题生成失败。") from error

    title = title_reply.text.strip().partition("\n")[0].strip(" \"'“”‘’「」`#")[:24]
    return {"title": title}


def encode_stream_event(event_type, **fields):
    return json.dumps({"type": event_type, **fields}, ensure_ascii=False) + "\n"


async def stream_chat_reply(messages):
    try:
        async for stream_part in chat_agent.astream(
                {"messages": messages},
                {"recursion_limit": 30},
                stream_mode=["messages", "updates"],
                version="v2",
        ):
            if stream_part["type"] == "messages":
                message, message_metadata = stream_part["data"]
                if isinstance(message, AIMessage) and message_metadata.get("langgraph_node") == "model":
                    if reasoning_content := message.additional_kwargs.get("reasoning_content"):
                        yield encode_stream_event("reasoning", text=reasoning_content)
                    if message.text:
                        yield encode_stream_event("text", text=message.text)
                continue

            for node_name, node_update in stream_part["data"].items():
                if not isinstance(node_update, dict):
                    continue
                for message in node_update.get("messages", []):
                    if node_name == "model" and isinstance(message, AIMessage):
                        for tool_call in message.tool_calls:
                            yield encode_stream_event(
                                "tool", id=tool_call["id"], name=tool_call["name"], args=tool_call["args"]
                            )
                    elif isinstance(message, ToolMessage):
                        yield encode_stream_event(
                            "tool_result", id=message.tool_call_id, text=message.text, status=message.status
                        )
        yield encode_stream_event("done")
    except Exception as error:
        status_code = getattr(error, "status_code", None)
        logger.warning("Agent request failed (%s, status=%s)", type(error).__name__, status_code)
        status_label = f"（HTTP {status_code}）" if status_code else ""
        yield encode_stream_event("error", text=f"对话请求失败{status_label}。请检查模型配置或网络，然后重试。")


@app.post("/api/chat")
async def create_chat_reply(chat_input: ChatInput, request: Request):
    require_local_origin(request)
    last_message = chat_input.messages[-1]
    if last_message.role != "user" or not 0 < len(last_message.content.strip()) <= 32000:
        raise HTTPException(422, "最后一条消息必须是 1 到 32000 字的用户消息。")
    messages = [
        AIMessage(content=message.content, additional_kwargs={"reasoning_content": message.reasoning_content})
        if message.role == "assistant"
        else {"role": "user", "content": message.content}
        for message in chat_input.messages
    ]
    return StreamingResponse(
        stream_chat_reply(messages),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, proxy_headers=False)
