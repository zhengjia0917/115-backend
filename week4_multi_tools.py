import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "qwen/qwen4-35b-a3b"
MAX_STEPS = 6
HTTP_GET_SCHEMA = {
    "type": "function",
    "function": {
        "name": "http_get",
        "description": "Fetch a URL with HTTP GET. Return status code and a short body summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Absolute http(s) URL to fetch."
                }
            },
            "required": ["url"]
        }
    }
}
READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file from the working directory. Return the first 200 characters.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the working directory."
                }
            },
            "required": ["path"]
        }
    }
}



def call_model(messages, tools=None):
    api_key = os.environ["NVIDIA_API_KEY"]

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 512,
        "temperature": 1,
        "top_p": 0.95,
    }

    if tools is not None:
        payload["tools"] = tools

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload, timeout=180,
    )

    print("status:", resp.status_code)
    data = resp.json()

    if not resp.ok:
        print("error:", data.get("error", data))
        raise SystemExit(1)

    return data["choices"][0]["message"]

def http_get(url):
    resp = requests.get(url, timeout=10)
    return {
        "status_code": resp.status_code,
        "body_summary": resp.text[:120],
    }
def read_file(path):
    if path != "notes.txt":
        raise ValueError("File not allowed")

    with open(path, "r", encoding="utf-8") as handle:
        return {
            "path": path,
            "content": handle.read(200),
        }
TOOLS = {
    "http_get": {
        "schema": HTTP_GET_SCHEMA,
        "handler": http_get,
    },
    "read_file": {
        "schema": READ_FILE_SCHEMA,
        "handler": read_file,
    },
}
def dispatch(name, arguments):
    try:
        if name not in TOOLS:
            raise ValueError(f"unknown tool: {name}")

        args = json.loads(arguments)
        handler = TOOLS[name]["handler"]

        return {
            "ok": True,
            "result": handler(**args),
        }

    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
        }
def run(task):
    messages = [
        {"role": "user", "content": task}
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step} ---")

        assistant = call_model(
            messages,
            tools=[item["schema"] for item in TOOLS.values()]
        )

        messages.append(assistant)
        if not assistant.get("tool_calls"):
            print("reply:", assistant.get("content"))
            return
        for call in assistant["tool_calls"]:
            result = dispatch(
                call["function"]["name"],
                call["function"]["arguments"]
            )

            print("tool result:", json.dumps(result, ensure_ascii=False))

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })
    print("Reached MAX_STEPS.")


if __name__ == "__main__":
    run("請使用 http_get 查詢 https://example.com，再使用 read_file 讀取 notes.txt，最後整理兩個工具的結果。")
