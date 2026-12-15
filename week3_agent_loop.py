
import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 5
HTTP_GET_TOOL = {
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


def dispatch(name, arguments):
    if name != "http_get":
        raise ValueError(f"unknown tool: {name}")

    args = json.loads(arguments)
    return http_get(args["url"])

def run(task):
    messages = [
        {"role": "user", "content": task}
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step} ---")

        assistant = call_model(
            messages, tools=[HTTP_GET_TOOL]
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
    run("請使用 http_get 查詢 https://example.com 和 https://example.org，並比較兩個網站的結果。")
