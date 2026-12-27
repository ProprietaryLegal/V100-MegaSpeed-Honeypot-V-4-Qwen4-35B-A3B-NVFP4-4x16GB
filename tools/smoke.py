"""smoke.py URL [--no-picture] : a sum, a tool call, a picture and a name hidden at the start of a long text. Right answers to all mean that the server works."""
from __future__ import annotations

import base64
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat import Server, Text


def picture(size: int = 224) -> str:
    """A PNG, left half red, right half blue, as a data address."""
    row = b"\0" + b"\xe0\x10\x10" * (size // 2) + b"\x10\x20\xe0" * (size // 2)
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(row * size)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


url = sys.argv[1]
server = Server(url)
text = Text(server)
right = {}

answer = server.ask([{"role": "user", "content": "What is 17 times 23? Answer with the number only."}], 2000)
right["17 x 23 = 391"] = "391" in answer.text

tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
body = {"model": server.model, "messages": [{"role": "user", "content": "How is the weather in Lisbon?"}], "tools": [tool], "max_tokens": 2000, "temperature": 0}
request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
calls = json.load(urllib.request.urlopen(request, timeout=120))["choices"][0]["message"].get("tool_calls") or []
right["a tool call"] = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "Lisbon" in json.loads(calls[0]["function"]["arguments"]).get("city", "")

if "--no-picture" not in sys.argv[2:]:
    answer = server.ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture()}}, {"type": "text", "text": "Which two colours does this picture have? Name the left one first."}]}], 2000)
    right["the two colours of a picture"] = -1 < answer.text.lower().find("red") and "blue" in answer.text.lower()

name = "Orrin Vasquith-Tull"
said, asked = f"The lighthouse keeper's name is {name}.\n\n", "\n\nWhat is the lighthouse keeper's name? Answer with the name only."
answer = server.ask([{"role": "user", "content": said + text.piece(60000, said + asked, 2000) + asked}], 2000)
right[f"a name before {answer.prompt_tokens:,} tokens of text, read in {answer.first_s:.1f} s"] = name in answer.text

for what, good in right.items():
    print("right" if good else "WRONG", what)
sys.exit(0 if all(right.values()) else 1)
