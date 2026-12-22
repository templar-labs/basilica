# Call managed inference

Use this guide once your account has been approved and the service has
announced the model. Check that `basilica tokens create --help` lists
`--inference`. Sign in with the account that will own the key.

```bash
basilica login
basilica tokens create first-chat --inference --expires-in 1h
```

Save the key when it appears. The gateway takes this signed key as a bearer
token. Use a separate key for each application to keep their prompt caches
isolated. Omit `--expires-in` only if you intend to manage expiry by revocation.
If creation is denied, ask for inference access. If the connection drops
during creation, check `basilica tokens list` before retrying and revoke any
new key whose value you did not receive.

This Python 3 example prompts for the key without saving it in shell history.
It checks model access before sending one billable chat request.

```python
from getpass import getpass
import json
from urllib.request import Request, urlopen

base = "https://inference.basilica.ai/v1"
model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
headers = {"Authorization": "Bearer " + getpass("Inference key: "),
           "Content-Type": "application/json"}

with urlopen(Request(base + "/models", headers=headers), timeout=30) as response:
    if model not in {item["id"] for item in json.load(response)["data"]}:
        raise SystemExit("This model is unavailable to this key.")

body = {"model": model, "messages": [{"role": "user", "content": "What is 17 times 23?"}],
        "max_tokens": 2048}
request = Request(base + "/chat/completions", json.dumps(body).encode(), headers)
with urlopen(request, timeout=180) as response:
    choice = json.load(response)["choices"][0]
    if choice["finish_reason"] != "stop" or not choice["message"].get("content"):
        raise SystemExit("No complete answer. The model may have used the limit on reasoning.")
    print(choice["message"]["content"])
```

A 401 means the gateway could not authenticate the key. Check expiry and
whether you created an inference key. For a 429, reduce parallel requests
and respect `Retry-After` when present.

Revoke the example key when finished. Revocation can take time to reach
the gateway.

```bash
basilica tokens revoke first-chat
```
