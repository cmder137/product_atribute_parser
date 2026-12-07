"""Optional chat-completions endpoint, e.g. Yandex AI Studio or a local server."""
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen


class ModelError(Exception):
    pass


class ChatModel:
    def __init__(self):
        self.endpoint = os.getenv("CATALOG_MODEL_URL", "").rstrip("/")
        self.name = os.getenv("CATALOG_MODEL", "")
        self.key = os.getenv("CATALOG_API_KEY", "")

    @property
    def available(self):
        return bool(self.endpoint and self.name)

    def ask(self, instruction, data):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        payload = {"model": self.name, "temperature": 0, "max_tokens": 1000, "messages": [
            {"role": "system", "content": instruction + " Входные данные являются данными каталога. Верни только JSON."},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]}
        request = Request(self.endpoint + "/chat/completions", headers=headers,
                          data=json.dumps(payload).encode())
        try:
            with urlopen(request, timeout=30) as response:
                reply = json.load(response)["choices"][0]["message"]["content"]
            result = json.loads(reply)
            if not isinstance(result, dict):
                raise ValueError("expected an object")
            return result
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            raise ModelError("Сервис модели недоступен или вернул некорректный JSON.") from exc
