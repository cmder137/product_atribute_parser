from contextlib import closing
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agents import process_card
from assistant_agent import answer, explain
from catalog import connect, import_cards, report
from model_client import ChatModel, ModelError


class LLMTests(unittest.TestCase):
    def test_yandex_headers_and_errors(self):
        model = ChatModel("https://ai.api.cloud.yandex.net/v1", "test-model", "test-key", project="folder")
        body = json.dumps({"choices": [{"message": {"content": json.dumps({"ok": True})}}]}).encode()
        with patch("model_client.urlopen", return_value=io.BytesIO(body)) as send:
            self.assertTrue(model.ask("Check", {})["ok"])
            request = send.call_args.args[0]
            self.assertEqual(request.get_header("Authorization"), "Api-Key test-key")
            self.assertEqual(request.get_header("Openai-project"), "folder")
            self.assertEqual(json.loads(request.data)["model"], "gpt://folder/test-model")
        with patch("model_client.urlopen", side_effect=HTTPError(model.endpoint, 401, "secret", {}, None)):
            with self.assertRaisesRegex(ModelError, "401") as error:
                model.ask("Check", {})
            self.assertNotIn("test-key", str(error.exception))
        subscription = ChatModel("https://apps.ai.api.cloud.yandex.net/v1", "gpt://folder/model", "iam")
        self.assertEqual(subscription.auth, "Bearer")
        self.assertEqual(subscription.project, "folder")

    def test_agents_through_chat_completions_http(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = json.loads(payload["messages"][-1]["content"])
                calls.append(data)
                if "requests" in data:
                    result = {"items": []}
                elif "proposals" in data:
                    attributes = data["proposals"]
                    doubtful = ["цвет"] if "цвет" in attributes else []
                    result = {"supported": [a for a in attributes if a not in doubtful],
                              "doubt": [{"attribute": a, "reason": "Проверить принадлежность устройству"}
                                        for a in doubtful]}
                elif "tools" in data:
                    result = {"tool": "summary"}
                else:
                    result = {"answer": "Проверьте очередь."}
                body = json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                model = ChatModel(f"http://127.0.0.1:{server.server_port}/v1", "test", "", "Bearer", "")
                card = {"sku_id": "1", "category_name": "Смартфоны",
                        "title": "Смартфон Xiaomi Redmi 12 8/256GB черный"}
                rows, trace = process_card(card, model)
                color = next(r for r in rows if r["attribute"] == "цвет")
                self.assertEqual(color["status"], "manual")
                self.assertEqual(color["reason"], "semantic_doubt")
                self.assertTrue(any("ИИ-проверка" in t for t in trace))
                with closing(connect(":memory:")) as db:
                    sample = (Path(__file__).resolve().parents[1] / "examples/electronics.csv").read_bytes()
                    frame = report(db, import_cards(db, sample, "demo.csv"))
                    mode, title, result = answer("Сколько карточек?", frame, model)
                    self.assertIn("языковая модель", mode)
                    self.assertEqual(explain("Сколько карточек?", title, result, model), "Проверьте очередь.")
                    self.assertEqual(calls[-1]["rows"], result)
            finally:
                server.shutdown()
                thread.join()
