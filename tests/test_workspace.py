from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from catalog import connect

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
    def test_llm_settings_enable_assistant(self):
        with TemporaryDirectory() as tmp, patch("catalog.connect", side_effect=lambda _: connect(Path(tmp) / "ui.db")), \
                patch("model_client.ChatModel.ask", return_value={"ok": True}) as ask:
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            next(b for b in app.button if b.label == "Настройки LLM").click().run()
            next(x for x in app.text_input if x.label == "URI или имя модели").set_value("model")
            next(x for x in app.text_input if x.label == "Идентификатор каталога (Yandex)").set_value("folder")
            next(x for x in app.text_input if x.label == "API-ключ или IAM-токен").set_value("test-key")
            next(b for b in app.button if b.label == "Сохранить и проверить связь").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Связь подтверждена" in s.value for s in app.success))
            ask.assert_called_once()
            next(b for b in app.button if b.label == "Импорт").click().run()
            next(b for b in app.button if b.label == "Открыть демопример").click().run()
            next(b for b in app.button if b.label == "Помощник").click().run()
            checkbox = next(c for c in app.checkbox if c.label == "Ответ с помощью LLM")
            self.assertFalse(checkbox.disabled)

    def test_first_import_review_and_filtered_assistant(self):
        with TemporaryDirectory() as tmp, patch("catalog.connect", side_effect=lambda _: connect(Path(tmp) / "ui.db")):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(app.exception)

            self.assertEqual(app.title[0].value, "Импорт каталога")
            click("Открыть демопример")
            self.assertEqual(app.title[0].value, "Обзор каталога")
            app.multiselect[0].set_value(["Поставщик А"]).run()
            click("Начать проверку")
            count = len(app.selectbox[0].options)
            next(x for x in app.text_input if x.label == "Значение для каталога").set_value("проверено")
            click("Сохранить решение")
            self.assertEqual(len(app.selectbox[0].options), count - 1)
            click("Помощник")
            app.text_input[0].set_value("Почему значения ушли на проверку?")
            click("Получить ответ")
            self.assertEqual(int(app.dataframe[0].value["Количество"].sum()), count - 1)
