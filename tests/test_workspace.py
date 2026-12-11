from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from catalog import connect

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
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
