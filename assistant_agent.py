"""Manager assistant: select a bounded analytic operation and return its actual result."""
from catalog import pending, summary
from model_client import ModelError

TOOLS = {"summary", "reasons", "attributes", "suppliers", "examples", "decisions"}
WORDS = {"suppliers": ("поставщик",), "attributes": ("атрибут", "характеристик"),
         "examples": ("пример", "покажи карточ"), "decisions": ("исправ", "подтверд", "менеджер"),
         "reasons": ("причин", "почему", "конфликт")}


def answer(question, frame, model=None):
    tool = next((k for k, words in WORDS.items() if any(w in question.lower() for w in words)), "summary")
    mode = "Локальный разбор вопроса"
    if model and model.available:
        try:
            choice = model.ask('Выбери один отчёт для ответа на вопрос менеджера. Верни {"tool":"..."}',
                               {"question": question, "tools": sorted(TOOLS)}).get("tool")
            if isinstance(choice, str) and choice in TOOLS:
                tool, mode = choice, "Отчёт выбрала языковая модель"
        except ModelError as exc:
            mode += ". " + str(exc)
    if tool == "summary":
        return mode, "Сводка по выбранным карточкам", summary(frame)
    queued = pending(frame)
    if tool == "examples":
        return mode, "Примеры из текущей очереди", queued[["sku", "attribute", "reason", "evidence"]].head(10)
    if tool == "decisions":
        return mode, "Решения менеджера", frame.decision.dropna().value_counts().rename("Количество").reset_index()
    column = {"suppliers": "supplier", "attributes": "attribute", "reasons": "reason"}[tool]
    counts = queued[column].value_counts().rename("Количество").reset_index()
    return mode, {"suppliers": "Нагрузка по поставщикам", "attributes": "Атрибуты в очереди",
                  "reasons": "Причины текущей очереди"}[tool], counts
