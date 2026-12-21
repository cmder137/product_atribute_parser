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
    suppliers = [s for s in frame.supplier.unique() if s and s.casefold() in question.casefold()]
    if suppliers:
        frame = frame[frame.supplier.isin(suppliers)]
        mode += " · " + ", ".join(suppliers)
    if tool == "summary":
        return mode, "Сводка по выбранным карточкам", summary(frame)
    queued = pending(frame)
    if tool == "examples":
        return mode, "Примеры из текущей очереди", queued[["sku", "attribute", "reason", "evidence"]].head(10)
    if tool == "decisions":
        return mode, "Решения менеджера", frame.decision.dropna().value_counts().rename("Количество").reset_index()
    column = {"suppliers": "supplier", "attributes": "attribute", "reasons": "reason"}[tool]
    counts = queued[column].value_counts().rename("Количество").reset_index()
    if not counts.empty:
        top = counts.iloc[0]
        mode += f". На первом месте: {top[column]} — {top.iloc[1]} из {len(queued)} ожидающих полей."
    return mode, {"suppliers": "Нагрузка по поставщикам", "attributes": "Атрибуты в очереди",
                  "reasons": "Причины текущей очереди"}[tool], counts


def explain(question, title, result, model):
    """Explain a calculated report without giving the model access to the database."""
    if isinstance(result, dict):
        data = result
        truncated = False
    else:
        data = result.head(20).fillna("").to_dict("records")
        truncated = len(result) > 20
    response = model.ask(
        'Ты помощник менеджера интернет-магазина. Ответь по-русски на вопрос по рассчитанному отчёту. '
        'Используй только переданные данные, не придумывай числа, причины или характеристики. '
        'Если данных недостаточно, сообщи об этом. Если отчёт обрезан, учитывай ограничение. '
        'Дай краткое объяснение и при необходимости конкретное следующее действие. Верни {"answer":"текст"}.',
        {"question": question, "report": title, "rows": data, "truncated": truncated})
    text = response.get("answer")
    if not isinstance(text, str) or not text.strip():
        raise ModelError("Помощник вернул ответ в неверном формате.")
    return text[:2000]

