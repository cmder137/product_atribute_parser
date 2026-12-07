"""Run with: python -m streamlit run app.py"""
from contextlib import closing
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from assistant_agent import answer
from catalog import connect, import_cards, pending, report, review, summary
from model_client import ChatModel

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Каталог техники", layout="wide")
st.title("Каталог техники")
model = ChatModel()
with st.sidebar:
    st.header("Обработка каталога")
    upload = st.file_uploader("Файл поставщика", type=["csv", "parquet"],
                              help="CSV в UTF-8 или Parquet. Нужны sku_id и title.")
    use_model = st.checkbox("Использовать языковую модель", disabled=not model.available,
                            help="При включении текст карточек передаётся на настроенный сервер модели.")
    load_upload = st.button("Обработать файл", disabled=upload is None, type="primary")
    load_demo = st.button("Открыть демопример")

with closing(connect(ROOT / "local" / "catalog.sqlite3")) as db:
    if load_upload or load_demo:
        try:
            content = upload.getvalue() if load_upload else (ROOT / "examples/electronics.csv").read_bytes()
            name = upload.name if load_upload else "Демо — электроника.csv"
            with st.spinner("Агенты обрабатывают карточки…"):
                st.session_state["selected_batch"] = import_cards(db, content, name, model if use_model else None)
        except (ValueError, UnicodeError, OSError) as exc:
            st.error(f"Не удалось импортировать файл: {exc}")
    batches = db.execute("SELECT id,name,created FROM imports ORDER BY id DESC").fetchall()
    if not batches:
        st.info("Загрузите каталог поставщика или откройте демопример в боковой панели.")
        st.stop()
    labels = {r["id"]: f'{r["name"]} · {r["created"]} UTC' for r in batches}
    batch = st.sidebar.selectbox("Загрузка", list(labels), format_func=labels.get, key="selected_batch")
    frame = report(db, batch)
    suppliers = st.sidebar.multiselect("Поставщики", sorted(frame.supplier.unique()))
    if suppliers:
        frame = frame[frame.supplier.isin(suppliers)]
    stats = summary(frame)
    dashboard, queue, helper = st.tabs(["Аналитика", f"На проверке · {stats['Осталось проверить']}", "Помощник"])
    with dashboard:
        for col, label in zip(st.columns(4), ["Карточек", "Атрибутов", "Принято автоматически", "Осталось проверить"]):
            col.metric(label, stats[label])
        st.caption(f"Передано на проверку за загрузку: {stats['Передано на проверку']}. "
                   f"Карточек в текущей очереди: {stats['Карточек в очереди']}. "
                   f"Решений менеджера: {stats['Решений менеджера']}.")
        wait = pending(frame)
        if not wait.empty:
            dimension = st.selectbox("Группировка очереди", ["reason", "attribute", "supplier", "category"],
                                     format_func={"reason": "Причина", "attribute": "Характеристика",
                                                  "supplier": "Поставщик", "category": "Категория"}.get)
            st.bar_chart(wait[dimension].value_counts().rename("Атрибуты"))
        if not frame.decision.dropna().empty:
            st.write("Решения менеджера")
            st.dataframe(frame.decision.dropna().value_counts().rename("Количество"))
        view = frame[["sku", "attribute", "proposed", "initial_status", "reason", "evidence", "decision", "final_value"]]
        st.dataframe(view, hide_index=True, use_container_width=True)
        st.download_button("Скачать результаты CSV", view.to_csv(index=False).encode("utf-8-sig"),
                           "catalog-results.csv", "text/csv")
    with queue:
        if wait.empty:
            st.success("Все значения обработаны.")
        else:
            choices = {r.id: f"{r.sku} · {r.attribute}" for r in wait.itertuples()}
            selected = st.selectbox("Спорное значение", list(choices), format_func=choices.get)
            item = wait[wait.id == selected].iloc[0]
            st.subheader(item.title)
            st.write(f"Характеристика: {item.attribute} · Причина: {item.reason}")
            st.text(item.evidence or "В исходном тексте нет подтверждающей цитаты.")
            card = db.execute("SELECT source,trace FROM cards WHERE batch=? AND sku=?", (batch,item.sku)).fetchone()
            with st.expander("Исходная карточка и действия агентов"):
                st.json(json.loads(card["source"]))
                st.write(json.loads(card["trace"]))
            with st.form(f"review_{selected}"):
                value = st.text_input("Значение для каталога", item.proposed or "")
                action = st.radio("Решение", ["corrected", "confirmed", "skipped"],
                                  format_func={"corrected":"Сохранить введённое", "confirmed":"Подтвердить предложение",
                                               "skipped":"Оставить пустым"}.get, horizontal=True)
                if st.form_submit_button("Записать решение"):
                    try:
                        review(db, selected, action, value)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
    with helper:
        with st.form("ask"):
            question = st.text_input("Вопрос о выбранной загрузке", placeholder="Почему значения ушли на проверку?")
            if st.form_submit_button("Получить ответ") and question.strip():
                method, title, result = answer(question, frame, model if use_model else None)
                st.caption(method)
                st.write(title)
                if isinstance(result, dict):
                    result = pd.DataFrame(result.items(), columns=["Показатель", "Значение"])
                st.dataframe(result, hide_index=True, use_container_width=True)
