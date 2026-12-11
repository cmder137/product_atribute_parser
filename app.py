"""Manager workspace for catalog imports, reviews and analytics."""
from contextlib import closing
from html import escape
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from assistant_agent import answer
from catalog import connect, import_cards, pending, report, review, summary
from model_client import ChatModel

ROOT = Path(__file__).resolve().parent
PAGES = {"Обзор": "dashboard", "Очередь проверки": "inbox", "Помощник": "forum", "Импорт": "file_upload"}
REASONS = {
    "not_found": "Значение не найдено", "conflict": "Расхождение источников",
    "low_confidence": "Недостаточно уверенности", "low_information_card": "Мало данных о товаре",
    "no_source_span": "Отсутствует цитата", "value_too_long": "Слишком длинное значение",
    "unconfirmed_source": "Цитата не подтверждена", "accessory_context": "Упоминание аксессуара",
    "semantic_doubt": "Неоднозначный смысл", "not_in_dictionary": "Нет в справочнике",
    "unparsed_numeric": "Не распознано число", "llm_proposal": "Предложение модели",
    "llm_supported": "Предложение прошло проверку модели", "ok": "Проверено",
    "explicit_device_color": "Цвет указан явно",
}
DECISIONS = {"confirmed": "Подтверждено", "corrected": "Исправлено", "skipped": "Оставлено пустым"}
COLUMNS = {"sku": "SKU", "attribute": "Характеристика", "proposed": "Предложение",
           "initial_status": "Исходный статус", "reason": "Причина", "evidence": "Цитата",
           "decision": "Решение", "final_value": "Итог", "supplier": "Поставщик", "category": "Категория"}


def number(value):
    return f"{value:,}".replace(",", " ")


def go(page):
    st.session_state.page = page


def display_table(frame):
    view = frame.copy()
    for col, labels in {"reason": REASONS, "decision": DECISIONS, "initial_status": {
            "auto": "Принято", "manual": "На проверке", "missing": "Пропуск", "rejected": "Отклонено"}}.items():
        if col in view:
            view[col] = view[col].replace(labels)
    st.dataframe(view.rename(columns=COLUMNS), hide_index=True, use_container_width=True)


def import_page(db, model):
    st.title("Импорт каталога")
    st.write("Выберите CSV в UTF-8 или Parquet с колонками sku_id и title.")
    upload = st.file_uploader("Файл поставщика", type=["csv", "parquet"])
    use_model = st.checkbox("Подключить модель для уточнений", disabled=not model.available,
                            help="При включении текст карточек передаётся на настроенный сервер модели.")
    uploaded = st.button("Обработать файл", type="primary", disabled=upload is None)
    demo = st.button("Открыть демопример")
    if uploaded or demo:
        try:
            content = upload.getvalue() if uploaded else (ROOT / "examples/electronics.csv").read_bytes()
            name = upload.name if uploaded else "Демо — электроника.csv"
            with st.spinner("Обрабатываем карточки…"):
                batch = import_cards(db, content, name, model if use_model else None)
        except (ValueError, UnicodeError, OSError) as exc:
            st.error(f"Не удалось импортировать файл. {exc}")
            return
        st.session_state.next_batch = batch
        go("Обзор")
        st.rerun()


def overview(frame, wait, stats):
    st.title("Обзор каталога")
    with st.container(border=True):
        left, right = st.columns([2, 1])
        with left:
            st.markdown(f'<div class="hero"><small>Атрибуты в очереди</small><strong>{number(len(wait))}</strong></div>',
                        unsafe_allow_html=True)
            st.caption(f"Карточек, которым нужна проверка · {number(stats['Карточек в очереди'])}")
        right.button("Начать проверку", icon=":material/arrow_forward:", type="primary",
                     disabled=wait.empty, on_click=go, args=("Очередь проверки",))
        bands = [("auto", "Принято автоматически", stats["Принято автоматически"]),
                 ("done", "Решено менеджером", stats["Решений менеджера"]),
                 ("waiting", "В очереди", len(wait))]
        bars = "".join(f'<i class="{css}" style="width:{100*n/max(len(frame), 1):.3f}%"></i>'
                       for css, _, n in bands)
        legend = "".join(f'<span><i class="{css}"></i>{label} · {number(n)}</span>' for css, label, n in bands)
        st.markdown(f'<div class="progress-track">{bars}</div><div class="legend">{legend}</div>',
                    unsafe_allow_html=True)
    for col, label in zip(st.columns(3), ["Карточек", "Атрибутов", "Передано на проверку"]):
        col.metric(label, number(stats[label]))
    if not wait.empty:
        with st.container(border=True):
            st.subheader("Состав очереди")
            groups = {"reason": "Причина", "attribute": "Характеристика", "supplier": "Поставщик", "category": "Категория"}
            dim = st.selectbox("Сгруппировать по", groups.keys(), format_func=groups.get)
            values = wait[dim].replace(REASONS) if dim == "reason" else wait[dim]
            counts = values.value_counts()
            bars = "".join(
                f'<div class="break-row"><span>{escape(str(label))}</span><div class="bar">'
                f'<i style="width:{100*n/counts.max():.2f}%"></i></div><b>{number(n)}</b></div>'
                for label, n in counts.items())
            st.markdown(f'<div class="breakdown">{bars}</div>', unsafe_allow_html=True)
    if stats["Решений менеджера"]:
        with st.expander("Решения менеджера"):
            display_table(frame.decision.dropna().value_counts().rename("Количество").reset_index())
    st.subheader("Результаты обработки")
    view = frame[["sku", "attribute", "proposed", "initial_status", "reason", "evidence", "decision", "final_value"]]
    display_table(view)
    st.download_button("Скачать CSV", view.to_csv(index=False).encode("utf-8-sig"),
                       "catalog-results.csv", "text/csv", icon=":material/download:")


def queue_page(db, batch, wait):
    st.title("Очередь проверки")
    if wait.empty:
        st.success("Все атрибуты в выбранной загрузке и у выбранных поставщиков проверены.")
        return
    search, filters = st.columns([2, 1])
    query = search.text_input("Поиск по очереди", placeholder="Название товара, SKU или характеристика").strip()
    reasons = filters.multiselect("Причина проверки", sorted(wait.reason.unique()),
                                  format_func=lambda r: REASONS.get(r, r), placeholder="Все причины")
    if reasons:
        wait = wait[wait.reason.isin(reasons)]
    if query:
        wait = wait[wait[["sku", "title", "attribute"]].apply(
            lambda col: col.str.contains(query, case=False, regex=False, na=False)).any(axis=1)]
    if wait.empty:
        st.info("По этим условиям ничего не найдено. Измените запрос или выберите другую причину.")
        return
    choices = {r.id: f"{r.sku} · {r.attribute}" for r in wait.itertuples()}
    selected = st.selectbox(f"Атрибут для проверки · {number(len(choices))}", list(choices), format_func=choices.get)
    item = wait[wait.id == selected].iloc[0]
    with st.container(border=True):
        st.caption(f"{item.category}  /  SKU {item.sku}")
        st.subheader(item.title)
        st.write(f"{item.attribute.capitalize()} · {REASONS.get(item.reason, item.reason)}")
        st.caption("Цитата из карточки")
        st.text(item.evidence or "Подтверждающая цитата отсутствует.")
    card = db.execute("SELECT source,trace FROM cards WHERE batch=? AND sku=?", (batch, item.sku)).fetchone()
    with st.expander("Исходные данные и действия агентов"):
        st.json(json.loads(card["source"]))
        st.write(json.loads(card["trace"]))
    with st.form(f"review_{selected}"):
        value = st.text_input("Значение для каталога", item.proposed or "")
        actions = ["corrected"] + (["confirmed"] if item.proposed else []) + ["skipped"]
        decision = st.radio("Решение", actions, format_func={"confirmed": "Принять предложение",
                            "corrected": "Сохранить введённое", "skipped": "Оставить пустым"}.get, horizontal=True)
        if st.form_submit_button("Сохранить решение", type="primary"):
            try:
                if decision == "confirmed" and value != item.proposed:
                    raise ValueError("Чтобы записать изменённое значение, выберите «Сохранить введённое».")
                review(db, selected, decision, value)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def helper_page(frame, model):
    st.title("Помощник менеджера")
    st.caption("Отчёты по выбранной загрузке и поставщикам")
    with st.form("ask"):
        question = st.text_input("Вопрос о каталоге", placeholder="Какие характеристики чаще требуют проверки?")
        use_model = st.checkbox("Выбрать отчёт с помощью модели", disabled=not model.available)
        if st.form_submit_button("Получить ответ", type="primary") and question.strip():
            mode, title, result = answer(question, frame, model if use_model else None)
            st.subheader(title)
            st.caption(mode)
            if isinstance(result, dict):
                result = pd.DataFrame(result.items(), columns=["Показатель", "Значение"])
            display_table(result)


def main():
    st.set_page_config(page_title="Каталог техники", layout="wide", page_icon=":material/inventory_2:")
    st.markdown(f"<style>{(ROOT / 'catalog_ui.css').read_text(encoding='utf8')}</style>", unsafe_allow_html=True)
    model = ChatModel()
    with closing(connect(ROOT / "local/catalog.sqlite3")) as db:
        batches = db.execute("SELECT id,name,created FROM imports ORDER BY id DESC").fetchall()
        page = st.session_state.setdefault("page", "Обзор" if batches else "Импорт")
        with st.sidebar:
            st.markdown('<div class="workspace"><span class="workspace-mark" aria-hidden="true">▦</span>'
                        'Каталог техники</div>', unsafe_allow_html=True)
            for label, icon in PAGES.items():
                st.button(label, icon=f":material/{icon}:", type="primary" if page == label else "tertiary",
                          on_click=go, args=(label,), disabled=not batches and label != "Импорт",
                          use_container_width=True)
            if batches:
                st.divider()
                labels = {r["id"]: f'{r["name"]} · {r["created"]} UTC' for r in batches}
                if "next_batch" in st.session_state:
                    st.session_state.selected_batch = st.session_state.pop("next_batch")
                batch = st.selectbox("Текущая загрузка", list(labels), format_func=labels.get, key="selected_batch")
                frame = report(db, batch)
                suppliers = st.multiselect("Поставщики", sorted(frame.supplier.unique()), placeholder="Все поставщики",
                                           key=f"suppliers_{batch}")
                if suppliers:
                    frame = frame[frame.supplier.isin(suppliers)]
        if page == "Импорт" or not batches:
            import_page(db, model)
            return
        filename = next(r["name"] for r in batches if r["id"] == batch)
        st.markdown(f'<div class="crumb">Каталоги &nbsp; / &nbsp; {escape(filename)}</div>', unsafe_allow_html=True)
        if page == "Обзор":
            overview(frame, pending(frame), summary(frame))
        elif page == "Очередь проверки":
            queue_page(db, batch, pending(frame))
        else:
            helper_page(frame, model)


if __name__ == "__main__":
    main()
