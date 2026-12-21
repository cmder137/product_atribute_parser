"""Controlled synthetic catalog examples. None describe verified products."""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Attribute:
    category: str
    name: str
    labels: tuple[str, str, str]
    # Each entry contains two equivalent surface forms and an explicit canonical value.
    values: tuple[tuple[str, str, str], ...]
    distractors: tuple[str, ...]


def memory(*sizes):
    return tuple((f"{n}GB", f"{n} ГБ", f"{n} ГБ") for n in sizes)


def screen(*sizes):
    return tuple((f'{s}"', f'{str(s).replace(".", ",")} дюйма', f'{s}"') for s in sizes)


PHONE = "Смартфоны"
LAPTOP = "Ноутбуки"
COLORS = (("Black", "чёрный", "черный"), ("White", "белый", "белый"),
          ("Blue", "синий", "синий"), ("Gray", "серый", "серый"),
          ("Green", "зелёный", "зеленый"), ("Red", "красный", "красный"))
RAM = ("ОЗУ", "Установленная оперативная память", "Объём RAM")
SPECS = (
    Attribute(PHONE, "оперативная память", RAM, memory(4, 6, 8, 12, 16),
              ("Встроенная память 256 ГБ.", "Виртуальное расширение ОЗУ до 16 ГБ.",
               "Подарочная карта памяти 32 ГБ.", "У старой версии 8 ГБ ОЗУ.")),
    Attribute(PHONE, "встроенная память", ("ПЗУ", "Внутреннее хранилище", "Встроенная память"),
              memory(64, 128, 256, 512) + (("1TB", "1 ТБ", "1 ТБ"),),
              ("Поддерживает microSD до 1 ТБ.", "ОЗУ 12 ГБ.", "Облачное хранилище 100 ГБ на год.",
               "В коробке флешка 64 ГБ.")),
    Attribute(PHONE, "емкость аккумулятора", ("Батарея телефона", "Ёмкость аккумулятора", "Встроенный аккумулятор"),
              tuple((f"{n}mAh", f"{n} мАч", f"{n} мАч") for n in (4000, 4500, 4800, 5000, 6000)),
              ("Внешний аккумулятор 10000 мАч покупается отдельно.", "Зарядка мощностью 67 Вт.",
               "Новый аккумулятор на 5000 мАч можно купить отдельно.", "В комплекте пауэрбанк 20000 мАч.")),
    Attribute(PHONE, "диагональ экрана", ("Экран смартфона", "Диагональ дисплея", "Диагональ экрана"),
              screen(5.8, 6.1, 6.3, 6.5, 6.7, 6.8),
              ("В комплекте защитное стекло 6,5 дюйма.", "Сравнение с планшетом 10 дюймов.",
               "Экран внешнего монитора 24 дюйма.", "Чехол для версии с экраном 6.1 дюйма.")),
    Attribute(LAPTOP, "оперативная память", RAM, memory(4, 8, 16, 24, 32, 64),
              ("Максимально поддерживает 64 ГБ ОЗУ.", "Видеопамять 8 ГБ.",
               "Модуль 16 ГБ для модернизации продаётся отдельно.", "Объём SSD 512 ГБ.")),
    Attribute(LAPTOP, "накопитель", ("SSD", "Установленный накопитель", "Объём внутреннего накопителя"),
              memory(128, 256, 512) + (("1TB", "1 ТБ", "1 ТБ"), ("2TB", "2 ТБ", "2 ТБ")),
              ("Возможна установка SSD до 2 ТБ.", "В подарок внешний диск на 1 ТБ.",
               "ОЗУ 32 ГБ.", "Дополнительный SSD 512 ГБ продаётся отдельно.")),
    Attribute(LAPTOP, "диагональ экрана", ("Экран ноутбука", "Диагональ дисплея", "Диагональ экрана"),
              screen(13.3, 14, 15.6, 16, 17.3),
              ("Можно подключить монитор 27 дюймов.", "Сумка предназначена для устройств 15,6 дюйма.",
               "Сравнение с экраном другой модели 14 дюймов.", "В комплекте внешний монитор 24 дюйма.")),
    Attribute(PHONE, "цвет", ("Цвет телефона", "Цвет корпуса", "Окраска смартфона"), COLORS,
              ("Чехол красный.", "Белая коробка и черный кабель.",
               "Доступны накладки синего цвета.", "На фото аксессуар зеленого цвета.")),
    Attribute(LAPTOP, "цвет", ("Цвет ноутбука", "Цвет внешнего корпуса", "Окраска корпуса"), COLORS,
              ("Серая сумка.", "В комплекте черная мышь.", "Белая упаковка.",
               "Подсветка клавиатуры синего цвета.")),
    Attribute(LAPTOP, "процессор", ("CPU", "Установленный процессор", "Модель процессора"),
              tuple((s, s, s) for s in ("Intel Core i5-1235U", "Intel Core i7-1255U",
                    "AMD Ryzen 5 5500U", "AMD Ryzen 7 5700U", "Intel Core i3-1215U")),
              ("Совместимость с аксессуарами для Intel Core i7.", "Видеокарта NVIDIA GeForce RTX 4060.",
               "Предыдущая версия использовала AMD Ryzen 5 5500U.", "Тест сравнения с Intel Core i5-1235U.")),
    Attribute(PHONE, "модель", ("Модель телефона", "Модель устройства", "Точное название модели"),
              tuple((s, s, s) for s in ("Nova R2", "Pulse M4", "Wave X1", "Orbit N3", "Spark V5")),
              ("Чехол подходит модели Wave X1.", "На фотографии зарядная станция Nova R2.",
               "Сравнивается с Pulse M4.", "В комплекте аксессуар Orbit N3.")),
    Attribute(LAPTOP, "модель", ("Модель ноутбука", "Модель устройства", "Точное название модели"),
              tuple((s, s, s) for s in ("Note A14", "Book T15", "Lite G3", "Work V16", "Flex R13")),
              ("Сумка подходит для Book T15.", "Предыдущая модель Note A14 снята с продажи.",
               "На фотографии док-станция Lite G3.", "Обзор сравнивает устройство с Work V16.")),
)
BRANDS = {
    PHONE: ("Samsung", "Xiaomi", "Apple", "Tecno", "OPPO", "Infinix", "POCO", "Google"),
    LAPTOP: ("Acer", "ASUS", "HP", "Apple", "Digma", "Irbis", "Thunderobot", "Maibenben"),
}


def authored_row(sku, brand, category, attribute, title, description, seller,
                 status, value, evidence, scenario, origin="synthetic_train"):
    return {"sku": sku, "brand": brand, "origin": origin, "scenario": scenario,
            "input": {"category": category, "title": title, "description": description,
                      "seller_attributes": seller, "attribute": attribute},
            "target": {"status": status, "value": value,
                       "evidence": [{"field": field, "quote": quote} for field, quote in evidence]}}


def generate():
    rng = Random(2026)
    rows = []
    for spec in SPECS:
        noun = "Смартфон" if spec.category == PHONE else "Ноутбук"
        for variant in range(12):
            raw, equivalent, canonical = spec.values[variant % len(spec.values)]
            other, _, _ = spec.values[(variant + 1) % len(spec.values)]
            offset = variant % len(spec.labels)
            a, b, c = spec.labels[offset:] + spec.labels[:offset]
            first, second, third = f"{a}: {raw}", f"{b}: {other}", f"{c}: {equivalent}"
            distractor = spec.distractors[variant % len(spec.distractors)]
            empty = ("", f"{a}: —", f"{b}: не заполнено", f"{c}: уточняется")[variant % 4]
            missing_text = (f"Сведения по полю «{c}» отсутствуют.", "Комплект поставки стандартный.",
                            f"Значение характеристики «{c}» уточняйте у продавца.",
                            "В описании приведены условия доставки и гарантии.")[variant % 4]
            options = (f"{a}: на выбор {raw} или {other}. Конкретную комплектацию уточняйте при заказе.",
                       f"Товар представлен в двух конфигурациях ({a}: {raw} / {other}); "
                       "артикул конкретного варианта ещё не выбран.",
                       f"Для этой линейки предлагаются варианты: {first} либо {second}. "
                       "Какой поставляется, неизвестно.")[variant % 3]
            # A neutral item code varies independently of the target status.
            for scenario, status, title_suffix, desc, seller, evidence in (
                ("accessory_or_other_attribute", "found", "", f"{distractor} {first}.", "",
                 [("description", first)]),
                ("equivalent_notations", "found", f", {first}", "Комплектация стандартная.", third,
                 [("seller_attributes", third)]),
                ("negated_other_value", "found", "", f"{a}: не {other}, а {raw}.", "",
                 [("description", f"{a}: не {other}, а {raw}")]),
                ("seller_only", "found", "", "Гарантия продавца, доставка со склада.", third,
                 [("seller_attributes", third)]),
                ("unfilled_field", "missing", "", missing_text, empty, []),
                ("other_object_only", "missing", "", distractor, "", []),
                ("unselected_variants", "missing", "", options, "", []),
                ("unlabeled_or_unavailable", "missing", "", f"{distractor} Значение поля уточняется.",
                 f"{b}: нет данных", []),
                ("title_description_conflict", "conflict", f", {first}", f"{second}.", "",
                 [("title", first), ("description", second)]),
                ("description_seller_conflict", "conflict", "", f"В данной комплектации {first}.", second,
                 [("description", first), ("seller_attributes", second)]),
                ("title_seller_conflict", "conflict", f", {first}", "Готов к отправке.", second,
                 [("title", first), ("seller_attributes", second)]),
                ("within_description_conflict", "conflict", "", f"Характеристики: {first}. "
                 f"Паспорт этого экземпляра: {second}.", "",
                 [("description", first), ("description", second)]),
            ):
                brand = rng.choice(BRANDS[spec.category])
                sku = f"synthetic-{len(rows) + 1:04d}"
                code = rng.randrange(100000, 999999)
                title = rng.choice((f"{noun} {brand}, код предложения T{code}",
                                    f"{noun} {brand} (артикул продавца T{code})",
                                    f"{brand}, {noun.lower()}, позиция каталога T{code}")) + title_suffix
                rows.append(authored_row(sku, brand, spec.category, spec.name, title, desc, seller,
                                         status, canonical if status == "found" else None, evidence, scenario))
    return rows
