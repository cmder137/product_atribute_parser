"""LLM-слой гибридного пайплайна. Вызывается ТОЛЬКО для обязательных атрибутов,
которые правила не нашли или нашли с уверенностью ниже LLM_TRIGGER_CONF.
Всё, что вернула модель, проходит жёсткую проверку; не прошедшее — выбрасывается.

Параметры — attrx.config.LLM_CONFIG, полное описание — docs/llm_integration.md:
    шлюз        OpenAI-совместимый: OPENAI_BASE_URL + OPENAI_API_KEY (на VM заданы в /opt/hackathon/ai.env)
    модель      ai-sage/GigaChat3-10B-A1.8B (12,20 ₽ / 1 млн токенов на вход и выход)
    temperature 0, max_tokens 300, timeout 25 c, 2 повтора на 429/5xx/сеть, без stream
    вывод       JSON {"items":[{"attribute","raw_value","source_span"}]}
    кэш         cache/llm_cache.jsonl (построчная дозапись; повторный запрос бесплатен)
    бюджет      LLM_BUDGET_RUB (по умолчанию 30 ₽ из 300 ₽/день) и LLM_MAX_CALLS
    fallback    нет ключа / квота / 401-403 / 5 ошибок подряд -> LLM отключается, работают правила
    выключатель HACKATHON_LLM_DISABLE=1

Anti-hallucination (почему LLM нельзя верить на слово):
    1. attribute должен быть среди запрошенных, иначе значение отбрасывается;
    2. source_span обязан быть дословной подстрокой текста карточки;
    3. raw_value обязан опираться на source_span (подстрока или те же числа);
    4. «уверенность» модели не используем — самооценки LLM не откалиброваны.
       Уверенность задаёт пайплайн: 0.75 (manual) или 0.85 (auto), если значение
       подтверждено справочником/парсером единиц (см. attrx.extract).
Отброшенные ответы считаются в stats()["rejected_unsupported"] — это
Unsupported Value Rate для защиты.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request

from .config import LLM_CONFIG, LLM_PRICES_RUB, MAX_VALUE_LEN, PROMPT_VERSION, SCHEMA_VERSION, norm_attr_name
from .normalize import fold
from .validate import fold_ws

log = logging.getLogger(__name__)
DISABLE_ENV = "HACKATHON_LLM_DISABLE"

SYSTEM_PROMPT = ("Ты извлекаешь характеристики товара из текста карточки маркетплейса. "
                 "Отвечай только JSON без пояснений и без markdown.")
USER_PROMPT = """Категория: {category}
Найди в тексте атрибуты: {attrs}
{allowed}Правила:
1. Бери значение, только если оно явно написано в тексте. Не угадывай, не вычисляй, не переводи.
2. source_span — ДОСЛОВНЫЙ фрагмент текста (до 80 символов), где написано значение.
3. raw_value — значение так, как оно написано в source_span.
4. Если атрибута в тексте нет — не включай его.
Формат ответа: {{"items":[{{"attribute":"...","raw_value":"...","source_span":"..."}}]}}

Текст карточки:
\"\"\"
{text}
\"\"\""""


def _http_post(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:      # noqa: S310 (шлюз хакатона)
        return json.loads(resp.read().decode("utf-8"))


def _compact(s) -> str:
    return re.sub(r"[^a-zа-я0-9]+", "", str(s).lower().replace("ё", "е"))


def _numbers(s) -> list[str]:
    return [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", str(s).replace(" ", "").replace(" ", ""))]


def supported(raw_value: str, span: str) -> bool:
    """raw_value опирается на span: подстрока (после свёртки) или те же числа."""
    cr, cs = _compact(raw_value), _compact(span)
    if not cr or not cs:
        return False
    if cr in cs:
        return True
    nums = _numbers(raw_value)
    return bool(nums) and all(n in _numbers(span) for n in nums)


def parse_items(content: str) -> list[dict]:
    """items из ответа модели, терпимо к ```json-обёрткам и тексту вокруг JSON."""
    if not content:
        return []
    s = content.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I)
    candidates = [s]
    if "{" in s and "}" in s:
        candidates.append(s[s.find("{"):s.rfind("}") + 1])
    if "[" in s and "]" in s:
        candidates.append(s[s.find("["):s.rfind("]") + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            obj = obj.get("items", obj.get("attributes", []))
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    return []


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 cache_path: str | None = "default", budget_rub: float | None = None,
                 max_calls: int | None = None, timeout: float | None = None, retries: int | None = None,
                 max_consecutive_errors: int | None = None, transport=None, sleep=time.sleep):
        cfg = LLM_CONFIG
        self.model = model or cfg["model"]
        self.base_url = (base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.budget_rub = float(cfg["budget_rub"] if budget_rub is None else budget_rub)
        self.max_calls = int(cfg["max_calls"] if max_calls is None else max_calls)
        self.timeout = float(cfg["timeout_seconds"] if timeout is None else timeout)
        self.retries = int(cfg["retry_attempts"] if retries is None else retries)
        self.max_consecutive_errors = int(cfg["max_consecutive_errors"] if max_consecutive_errors is None
                                          else max_consecutive_errors)
        self._transport = transport or _http_post
        self._sleep = sleep
        self._lock = threading.Lock()
        self.disabled_reason: str | None = None
        self._consecutive_errors = 0
        self._s = dict(calls=0, cache_hits=0, errors=0, tokens_in=0, tokens_out=0, spent_rub=0.0,
                       items_returned=0, items_verified=0, rejected_unsupported=0,
                       rejected_unrequested=0, skipped_budget=0)
        self._cache: dict[str, list[dict]] = {}
        self._cache_path = cfg["cache_path"] if cache_path == "default" else cache_path
        self._load_cache()
        if os.getenv(DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
            self.disabled_reason = f"отключено переменной {DISABLE_ENV}"
        elif not (self.base_url and self.api_key):
            self.disabled_reason = "нет OPENAI_BASE_URL/OPENAI_API_KEY"

    # ---------- состояние ----------
    @property
    def method_name(self) -> str:
        return "llm:" + self.model.split("/")[-1]

    @property
    def available(self) -> bool:
        return self.disabled_reason is None

    def stats(self) -> dict:
        d = dict(self._s)
        d.update(model=self.model, spent_rub=round(d["spent_rub"], 4), disabled_reason=self.disabled_reason,
                 cache_entries=len(self._cache), prompt_version=PROMPT_VERSION)
        returned = d["items_returned"] or 0
        d["unsupported_value_rate"] = round(d["rejected_unsupported"] / returned, 4) if returned else 0.0
        return d

    def _disable(self, reason: str) -> None:
        if self.disabled_reason is None:
            self.disabled_reason = reason
            log.warning("LLM отключён, дальше только правила: %s", reason)

    # ---------- кэш ----------
    def _load_cache(self) -> None:
        if not self._cache_path or not os.path.exists(self._cache_path):
            return
        try:
            with open(self._cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self._cache[rec["k"]] = rec["items"]
                    except (ValueError, KeyError):
                        continue            # оборванная строка не ломает остальной кэш
        except OSError as e:
            log.warning("Кэш LLM не прочитан: %s", e)

    def _cache_put(self, key: str, items: list[dict]) -> None:
        self._cache[key] = items
        if not self._cache_path:
            return
        try:
            os.makedirs(os.path.dirname(self._cache_path) or ".", exist_ok=True)
            with open(self._cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "model": self.model, "items": items}, ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning("Кэш LLM не записан: %s", e)

    def cache_key(self, text: str, category: str, attrs: list[str]) -> str:
        raw = f"{self.model}|{PROMPT_VERSION}|{SCHEMA_VERSION}|{category}|{','.join(sorted(attrs))}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ---------- вызов ----------
    def _cost(self, t_in: int, t_out: int) -> float:
        p_in, p_out = LLM_PRICES_RUB.get(self.model, (100.0, 300.0))   # неизвестная модель — считаем дорого
        return (t_in * p_in + t_out * p_out) / 1_000_000

    def _call(self, prompt: str) -> tuple[str, int, int]:
        max_tokens = int(LLM_CONFIG["max_tokens"])
        if "reasoning" in self.model.lower():
            max_tokens = max(max_tokens, 1500)      # рассуждающей модели нужен запас на reasoning
        payload = {"model": self.model, "temperature": LLM_CONFIG["temperature"], "top_p": LLM_CONFIG["top_p"],
                   "max_tokens": max_tokens,
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}
        if LLM_CONFIG.get("response_format") == "json_object":
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                data = self._transport(url, headers, payload, self.timeout)
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                t_in = int(usage.get("prompt_tokens") or len(prompt) // 3)
                t_out = int(usage.get("completion_tokens") or len(content) // 3)
                return content, t_in, t_out
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (401, 402, 403):
                    self._disable(f"HTTP {e.code}: ключ или квота шлюза")
                    break
                if e.code not in (408, 429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError, KeyError,
                    IndexError, TypeError) as e:
                last = e
            if attempt < self.retries:
                self._sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM недоступен: {last!r}")

    def extract(self, text: str, category: str, attrs: list[str], allowed: dict | None = None) -> list[dict]:
        """attrs — канонические имена запрошенных атрибутов. Возвращает ТОЛЬКО проверенные значения:
        [{"attribute", "raw_value", "source_span"}]. При любой проблеме — []."""
        attrs = [a for a in dict.fromkeys(norm_attr_name(a) for a in attrs) if a]
        if not attrs or not text or not self.available:
            return []
        text = text[: int(LLM_CONFIG["max_text_chars"])]
        key = self.cache_key(text, category or "", attrs)
        with self._lock:
            if key in self._cache:
                self._s["cache_hits"] += 1
                return [dict(x) for x in self._cache[key]]
            if self._s["calls"] >= self.max_calls:
                self._s["skipped_budget"] += 1
                self._disable(f"достигнут лимит вызовов LLM_MAX_CALLS={self.max_calls}")
                return []
            if self._s["spent_rub"] >= self.budget_rub:
                self._s["skipped_budget"] += 1
                self._disable(f"исчерпан бюджет LLM_BUDGET_RUB={self.budget_rub}")
                return []
        allowed_txt = ""
        if allowed:
            lines = [f"- {a}: {', '.join(map(str, v[:30]))}" for a, v in allowed.items() if v]
            if lines:
                allowed_txt = ("Допустимые значения (если значение есть в тексте, запиши его из этого списка):\n"
                               + "\n".join(lines) + "\n")
        prompt = USER_PROMPT.format(category=category or "не указана", attrs=", ".join(attrs),
                                    allowed=allowed_txt, text=text)
        try:
            content, t_in, t_out = self._call(prompt)
        except RuntimeError as e:
            with self._lock:
                self._s["errors"] += 1
                self._consecutive_errors += 1
                if self._consecutive_errors >= self.max_consecutive_errors:
                    self._disable(f"{self._consecutive_errors} ошибок подряд")
            log.warning("%s", e)
            return []
        with self._lock:
            self._consecutive_errors = 0
            self._s["calls"] += 1
            self._s["tokens_in"] += t_in
            self._s["tokens_out"] += t_out
            self._s["spent_rub"] += self._cost(t_in, t_out)
            verified = self.verify(parse_items(content), text, attrs)
            self._cache_put(key, verified)
        return [dict(x) for x in verified]

    # ---------- anti-hallucination ----------
    def verify(self, items: list[dict], text: str, attrs: list[str]) -> list[dict]:
        wanted = set(attrs)
        folded_text = fold_ws(text)
        out, seen = [], set()
        for it in items:
            self._s["items_returned"] += 1
            attr = norm_attr_name(it.get("attribute", ""))
            raw, span = it.get("raw_value"), it.get("source_span")
            if attr not in wanted:
                self._s["rejected_unrequested"] += 1
                continue
            if not isinstance(raw, (str, int, float)) or not isinstance(span, str):
                self._s["rejected_unsupported"] += 1
                continue
            raw, span = str(raw).strip(), span.strip().strip('"«»')
            ok = (raw and span and len(raw) <= MAX_VALUE_LEN and len(fold(span)) >= 2
                  and fold_ws(span) in folded_text and supported(raw, span))
            if not ok:
                self._s["rejected_unsupported"] += 1
                continue
            if attr in seen:
                continue
            seen.add(attr)
            self._s["items_verified"] += 1
            out.append({"attribute": attr, "raw_value": raw, "source_span": span})
        return out


_DEFAULT: LLMClient | None = None


def get_llm() -> LLMClient:
    """Общий клиент процесса (run.py, demo.py, llm_layer.py используют один и тот же)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LLMClient()
    return _DEFAULT


def set_llm(client: LLMClient | None) -> None:
    global _DEFAULT
    _DEFAULT = client


def ping() -> int:
    """python -m attrx.llm : проверка ключа/шлюза одним коротким запросом (~0,01 ₽)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cli = LLMClient(cache_path=None)
    print(f"model={cli.model} base_url={cli.base_url or '-'} key_set={bool(cli.api_key)}")
    if not cli.available:
        print("LLM недоступен:", cli.disabled_reason)
        return 2
    sample = "Смартфон Samsung Galaxy S24 Ultra 12GB/256GB, аккумулятор 5000 мАч, цвет: Titanium Gray"
    res = cli.extract(sample, "Смартфоны", ["емкость аккумулятора", "цвет"])
    print("items:", json.dumps(res, ensure_ascii=False))
    print("stats:", json.dumps(cli.stats(), ensure_ascii=False))
    return 0 if cli.stats()["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(ping())
