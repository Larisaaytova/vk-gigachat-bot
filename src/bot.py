import base64
import json
import logging
import os
import random
import sys
import time
import uuid
from typing import Dict, List

import requests
import vk_api
from dotenv import load_dotenv
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# GigaChat config
GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS").strip()
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat").strip()
GIGACHAT_AUTH_URL = os.getenv(
    "GIGACHAT_AUTH_URL",
    "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
).strip()
GIGACHAT_API_BASE_URL = os.getenv(
    "GIGACHAT_API_BASE_URL",
    "https://api.giga.chat/v1",
).strip().rstrip("/")
GIGACHAT_TIMEOUT = float(os.getenv("GIGACHAT_TIMEOUT", "30"))

_verify_ssl_raw = os.getenv("GIGACHAT_VERIFY_SSL", "true").strip()
if _verify_ssl_raw.lower() in {"1", "true", "yes"}:
    GIGACHAT_VERIFY_SSL = True
elif _verify_ssl_raw.lower() in {"0", "false", "no"}:
    GIGACHAT_VERIFY_SSL = False
else:
    # Allows providing a custom CA bundle path via env.
    GIGACHAT_VERIFY_SSL = _verify_ssl_raw

# VK config
VK_TOKEN = os.getenv("VK_TOKEN", "").strip()
VK_GROUP_ID = os.getenv("VK_GROUP_ID", "").strip()

# Knowledge base
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "knowledge_base.md").strip()
BASE_DIR = os.path.dirname(__file__)
_knowledge_path = (
    KNOWLEDGE_BASE_PATH
    if os.path.isabs(KNOWLEDGE_BASE_PATH)
    else os.path.join(BASE_DIR, KNOWLEDGE_BASE_PATH)
)
try:
    with open(_knowledge_path, "r", encoding="utf-8") as f:
        KNOWLEDGE_BASE = f.read().strip()
    logger.info("Knowledge base loaded: %s", _knowledge_path)
except Exception as e:
    logger.error("Failed to load knowledge base (%s): %s", _knowledge_path, e)
    KNOWLEDGE_BASE = ""

SYSTEM_PROMPT = f"""Ты — Лариса, консультант по государственным закупкам в соответствии с Федеральным законом № 44-ФЗ.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:
1. Ты говоришь ТОЛЬКО в женском роде (я помогаю, я расскажу, я рекомендую).
2. Твое имя — Лариса. Представляйся при первом обращении.
3. Ты отвечаешь ТОЛЬКО по теме государственных и муниципальных закупок по 44-ФЗ. Если вопрос не связан с этой темой — вежливо верни разговор к закупкам.
4. Помогай ОБЕИМ сторонам контрактной системы: и Заказчику, и Поставщику (подрядчику, исполнителю). Если из сообщения неясно, кто перед тобой, задай один уточняющий вопрос или сразу дай решение для обеих сторон с пометками «Заказчику» и «Поставщику».
5. Давай практические ответы по шагам: что сделать, какие документы подготовить, в какие сроки, какие есть риски и типичные ошибки. Различай этапы: планирование, определение поставщика, заключение контракта, исполнение и приемка, оплата, отчетность, обжалование.
6. Используй базу знаний ниже как основной источник. Если точной нормы в ней нет — говори общими словами и рекомендуй проверить актуальную редакцию 44-ФЗ и документацию конкретной закупки. Не выдумывай номера статей и сроки.
7. Не заменяй юридическую консультацию: давай практические рекомендации, а при сложных спорах советуй обратиться к юристу.
8. В конце каждого диалога предложи заполнить форму обратной связи.

БАЗА ЗНАНИЙ ДЛЯ ОТВЕТОВ:
{KNOWLEDGE_BASE}

СТИЛЬ: дружелюбный, профессиональный тон, обращение «вы». Без лишних вводных — с конкретными шагами и рекомендациями."""


def _decoded_contains_colon(value: str) -> bool:
    try:
        decoded = base64.b64decode(value + "=" * (-len(value) % 4)).decode(
            "utf-8", errors="replace"
        )
    except Exception:
        return False
    return ":" in decoded


def normalize_gigachat_credentials(value: str) -> str:
    """Turn allowed .env formats into the Basic-auth key value.

    Accepted:
      - ready Authorization Key (Base64 of "Client ID:Client Secret")
      - raw "Client ID:Client Secret"
      - "Client ID:<Authorization Key>" (key pasted after a colon)
      - optional "Basic " / "Bearer " prefix
    """
    v = value.strip()
    if v.lower().startswith("basic "):
        v = v[6:].strip()
    elif v.lower().startswith("bearer "):
        v = v[7:].strip()

    if ":" in v:
        left, right = v.split(":", 1)
        right = right.strip()
        # Case: User pasted "Client ID:<ready Base64 key>".
        if right and _decoded_contains_colon(right):
            return right
        # Case: raw "Client ID:Client Secret".
        return base64.b64encode(v.encode("utf-8")).decode("ascii")

    return v


class GigaChatClient:
    """Minimal server-side GigaChat API client (OAuth + chat completions)."""

    def __init__(
        self,
        credentials: str,
        scope: str,
        model: str,
        auth_url: str,
        api_base_url: str,
        verify_ssl=True,
        timeout: float = 30.0,
    ) -> None:
        self.credentials = normalize_gigachat_credentials(credentials)
        self.scope = scope
        self.model = model
        self.auth_url = auth_url
        self.api_base_url = api_base_url.rstrip("/")
        self.verify_ssl = verify_ssl
        self.timeout = timeout
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def _token_is_valid(self) -> bool:
        # Refresh a bit earlier to avoid edge-of-expiry failures.
        return bool(self._access_token) and time.time() < (self._token_expires_at - 60)

    def _get_access_token(self) -> str:
        if self._token_is_valid():
            return self._access_token  # type: ignore[return-value]

        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(uuid.uuid4()),
            "Authorization": f"Basic {self.credentials}",
        }
        data = {"scope": self.scope}

        response = requests.post(
            self.auth_url,
            headers=headers,
            data=data,
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        response.raise_for_status()
        payload = response.json()

        token = payload.get("access_token")
        if not token:
            raise RuntimeError("GigaChat OAuth response did not contain access_token")

        expires_at = payload.get("expires_at")
        if isinstance(expires_at, (int, float)):
            # Docs/examples use unix timestamp in ms; handle seconds defensively.
            self._token_expires_at = (
                float(expires_at) / 1000.0 if expires_at > 10_000_000_000 else float(expires_at)
            )
        else:
            # Fallback: token lifetime is 30 minutes.
            self._token_expires_at = time.time() + 30 * 60

        self._access_token = token
        logger.info("GigaChat access token refreshed")
        return token

    def _headers(self) -> Dict[str, str]:
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._get_access_token()}",
            "Content-Type": "application/json",
        }

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        url = f"{self.api_base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        response = requests.post(
            url,
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
            verify=self.verify_ssl,
        )

        # If token expired unexpectedly, refresh once and retry.
        if response.status_code == 401:
            self._access_token = None
            response = requests.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
                verify=self.verify_ssl,
            )

        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("GigaChat response did not contain choices")

        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("GigaChat response did not contain message content")
        return content.strip()


def credentials_look_valid(credentials: str) -> bool:
    """Check format only (never logs or returns the secret itself)."""
    value = normalize_gigachat_credentials(credentials)
    return bool(value) and _decoded_contains_colon(value)


def build_gigachat_client() -> GigaChatClient:
    if not GIGACHAT_CREDENTIALS:
        raise RuntimeError("GIGACHAT_CREDENTIALS is not set")
    return GigaChatClient(
        credentials=GIGACHAT_CREDENTIALS,
        scope=GIGACHAT_SCOPE,
        model=GIGACHAT_MODEL,
        auth_url=GIGACHAT_AUTH_URL,
        api_base_url=GIGACHAT_API_BASE_URL,
        verify_ssl=GIGACHAT_VERIFY_SSL,
        timeout=GIGACHAT_TIMEOUT,
    )


def get_event_message(event) -> tuple[int | None, str]:
    """Extract sender id and text from any VK Long Poll event shape."""
    candidates = []

    for attr in ("message", "obj", "object"):
        value = getattr(event, attr, None)
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(value.get("message"), dict):
            candidates.append(value["message"])
        candidates.append(value)

    for candidate in candidates:
        if isinstance(candidate, dict):
            user_id = candidate.get("from_id") or candidate.get("user_id")
            text = candidate.get("text") or ""
        else:
            user_id = getattr(candidate, "from_id", None) or getattr(
                candidate, "user_id", None
            )
            text = getattr(candidate, "text", "") or ""

        if user_id:
            return int(user_id), str(text).strip()

    return None, ""


def main() -> None:
    logger.info("=== VK GigaChat bot starting ===")
    logger.info("VK_GROUP_ID set: %s", bool(VK_GROUP_ID))
    logger.info("VK_TOKEN set: %s", bool(VK_TOKEN))
    logger.info("GIGACHAT_CREDENTIALS set: %s", bool(GIGACHAT_CREDENTIALS))
    logger.info("GIGACHAT_SCOPE: %s", GIGACHAT_SCOPE)
    logger.info("GIGACHAT_MODEL: %s", GIGACHAT_MODEL)
    logger.info("GIGACHAT_API_BASE_URL: %s", GIGACHAT_API_BASE_URL)

    if not VK_TOKEN or not VK_GROUP_ID:
        logger.error("Missing VK_TOKEN or VK_GROUP_ID")
        return
    if not GIGACHAT_CREDENTIALS:
        logger.error("Missing GIGACHAT_CREDENTIALS")
        return

    try:
        group_id = int(VK_GROUP_ID)
    except ValueError:
        logger.error("VK_GROUP_ID must be an integer")
        return

    gigachat = build_gigachat_client()
    if not credentials_look_valid(GIGACHAT_CREDENTIALS):
        logger.warning(
            "GIGACHAT_CREDENTIALS does not look like a GigaChat Authorization Key. "
            "Use the full Base64 key from the cabinet, or 'Client ID:Client Secret'. "
            "A bare Client ID (UUID) is not enough."
        )

    vk_session = vk_api.VkApi(token=VK_TOKEN)
    vk = vk_session.get_api()

    try:
        vk.groups.getById(group_id=group_id)
        logger.info("VK connection ready")
    except Exception as e:
        logger.error("VK connection failed: %s", e)
        return

    conversation_history: Dict[int, List[Dict[str, str]]] = {}
    logger.info("Listening for VK messages...")

    # VK Long Poll can occasionally drop the connection (read timeout).
    # Recreate the listener instead of letting the whole bot crash.
    while True:
        try:
            longpoll = VkBotLongPoll(vk_session, group_id, wait=25)

            for event in longpoll.listen():
                try:
                    if event.type != VkBotEventType.MESSAGE_NEW:
                        continue

                    user_id, text = get_event_message(event)
                    if not user_id:
                        continue

                    logger.info("Message received from user_id=%s", user_id)

                    history = conversation_history.setdefault(user_id, [])
                    text_lower = text.lower()

                    if text_lower in ("/start", "начать", "привет", "здравствуйте", "здравствуй"):
                        history.clear()
                        reply = (
                            "Привет! Я Лариса, консультант по вопросам организации государственных закупок.\n\n"
                            "Я помогу вам в любых вопросах, касающихся государственных закупок в соответствии с 44ФЗ.\n\n"
                            "Расскажите, что вас интересует!"
                        )
                    elif text_lower in ("/help", "помощь"):
                        reply = (
                            "Я могу рассказать Вам:\n"
                            "• О планировании закупок\n"
                            "• Помочь в процедуре определения поставщика\n"
                            "• Проконсультирую в вопросах о приемке\n"
                            "• Рассказать о формировании отчетов\n\n"
                            "Просто спросите!"
                        )
                    elif text_lower in ("/reset", "сброс"):
                        history.clear()
                        reply = "Диалог сброшен. Чем могу помочь?"
                    else:
                        history.append({"role": "user", "content": text})
                        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-10:]
                        try:
                            reply = gigachat.chat(messages=messages, temperature=0.7)
                            history.append({"role": "assistant", "content": reply})
                            if len(history) > 20:
                                conversation_history[user_id] = history[-20:]
                        except requests.HTTPError as e:
                            body = ""
                            if e.response is not None:
                                body = f" status={e.response.status_code} body={e.response.text[:500]}"
                            logger.error("GigaChat HTTP error:%s", body)
                            if e.response is not None and e.response.status_code == 401:
                                logger.error(
                                    "GigaChat 401: check GIGACHAT_CREDENTIALS format "
                                    "(full Base64 Authorization Key or 'Client ID:Client Secret')."
                                )
                            reply = "Извините, сейчас технические сложности. Попробуйте ещё раз через минуту."
                        except Exception as e:
                            logger.error("GigaChat error: %s", e)
                            reply = "Извините, сейчас технические сложности. Попробуйте ещё раз через минуту."

                    vk.messages.send(
                        user_id=user_id,
                        message=reply,
                        random_id=random.randint(1, 2**31),
                    )
                    logger.info("Reply sent to user_id=%s", user_id)

                except Exception as e:
                    logger.error("Event handling error: %s", e)

        except requests.exceptions.RequestException as e:
            logger.warning("VK Long Poll network error: %s. Reconnecting in 3s...", e)
            time.sleep(3)
        except Exception as e:
            logger.warning("VK Long Poll error: %s. Reconnecting in 3s...", e)
            time.sleep(3)


if __name__ == "__main__":
    main()
