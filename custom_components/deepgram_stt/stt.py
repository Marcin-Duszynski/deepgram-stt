"""Deepgram Speech-to-Text platform."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import contextlib
import importlib
import logging
import ssl
import time
from typing import Any

from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType
from deepgram.environment import DeepgramClientEnvironment

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.util import ssl as ssl_util

from .const import (
    CONF_API_KEY,
    CONF_ENDPOINT,
    CONF_KEYTERM,
    CONF_LANGUAGE,
    CONF_LANGUAGE_HINT,
    CONF_MODEL,
    CONF_REPLACE,
    DEFAULT_ENCODING,
    DEFAULT_ENDPOINT,
    DEFAULT_KEYTERM,
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_HINT,
    DEFAULT_MODEL,
    DEFAULT_REPLACE,
    DEFAULT_SAMPLE_RATE,
    ENDPOINT_EU,
    TRANSCRIPT_TIMEOUT,
)

_LOGGER = logging.getLogger(__name__)
_SSL_PATCHED_ATTR = "_ha_ssl_wrapped"


def parse_comma_list(value: str | Sequence[str] | None) -> list[str]:
    """Parse a comma-separated string or sequence into a list of stripped items."""
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def parse_language_hints(value: str | Sequence[str] | None) -> list[str]:
    """Parse language hints from a comma-separated string or sequence of strings."""
    return parse_comma_list(value)


def build_deepgram_environment(endpoint: str | None) -> DeepgramClientEnvironment:
    """Build DeepgramClientEnvironment for global or EU regional endpoint."""
    if endpoint == ENDPOINT_EU:
        return DeepgramClientEnvironment(
            base="https://api.eu.deepgram.com",
            production="wss://api.eu.deepgram.com",
            agent="wss://agent.deepgram.com",
            agent_rest="https://api.eu.deepgram.com",
        )
    return DeepgramClientEnvironment.PRODUCTION


def _install_nonblocking_ws_ssl(ssl_context: ssl.SSLContext) -> None:
    """Wrap Deepgram v1 websocket connector so it reuses HA's pre-loaded SSLContext.

    Prevents websockets.legacy.client.connect from calling blocking
    ssl.create_default_context() on the Home Assistant event loop for every utterance.
    """
    v1_mod = importlib.import_module("deepgram.listen.v1.client")
    orig_connect = getattr(v1_mod, "websockets_client_connect", None)
    if orig_connect is None or getattr(orig_connect, _SSL_PATCHED_ATTR, False):
        return

    def _connect_with_ssl(uri: str, *args: Any, **kwargs: Any) -> Any:
        if uri.startswith("wss://") and "ssl" not in kwargs:
            kwargs["ssl"] = ssl_context
        return orig_connect(uri, *args, **kwargs)

    setattr(_connect_with_ssl, _SSL_PATCHED_ATTR, True)
    v1_mod.websockets_client_connect = _connect_with_ssl


def _create_prewarmed_client(
    api_key: str,
    httpx_client: Any,
    ssl_context: ssl.SSLContext,
    endpoint: str = DEFAULT_ENDPOINT,
) -> AsyncDeepgramClient:
    """Create and pre-warm AsyncDeepgramClient off the event loop.

    Touching client.listen.v1 and caching static SDK headers here runs
    deepgram-sdk's lazy imports and importlib.metadata reads in the executor
    thread instead of blocking Home Assistant's event loop on voice commands.
    """
    _install_nonblocking_ws_ssl(ssl_context)
    environment = build_deepgram_environment(endpoint)
    client = AsyncDeepgramClient(api_key=api_key, httpx_client=httpx_client, environment=environment)
    _ = client.listen.v1
    wrapper = getattr(client, "_client_wrapper", None)
    if wrapper is not None and callable(getattr(wrapper, "get_headers", None)):
        cached_headers = dict(wrapper.get_headers())
        wrapper.get_headers = lambda: dict(cached_headers)
    return client


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Deepgram STT from config entry."""
    api_key = config_entry.data.get(CONF_API_KEY)
    raw_options = getattr(config_entry, "options", None)
    options: Mapping[str, Any] = raw_options if isinstance(raw_options, Mapping) else {}
    endpoint = options.get(CONF_ENDPOINT, config_entry.data.get(CONF_ENDPOINT, DEFAULT_ENDPOINT))
    prewarmed_client: AsyncDeepgramClient | None = None
    if api_key:
        httpx_client = get_async_client(hass)
        ssl_context = ssl_util.get_default_context()
        prewarmed_client = await hass.async_add_executor_job(
            _create_prewarmed_client,
            api_key,
            httpx_client,
            ssl_context,
            endpoint,
        )
    async_add_entities([DeepgramSTTEntity(config_entry, client=prewarmed_client)])


class DeepgramSTTEntity(SpeechToTextEntity):
    """Deepgram Speech-to-Text entity."""

    def __init__(
        self,
        config_entry: ConfigEntry,
        client: AsyncDeepgramClient | None = None,
    ) -> None:
        """Initialize Deepgram STT."""
        self._attr_name = "Deepgram STT"
        self._attr_unique_id = "deepgram_stt"
        raw_options = getattr(config_entry, "options", None)
        options: Mapping[str, Any] = raw_options if isinstance(raw_options, Mapping) else {}
        self._api_key = config_entry.data.get(CONF_API_KEY)
        self._client = client
        self._model = options.get(CONF_MODEL, config_entry.data.get(CONF_MODEL, DEFAULT_MODEL))
        self._language = options.get(CONF_LANGUAGE, config_entry.data.get(CONF_LANGUAGE, DEFAULT_LANGUAGE))
        raw_language_hint = options.get(
            CONF_LANGUAGE_HINT, config_entry.data.get(CONF_LANGUAGE_HINT, DEFAULT_LANGUAGE_HINT)
        )
        self._language_hints = parse_comma_list(raw_language_hint)
        raw_keyterm = options.get(CONF_KEYTERM, config_entry.data.get(CONF_KEYTERM, DEFAULT_KEYTERM))
        self._keyterms = parse_comma_list(raw_keyterm)
        raw_replace = options.get(CONF_REPLACE, config_entry.data.get(CONF_REPLACE, DEFAULT_REPLACE))
        self._replacements = parse_comma_list(raw_replace)
        self._endpoint = options.get(CONF_ENDPOINT, config_entry.data.get(CONF_ENDPOINT, DEFAULT_ENDPOINT))
        self.config_entry = config_entry
        self._attr_device_info = None  # No physical device for cloud API

    @property
    def api_key(self) -> str:
        """Return configured API key."""
        return self._api_key

    @property
    def model(self) -> str:
        """Return configured model."""
        return self._model

    @property
    def language(self) -> str:
        """Return configured language."""
        return self._language

    @property
    def language_hints(self) -> list[str]:
        """Return configured multilingual language hints."""
        return self._language_hints

    @property
    def keyterms(self) -> list[str]:
        """Return configured Nova-3 keyterms."""
        return self._keyterms

    @property
    def replacements(self) -> list[str]:
        """Return configured Deepgram find & replace rules."""
        return self._replacements

    @property
    def endpoint(self) -> str:
        """Return configured regional endpoint ('global' or 'eu')."""
        return self._endpoint

    @property
    def supported_languages(self) -> list[str]:
        """Return supported languages."""
        return ["pl", "en", "de", "es", "fr", "it", "nl", "pt"]

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return supported audio formats."""
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return supported audio codecs."""
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return supported bit rates."""
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return supported sample rates."""
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return supported audio channels."""
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(self, metadata: SpeechMetadata, stream: asyncio.StreamReader) -> SpeechResult:
        """Process audio stream with Deepgram."""
        if not self._api_key:
            _LOGGER.error("Deepgram API key not configured")
            return SpeechResult("", SpeechResultState.ERROR)

        try:
            # Reuse pre-warmed client when available to avoid cold-start & blocking calls
            client = self._client if self._client is not None else AsyncDeepgramClient(api_key=self._api_key)

            # Storage for transcript across multiple speech segments
            final_transcripts: list[str] = []
            latest_interim = ""
            error_occurred = False
            stream_closed_event = asyncio.Event()
            state_lock = asyncio.Lock()

            # Event handlers
            async def on_message(message, **kwargs):
                nonlocal latest_interim, error_occurred

                _LOGGER.debug("Received message from Deepgram: type=%s", type(message).__name__)

                msg_type = getattr(message, "type", None)
                if msg_type == "Metadata":
                    _LOGGER.debug("Received Deepgram Metadata; stream finalization complete")
                    stream_closed_event.set()
                    return

                if msg_type == "Error":
                    _LOGGER.error("Deepgram error message: %s", message)
                    async with state_lock:
                        error_occurred = True
                    stream_closed_event.set()
                    return

                channel = getattr(message, "channel", None)
                alternatives = getattr(channel, "alternatives", None)
                if not alternatives:
                    _LOGGER.debug(
                        "Ignoring non-transcript Deepgram message: type=%s",
                        msg_type or type(message).__name__,
                    )
                    return

                alt = alternatives[0]
                sentence = alt.transcript.strip()

                if sentence:
                    detected_langs = getattr(alt, "languages", None)
                    async with state_lock:
                        if message.is_final:
                            final_transcripts.append(sentence)
                            latest_interim = ""
                            _LOGGER.debug(
                                "Final transcript segment (languages=%s): %s",
                                detected_langs,
                                sentence,
                            )
                        else:
                            latest_interim = sentence
                            _LOGGER.debug(
                                "Interim transcript (languages=%s): %s",
                                detected_langs,
                                sentence,
                            )
                else:
                    _LOGGER.debug("Received empty transcript (silence detection)")

            async def on_close(*args, **kwargs):
                _LOGGER.debug("Deepgram connection closed")
                stream_closed_event.set()

            async def on_error(error, **kwargs):
                nonlocal error_occurred
                _LOGGER.error("Deepgram error: %s", error)
                async with state_lock:
                    error_occurred = True
                stream_closed_event.set()

            # Build connection options
            # Use v1 API - v2 doesn't support language parameter in Python SDK
            connect_kwargs: dict[str, Any] = {
                "model": self._model,
                "language": self._language,
                "encoding": DEFAULT_ENCODING,
                "sample_rate": DEFAULT_SAMPLE_RATE,
                "channels": 1,
                "interim_results": True,
            }
            if self._language == "multi":
                if self._language_hints:
                    connect_kwargs["language_hint"] = self._language_hints
            elif self._language_hints:
                _LOGGER.debug(
                    "Ignoring language_hint=%s because language=%s (only used when language='multi')",
                    self._language_hints,
                    self._language,
                )
            if self._keyterms:
                connect_kwargs["keyterm"] = self._keyterms
            if self._replacements:
                connect_kwargs["replace"] = self._replacements

            # Connect to Deepgram with async context manager
            connect_started = time.monotonic()
            async with client.listen.v1.connect(**connect_kwargs) as dg_connection:
                connect_ms = (time.monotonic() - connect_started) * 1000
                # Register event handlers
                dg_connection.on(EventType.MESSAGE, on_message)
                dg_connection.on(EventType.CLOSE, on_close)
                dg_connection.on(EventType.ERROR, on_error)

                # Start listening for messages in background
                listen_task = asyncio.create_task(dg_connection.start_listening())
                _LOGGER.debug(
                    "Deepgram connection (%s) opened in %.0f ms, listening task created",
                    self._endpoint,
                    connect_ms,
                )

                # Stream live audio chunks immediately without artificial sleep
                try:
                    chunk_count = 0
                    total_bytes = 0
                    async for chunk in stream:
                        chunk_size = len(chunk)
                        total_bytes += chunk_size
                        chunk_count += 1
                        await dg_connection.send_media(chunk)

                    _LOGGER.debug("Audio streaming complete: %d chunks, %d bytes total", chunk_count, total_bytes)

                    # Send close stream signal to finalize all remaining speech segments
                    await dg_connection.send_close_stream()
                    _LOGGER.debug("Sent CloseStream signal to Deepgram")

                    # Wait for Deepgram to flush all final segments and send Metadata/CLOSE (or error)
                    try:
                        await asyncio.wait_for(stream_closed_event.wait(), timeout=TRANSCRIPT_TIMEOUT)
                    except TimeoutError:
                        _LOGGER.warning("Timeout waiting for Deepgram finalization")

                except Exception as e:  # noqa: BLE001
                    _LOGGER.error("Error streaming audio: %s", e)
                    return SpeechResult("", SpeechResultState.ERROR)
                finally:
                    # Cancel listening task if still running
                    if not listen_task.done():
                        listen_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await listen_task

            # Return result (connection auto-closed by context manager)
            async with state_lock:
                if error_occurred:
                    return SpeechResult("", SpeechResultState.ERROR)

                parts = list(final_transcripts)
                if latest_interim:
                    parts.append(latest_interim)
                result_text = " ".join(parts)

            if not result_text:
                _LOGGER.warning("No transcript received")
                return SpeechResult("", SpeechResultState.ERROR)

            _LOGGER.info("Transcription result: %s", result_text)
            return SpeechResult(result_text, SpeechResultState.SUCCESS)

        except Exception as e:  # noqa: BLE001
            _LOGGER.error("Deepgram transcription failed: %s", e)
            return SpeechResult("", SpeechResultState.ERROR)
