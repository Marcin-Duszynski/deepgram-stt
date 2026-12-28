"""Config flow for Deepgram STT integration."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import Any

import voluptuous as vol

from homeassistant import config_entries
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import FlowResult
from homeassistant.exceptions import HomeAssistantError

from .const import (
    CONF_API_KEY,
    CONF_LANGUAGE,
    CONF_LANGUAGE_HINT,
    CONF_MODEL,
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_HINT,
    DEFAULT_MODEL,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_API_KEY): str,
        vol.Optional(CONF_MODEL, default=DEFAULT_MODEL): str,
        vol.Optional(CONF_LANGUAGE, default=DEFAULT_LANGUAGE): str,
        vol.Optional(CONF_LANGUAGE_HINT, default=DEFAULT_LANGUAGE_HINT): str,
    }
)


def normalize_language_hint(value: str | Sequence[str] | None) -> str:
    """Normalize comma-separated or list language hints into a clean string."""
    if not value:
        return ""
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in value if str(part).strip()]
    return ", ".join(items)


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> dict[str, Any]:
    """Validate the user input allows us to connect.

    Data has the keys from STEP_USER_DATA_SCHEMA with values provided by the user.
    """
    # Basic validation - ensure API key is not empty
    data[CONF_API_KEY] = data[CONF_API_KEY].strip()
    if not data[CONF_API_KEY] or len(data[CONF_API_KEY]) < 10:
        raise InvalidAPIKey

    if CONF_MODEL in data and isinstance(data[CONF_MODEL], str):
        data[CONF_MODEL] = data[CONF_MODEL].strip() or DEFAULT_MODEL
    if CONF_LANGUAGE in data and isinstance(data[CONF_LANGUAGE], str):
        data[CONF_LANGUAGE] = data[CONF_LANGUAGE].strip() or DEFAULT_LANGUAGE
    if CONF_LANGUAGE_HINT in data:
        data[CONF_LANGUAGE_HINT] = normalize_language_hint(data[CONF_LANGUAGE_HINT])

    # Return info to be stored in config entry
    return {"title": "Deepgram STT"}


class ConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Deepgram STT."""

    VERSION = 1

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: config_entries.ConfigEntry) -> OptionsFlowHandler:
        """Get the options flow for this handler."""
        return OptionsFlowHandler()

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> FlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}

        if user_input is not None:
            try:
                info = await validate_input(self.hass, user_input)
            except InvalidAPIKey:
                errors["base"] = "invalid_api_key"
            except Exception:
                _LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"
            else:
                # Prevent multiple instances
                await self.async_set_unique_id(DOMAIN)
                self._abort_if_unique_id_configured()

                return self.async_create_entry(title=info["title"], data=user_input)

        return self.async_show_form(step_id="user", data_schema=STEP_USER_DATA_SCHEMA, errors=errors)

    async def async_step_import(self, import_data: dict[str, Any]) -> FlowResult:
        """Handle import from async_setup (auto-configuration from sops secret)."""
        # Prevent multiple instances
        await self.async_set_unique_id(DOMAIN)
        self._abort_if_unique_id_configured()

        return self.async_create_entry(title="Deepgram STT", data=import_data)


class OptionsFlowHandler(config_entries.OptionsFlow):
    """Handle options flow for Deepgram STT."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> FlowResult:
        """Manage Deepgram STT options."""
        if user_input is not None:
            cleaned = {
                CONF_MODEL: user_input.get(CONF_MODEL, DEFAULT_MODEL).strip() or DEFAULT_MODEL,
                CONF_LANGUAGE: user_input.get(CONF_LANGUAGE, DEFAULT_LANGUAGE).strip() or DEFAULT_LANGUAGE,
                CONF_LANGUAGE_HINT: normalize_language_hint(user_input.get(CONF_LANGUAGE_HINT, "")),
            }
            return self.async_create_entry(title="", data=cleaned)

        current_model = self.config_entry.options.get(CONF_MODEL, self.config_entry.data.get(CONF_MODEL, DEFAULT_MODEL))
        current_language = self.config_entry.options.get(
            CONF_LANGUAGE, self.config_entry.data.get(CONF_LANGUAGE, DEFAULT_LANGUAGE)
        )
        current_language_hint = self.config_entry.options.get(
            CONF_LANGUAGE_HINT, self.config_entry.data.get(CONF_LANGUAGE_HINT, DEFAULT_LANGUAGE_HINT)
        )

        options_schema = vol.Schema(
            {
                vol.Optional(CONF_MODEL, default=current_model): str,
                vol.Optional(CONF_LANGUAGE, default=current_language): str,
                vol.Optional(CONF_LANGUAGE_HINT, default=current_language_hint): str,
            }
        )

        return self.async_show_form(step_id="init", data_schema=options_schema)


class InvalidAPIKey(HomeAssistantError):
    """Error to indicate API key is invalid."""
