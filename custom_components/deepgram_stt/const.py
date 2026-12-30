"""Constants for Deepgram STT integration."""

DOMAIN = "deepgram_stt"

# API Configuration
DEFAULT_MODEL = "nova-3"
DEFAULT_LANGUAGE = "pl"
DEFAULT_LANGUAGE_HINT = ""
DEFAULT_KEYTERM = ""
DEFAULT_REPLACE = ""
ENDPOINT_GLOBAL = "global"
ENDPOINT_EU = "eu"
DEFAULT_ENDPOINT = ENDPOINT_GLOBAL
DEFAULT_ENCODING = "linear16"
DEFAULT_SAMPLE_RATE = 16000

# Streaming Configuration
STREAM_DELAY = 0.01
TRANSCRIPT_TIMEOUT = 5

# Config Keys
CONF_API_KEY = "api_key"
CONF_MODEL = "model"
CONF_LANGUAGE = "language"
CONF_LANGUAGE_HINT = "language_hint"
CONF_KEYTERM = "keyterm"
CONF_REPLACE = "replace"
CONF_ENDPOINT = "endpoint"
