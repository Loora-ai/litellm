"""
Translates from OpenAI's `/v1/audio/transcriptions` to Reson8's `/v1/speech-to-text/prerecorded`

Docs: https://docs.reson8.dev/api/speech-to-text/prerecorded/
"""

from typing import Final
from urllib.parse import urlencode

from httpx import Headers, Response

import litellm
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse

from ...base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from ..common_utils import Reson8Exception

# Reson8 query params a caller may set as top-level params (e.g. `filler_mode="verbatim"`, or under the
# model's `litellm_params` in the proxy config). Anything else is not sent to Reson8.
RESON8_QUERY_PARAMS: Final = frozenset(
    {
        "encoding",
        "filler_mode",
        "number_format",
        "include_timestamps",
        "include_words",
    }
)

MILLISECONDS_PER_SECOND: Final = 1000


class Reson8AudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.RESON8.value

    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        return ["language"]

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        supported_params: Final = self.get_supported_openai_params(model)
        for param_name, param_value in non_default_params.items():
            if param_name in supported_params:
                optional_params[param_name] = param_value
        return optional_params

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        return Reson8Exception(message=error_message, status_code=status_code, headers=headers)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict,
        litellm_params: dict,
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        # Reson8 takes the raw audio bytes as the body and detects the format from the container headers
        return AudioTranscriptionRequestData(
            data=processed_audio.file_content,
            files=None,
            content_type="application/octet-stream",
        )

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            response_json: Final = raw_response.json()

            response: Final = TranscriptionResponse(text=response_json.get("text", ""))
            response["task"] = "transcribe"
            response["language"] = response_json.get("language", "unknown")

            # Only returned with include_timestamps=true. Without it, LiteLLM prices by the duration it
            # reads from the audio file itself.
            duration_ms: Final = response_json.get("duration_ms")
            if duration_ms is not None:
                response["duration"] = duration_ms / MILLISECONDS_PER_SECOND

            words: Final = response_json.get("words") or []
            if words:
                response["words"] = [
                    {
                        "word": word.get("text", ""),
                        "start": word.get("start_ms", 0) / MILLISECONDS_PER_SECOND,
                        "end": (word.get("start_ms", 0) + word.get("duration_ms", 0)) / MILLISECONDS_PER_SECOND,
                    }
                    for word in words
                ]

            response._hidden_params = response_json

            return response

        except Exception as error:
            raise ValueError(f"Error transforming Reson8 response: {error}\nResponse: {raw_response.text}")

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        if api_base is None:
            api_base = get_secret_str("RESON8_API_BASE") or "https://api.reson8.dev"
        api_base = api_base.rstrip("/")

        query_params: Final = {"model": model}

        language: Final = optional_params.get("language")
        if language:
            query_params["language"] = str(language)

        for param_name, param_value in optional_params.items():
            if param_name in RESON8_QUERY_PARAMS and param_value is not None:
                query_params[param_name] = (
                    str(param_value).lower() if isinstance(param_value, bool) else str(param_value)
                )

        return f"{api_base}/v1/speech-to-text/prerecorded?{urlencode(query_params)}"

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        api_key = api_key or get_secret_str("RESON8_API_KEY")
        if api_key is None:
            raise ValueError("Reson8 API key is required. Set RESON8_API_KEY environment variable.")

        # Reson8 uses the `ApiKey` scheme, not `Bearer` (Bearer is for short-lived access tokens)
        headers.update({"Authorization": f"ApiKey {api_key}"})
        return headers
