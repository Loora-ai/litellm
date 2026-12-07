"""
Translates from OpenAI's `/v1/audio/transcriptions` to Cartesia's batch `/stt`

Docs: https://docs.cartesia.ai/api-reference/stt/transcribe
"""

from typing import Final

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
from ..common_utils import CartesiaException

# Required on every request. The only value Cartesia accepts today.
CARTESIA_VERSION: Final = "2026-08-14"


class CartesiaAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.CARTESIA.value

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
        return CartesiaException(message=error_message, status_code=status_code, headers=headers)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict,
        litellm_params: dict,
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        # Without `language` Cartesia assumes English and may translate other speech into English
        form_data: Final = {"model": model}
        language: Final = optional_params.get("language")
        if language:
            form_data["language"] = str(language)

        files: Final = {
            "file": (
                processed_audio.filename,
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }

        return AudioTranscriptionRequestData(data=form_data, files=files)

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            response_json: Final = raw_response.json()

            response: Final = TranscriptionResponse(text=response_json.get("text", ""))
            response["task"] = "transcribe"
            # The language that was sent (default `en`), not one Cartesia detected
            response["language"] = response_json.get("language", "unknown")

            duration: Final = response_json.get("duration")
            if duration is not None:
                response["duration"] = duration

            words: Final = response_json.get("words") or []
            if words:
                response["words"] = [
                    {"word": word.get("word", ""), "start": word.get("start", 0), "end": word.get("end", 0)}
                    for word in words
                ]

            response._hidden_params = response_json

            return response

        except Exception as error:
            raise ValueError(f"Error transforming Cartesia response: {error}\nResponse: {raw_response.text}")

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
            api_base = get_secret_str("CARTESIA_API_BASE") or "https://api.cartesia.ai"
        api_base = api_base.rstrip("/")

        return f"{api_base}/stt"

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
        api_key = api_key or get_secret_str("CARTESIA_API_KEY")
        if api_key is None:
            raise ValueError("Cartesia API key is required. Set CARTESIA_API_KEY environment variable.")

        headers.update({"Authorization": f"Bearer {api_key}", "Cartesia-Version": CARTESIA_VERSION})
        return headers
