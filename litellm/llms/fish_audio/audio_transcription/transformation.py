"""
Translates from OpenAI's `/v1/audio/transcriptions` to Fish Audio's `/v1/asr`

Docs: https://docs.fish.audio/api-reference/endpoint/openapi-v1/speech-to-text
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
from ..common_utils import FishAudioException

# Fish fields a caller may set as top-level params (e.g. `verbatim=False`, or under the model's
# `litellm_params` in the proxy config). Anything else is not sent to Fish.
FISH_AUDIO_FORM_FIELDS: Final = frozenset(
    {
        "ignore_timestamps",
        "tag_audio_events",
        "diarize",
        "text_format",
        "verbatim",
    }
)

# Without these, Pro models put `<|speaker:N|>` markers and cues like `[laughter]` into `text`.
FISH_AUDIO_DEFAULT_FORM_FIELDS: Final = {
    "diarize": "false",
    "tag_audio_events": "false",
}


class FishAudioAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.FISH_AUDIO.value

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
        return FishAudioException(message=error_message, status_code=status_code, headers=headers)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict,
        litellm_params: dict,
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        form_data: Final = dict(FISH_AUDIO_DEFAULT_FORM_FIELDS)

        language: Final = optional_params.get("language")
        if language:
            form_data["language"] = str(language)

        for key, value in optional_params.items():
            if key in FISH_AUDIO_FORM_FIELDS and value is not None:
                # Fish reads multipart booleans as lowercase `true` / `false`
                form_data[key] = str(value).lower() if isinstance(value, bool) else str(value)

        files: Final = {
            "audio": (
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
            response["language"] = response_json.get("language_code", "unknown")

            duration: Final = response_json.get("duration")
            if duration is not None:
                response["duration"] = duration

            segments: Final = response_json.get("segments") or []
            if segments:
                response["words"] = [
                    {
                        "word": segment.get("text", ""),
                        "start": segment.get("start", 0),
                        "end": segment.get("end", 0),
                    }
                    for segment in segments
                ]

            response._hidden_params = response_json

            return response

        except Exception as error:
            raise ValueError(f"Error transforming Fish Audio response: {error}\nResponse: {raw_response.text}")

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
            api_base = get_secret_str("FISH_AUDIO_API_BASE") or "https://api.fish.audio"
        api_base = api_base.rstrip("/")

        return f"{api_base}/v1/asr"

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
        api_key = api_key or get_secret_str("FISH_AUDIO_API_KEY")
        if api_key is None:
            raise ValueError("Fish Audio API key is required. Set FISH_AUDIO_API_KEY environment variable.")

        headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                # Fish picks the model from this header, not the body. A missing or misspelled
                # value is silently served and billed as the deprecated `transcribe-1`.
                "model": model,
            }
        )
        return headers
