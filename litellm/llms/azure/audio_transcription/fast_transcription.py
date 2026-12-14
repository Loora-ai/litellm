import json
from collections.abc import Mapping, Sequence
from typing import Final
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, NonNegativeInt, ValidationError

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.llms.azure.audio_transcription.transformation import AzureSpeechAudioTranscriptionConfig
from litellm.llms.base_llm.audio_transcription.transformation import AudioTranscriptionRequestData
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import FileTypes, TranscriptionResponse


class _CombinedPhrase(BaseModel):
    text: str


class _FastTranscriptionResponse(BaseModel):
    combined_phrases: tuple[_CombinedPhrase, ...] = Field(alias="combinedPhrases")
    duration_ms: NonNegativeInt = Field(alias="durationMilliseconds")


class AzureSpeechFastTranscriptionConfig(AzureSpeechAudioTranscriptionConfig):
    @property
    def has_native_transcription_endpoint(self) -> bool:
        return True

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        key: Final = api_key or get_secret_str("AZURE_SPEECH_API_KEY")
        if not key:
            raise self.get_error_class("An Azure Speech resource key is required.", 401, {})
        return {
            **{
                name: value
                for name, value in headers.items()
                if name.lower() not in {"content-type", "accept", "ocp-apim-subscription-key"}
            },
            "Ocp-Apim-Subscription-Key": key,
            "Accept": "application/json",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base: Final = api_base or get_secret_str("AZURE_SPEECH_API_BASE")
        hostname: Final = urlsplit(base or "").hostname
        if not base or not hostname or hostname.endswith((".openai.azure.com", ".stt.speech.microsoft.com")):
            raise self.get_error_class("Set api_base to an Azure Speech Fast Transcription resource endpoint.", 400, {})
        return f"{base.rstrip('/')}/speechtotext/transcriptions:transcribe?api-version=2025-10-15"

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        if optional_params.get("response_format") not in (None, "json"):
            raise self.get_error_class("MAI Fast Transcription supports response_format=json only.", 400, {})
        language: Final = optional_params.get("language")
        audio: Final = process_audio_file(audio_file)
        return AudioTranscriptionRequestData(
            data={
                "definition": json.dumps(
                    {
                        "enhancedMode": {"enabled": True, "model": model.removeprefix("speech/")},
                        **({"locales": [language]} if isinstance(language, str) and language else {}),
                    }
                ),
            },
            files={"audio": (audio.filename, audio.file_content, audio.content_type)},
        )

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        try:
            payload: Final = _FastTranscriptionResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise self.get_error_class(
                "Invalid Azure Speech Fast Transcription response.", 502, raw_response.headers
            ) from exc
        response: Final = TranscriptionResponse(
            text=" ".join(phrase.text for phrase in payload.combined_phrases if phrase.text)
        )
        response._hidden_params = {  # pyright: ignore[reportPrivateUsage]  # duration is internal billing metadata
            "audio_transcription_duration": payload.duration_ms / 1000,
        }
        return response
