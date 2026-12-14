import io
import json
import wave
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Final
from unittest.mock import Mock

import httpx
import pytest
import yaml

import litellm
from litellm.llms.azure.audio_transcription.fast_transcription import AzureSpeechFastTranscriptionConfig
from litellm.llms.azure.audio_transcription.transformation import AzureSpeechAudioTranscriptionException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

CONFIG: Final = Path(__file__).parents[4] / "litellm/proxy/example_config_yaml/azure_mai_transcription.yaml"


@pytest.mark.asyncio
async def test_mai_fast_transcription_routes_and_fails_over_by_region(monkeypatch: pytest.MonkeyPatch) -> None:
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(16000))
        audio_bytes: Final = buffer.getvalue()

    def assert_fast_request(request: httpx.Request, host: str, key: str) -> None:
        assert request.url.host == host
        assert request.headers["Ocp-Apim-Subscription-Key"] == key
        assert request.url.path == "/speechtotext/transcriptions:transcribe"
        assert request.url.params["api-version"] == "2025-10-15"
        parts: Final = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode() + request.content
        )
        definition, audio = tuple(parts.iter_parts())
        assert definition.get_param("name", header="Content-Disposition") == "definition"
        assert json.loads(definition.get_payload()) == {
            "enhancedMode": {"enabled": True, "model": "MAI-Transcribe-2.5"},
            "locales": ["en-US"],
        }
        assert audio.get_param("name", header="Content-Disposition") == "audio"
        assert audio.get_filename() == "clip.wav"
        assert audio.get_payload(decode=True) == audio_bytes

    upstream: Final = Mock(
        side_effect=[
            httpx.Response(503, json={"error": "unavailable"}),
            httpx.Response(
                200,
                json={"combinedPhrases": [{"text": "Hello."}, {"text": "Goodbye."}], "durationMilliseconds": 2750},
            ),
        ]
    )
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(upstream))
    monkeypatch.setattr("litellm.llms.custom_httpx.llm_http_handler.get_async_httpx_client", lambda **_: handler)
    monkeypatch.setenv("AZURE_MAI_SWEDEN_CENTRAL_API_BASE", "https://swedencentral.api.cognitive.microsoft.com")
    monkeypatch.setenv("AZURE_MAI_SWEDEN_CENTRAL_API_KEY", "sweden-key")
    monkeypatch.setenv("AZURE_MAI_WEST_EUROPE_API_BASE", "https://westeurope.api.cognitive.microsoft.com")
    monkeypatch.setenv("AZURE_MAI_WEST_EUROPE_API_KEY", "europe-key")
    config: Final = yaml.safe_load(CONFIG.read_text())
    router: Final = litellm.Router(
        model_list=config["model_list"],
        **config["router_settings"],
    )
    with io.BytesIO(audio_bytes) as audio_file:
        audio_file.name = "clip.wav"
        try:
            result: Final = await router.atranscription(
                model="mai-transcribe-2.5", file=audio_file, language="en-US", response_format="json"
            )
        finally:
            await handler.client.aclose()

    assert result.model_dump(exclude_none=True) == {"text": "Hello. Goodbye."}
    assert result._hidden_params["audio_transcription_duration"] == 2.75
    assert router.fail_calls["mai-transcribe-2.5"] == 1
    assert router.success_calls["mai-transcribe-2.5-west-europe"] == 1
    primary, fallback = upstream.call_args_list
    assert_fast_request(*primary.args, host="swedencentral.api.cognitive.microsoft.com", key="sweden-key")
    assert_fast_request(*fallback.args, host="westeurope.api.cognitive.microsoft.com", key="europe-key")


def test_mai_fast_transcription_rejects_malformed_success_response() -> None:
    config: Final = AzureSpeechFastTranscriptionConfig()
    with pytest.raises(AzureSpeechAudioTranscriptionException, match="Invalid Azure Speech") as error:
        config.transform_audio_transcription_response(httpx.Response(200, json={"durationMilliseconds": 1000}))
    assert error.value.status_code == 502
