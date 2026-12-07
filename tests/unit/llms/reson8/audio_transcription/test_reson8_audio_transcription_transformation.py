import io
from urllib.parse import parse_qs, urlparse

import httpx
import numpy
import pytest
import respx
import soundfile

import litellm

RESON8_PRERECORDED_URL = "https://api.reson8.dev/v1/speech-to-text/prerecorded"
AUDIO = ("turn.mp3", b"ID3-fake-mp3-bytes", "audio/mpeg")
RUMBLE_2_COST_PER_SECOND = 0.0000496


def _query_params(request: httpx.Request) -> dict[str, str]:
    return {name: values[0] for name, values in parse_qs(urlparse(str(request.url)).query).items()}


def _silent_mp3(seconds: int) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, numpy.zeros(16000 * seconds, dtype="float32"), 16000, format="MP3")
    return buffer.getvalue()


def _transcribe(**kwargs) -> litellm.TranscriptionResponse:
    return litellm.transcription(
        model="reson8/rumble-2",
        file=kwargs.pop("file", AUDIO),
        api_key="test-reson8-key",
        **kwargs,
    )


def _router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "reson8-rumble-2",
                "model_info": {
                    "base_model": "reson8/rumble-2",
                    "mode": "audio_transcription",
                    "input_cost_per_second": RUMBLE_2_COST_PER_SECOND,
                },
                "litellm_params": {"model": "reson8/rumble-2", "api_key": "test-reson8-key"},
            }
        ]
    )


@pytest.fixture
def httpx_async_transport():
    # The async path uses aiohttp by default, which respx cannot intercept
    previous = litellm.disable_aiohttp_transport
    litellm.disable_aiohttp_transport = True
    yield
    litellm.disable_aiohttp_transport = previous


@respx.mock
def test_given_reson8_returns_a_transcript_when_transcribing_then_expect_openai_shaped_response():
    respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "text": "i went to the store yesterday",
                "language": "en",
                "start_ms": 100,
                "duration_ms": 2400,
                "words": [
                    {"text": "i", "start_ms": 100, "duration_ms": 100},
                    {"text": "went", "start_ms": 200, "duration_ms": 300},
                ],
            },
        )
    )

    response = _transcribe(language="en")

    assert response.text == "i went to the store yesterday"
    assert response["language"] == "en"
    assert response["duration"] == 2.4
    assert response["words"] == [
        {"word": "i", "start": 0.1, "end": 0.2},
        {"word": "went", "start": 0.2, "end": 0.5},
    ]


@pytest.mark.parametrize(
    ("reson8_response", "expected_text"),
    [({"text": ""}, ""), ({}, ""), ({"text": None}, None)],
    ids=["empty", "missing", "null"],
)
@respx.mock
def test_given_reson8_returns_no_transcript_when_transcribing_then_expect_no_text(reson8_response, expected_text):
    respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(return_value=httpx.Response(200, json=reson8_response))

    assert _transcribe(language="en").text == expected_text


@respx.mock
def test_given_a_rumble_2_model_when_transcribing_then_expect_raw_audio_body_and_apikey_auth():
    route = respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    _transcribe(language="en")

    request = route.calls.last.request
    assert _query_params(request) == {"model": "rumble-2", "language": "en"}
    assert request.headers["authorization"] == "ApiKey test-reson8-key"
    assert request.headers["content-type"] == "application/octet-stream"
    assert request.content == b"ID3-fake-mp3-bytes"


@respx.mock
def test_given_reson8_only_fields_when_transcribing_then_expect_only_known_reson8_query_params():
    route = respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    _transcribe(filler_mode="verbatim", include_timestamps=True, not_a_reson8_param="x")

    assert _query_params(route.calls.last.request) == {
        "model": "rumble-2",
        "filler_mode": "verbatim",
        "include_timestamps": "true",
    }


@respx.mock
async def test_given_reson8_returns_400_when_transcribing_async_then_expect_bad_request_error(httpx_async_transport):
    route = respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(
        return_value=httpx.Response(400, json={"error": "unsupported_language"})
    )

    with pytest.raises(litellm.BadRequestError) as error:
        await litellm.atranscription(model="reson8/rumble-2", file=AUDIO, api_key="test-reson8-key")

    assert route.called
    assert error.value.status_code == 400
    assert "unsupported_language" in str(error.value)


def test_given_response_format_when_transcribing_then_expect_unsupported_params_error():
    # Reson8 only returns JSON; callers must not send response_format (proxy has no drop_params)
    with pytest.raises(litellm.UnsupportedParamsError):
        _transcribe(response_format="json")


@respx.mock
async def test_given_mp3_audio_when_transcribing_through_router_then_expect_cost_from_file_duration(
    httpx_async_transport,
):
    respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(return_value=httpx.Response(200, json={"text": ""}))

    response = await _router().atranscription(model="reson8-rumble-2", file=("turn.mp3", _silent_mp3(seconds=3)))

    assert response._hidden_params["response_cost"] == pytest.approx(3 * RUMBLE_2_COST_PER_SECOND)


@respx.mock
async def test_given_m4a_audio_when_transcribing_through_router_then_expect_zero_cost(httpx_async_transport):
    # Quirk: libsndfile cannot read M4A/AAC and Reson8 returns no duration by default, so the call logs $0
    respx.post(url__startswith=RESON8_PRERECORDED_URL).mock(return_value=httpx.Response(200, json={"text": "hi"}))

    response = await _router().atranscription(
        model="reson8-rumble-2", file=("recording.m4a", b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 200)
    )

    assert not response._hidden_params.get("response_cost")


def test_given_reson8_provider_when_resolving_then_expect_reson8_config():
    model, provider, _, _ = litellm.get_llm_provider(model="reson8/rumble-2")
    config = litellm.ProviderConfigManager.get_provider_audio_transcription_config(
        model=model, provider=litellm.LlmProviders.RESON8
    )

    assert (model, provider) == ("rumble-2", "reson8")
    assert config.__class__.__name__ == "Reson8AudioTranscriptionConfig"
