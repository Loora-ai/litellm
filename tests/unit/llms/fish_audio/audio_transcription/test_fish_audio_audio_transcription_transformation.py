import httpx
import pytest
import respx

import litellm

FISH_ASR_URL = "https://api.fish.audio/v1/asr"
AUDIO = ("turn.wav", b"RIFF-fake-wav-bytes", "audio/wav")


def _form_field(request: httpx.Request, name: str) -> str | None:
    marker = f'name="{name}"\r\n\r\n'.encode()
    body = request.content
    start = body.find(marker)
    if start == -1:
        return None
    start += len(marker)
    return body[start : body.index(b"\r\n", start)].decode()


def _transcribe(**kwargs) -> litellm.TranscriptionResponse:
    return litellm.transcription(
        model="fish_audio/transcribe-2-pro",
        file=AUDIO,
        api_key="test-fish-key",
        **kwargs,
    )


@respx.mock
def test_given_fish_returns_a_transcript_when_transcribing_then_expect_openai_shaped_response():
    respx.post(FISH_ASR_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "text": "I went to the store yesterday.",
                "duration": 2.4,
                "segments": [
                    {"text": "I", "start": 0.1, "end": 0.2},
                    {"text": "went", "start": 0.2, "end": 0.5},
                ],
                "language_code": "en",
                "language": "English",
                "request_id": "req-1",
            },
        )
    )

    response = _transcribe(language="en")

    assert response.text == "I went to the store yesterday."
    assert response["language"] == "en"
    assert response["duration"] == 2.4
    assert response["words"] == [
        {"word": "I", "start": 0.1, "end": 0.2},
        {"word": "went", "start": 0.2, "end": 0.5},
    ]


@pytest.mark.parametrize(
    ("fish_response", "expected_text"),
    [({"text": ""}, ""), ({}, ""), ({"text": None}, None)],
    ids=["empty", "missing", "null"],
)
@respx.mock
def test_given_fish_returns_no_transcript_when_transcribing_then_expect_no_text(fish_response, expected_text):
    respx.post(FISH_ASR_URL).mock(return_value=httpx.Response(200, json=fish_response))

    assert _transcribe(language="en").text == expected_text


@respx.mock
def test_given_a_transcribe_2_pro_model_when_transcribing_then_expect_fish_to_receive_model_header_and_safe_defaults():
    route = respx.post(FISH_ASR_URL).mock(return_value=httpx.Response(200, json={"text": "hello"}))

    _transcribe(language="en")

    request = route.calls.last.request
    assert request.headers["model"] == "transcribe-2-pro"
    assert request.headers["authorization"] == "Bearer test-fish-key"
    assert _form_field(request, "language") == "en"
    assert _form_field(request, "diarize") == "false"
    assert _form_field(request, "tag_audio_events") == "false"
    assert b'name="audio"; filename="turn.wav"' in request.content
    assert b"RIFF-fake-wav-bytes" in request.content


@respx.mock
def test_given_fish_only_fields_when_transcribing_then_expect_only_known_fish_fields_forwarded():
    route = respx.post(FISH_ASR_URL).mock(return_value=httpx.Response(200, json={"text": "hello"}))

    _transcribe(verbatim=False, diarize=True, not_a_fish_field="x")

    request = route.calls.last.request
    assert _form_field(request, "verbatim") == "false"
    assert _form_field(request, "diarize") == "true"
    assert _form_field(request, "not_a_fish_field") is None
    assert _form_field(request, "model") is None


@pytest.fixture
def httpx_async_transport():
    # The async path uses aiohttp by default, which respx cannot intercept
    previous = litellm.disable_aiohttp_transport
    litellm.disable_aiohttp_transport = True
    yield
    litellm.disable_aiohttp_transport = previous


@respx.mock
async def test_given_fish_returns_400_when_transcribing_async_then_expect_bad_request_error(httpx_async_transport):
    route = respx.post(FISH_ASR_URL).mock(
        return_value=httpx.Response(400, json={"code": "invalid_parameter", "message": "bad diarize"})
    )

    with pytest.raises(litellm.BadRequestError) as error:
        await litellm.atranscription(model="fish_audio/transcribe-2-pro", file=AUDIO, api_key="test-fish-key")

    assert route.called
    assert error.value.status_code == 400
    assert "invalid_parameter" in str(error.value)


def test_given_response_format_when_transcribing_then_expect_unsupported_params_error():
    # Fish only returns JSON; callers must not send response_format (proxy has no drop_params)
    with pytest.raises(litellm.UnsupportedParamsError):
        _transcribe(response_format="json")


def test_given_fish_audio_provider_when_resolving_then_expect_fish_audio_config():
    model, provider, _, _ = litellm.get_llm_provider(model="fish_audio/transcribe-2-pro")
    config = litellm.ProviderConfigManager.get_provider_audio_transcription_config(
        model=model, provider=litellm.LlmProviders.FISH_AUDIO
    )

    assert (model, provider) == ("transcribe-2-pro", "fish_audio")
    assert config.__class__.__name__ == "FishAudioAudioTranscriptionConfig"
