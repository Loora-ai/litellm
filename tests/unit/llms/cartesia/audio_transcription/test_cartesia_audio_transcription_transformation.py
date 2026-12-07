import httpx
import pytest
import respx

import litellm

CARTESIA_STT_URL = "https://api.cartesia.ai/stt"
AUDIO = ("turn.mp3", b"ID3-fake-mp3-bytes", "audio/mpeg")
INK_WHISPER_COST_PER_SECOND = 0.0001667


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
        model="cartesia/ink-whisper",
        file=AUDIO,
        api_key="test-cartesia-key",
        **kwargs,
    )


@pytest.fixture
def httpx_async_transport():
    # The async path uses aiohttp by default, which respx cannot intercept
    previous = litellm.disable_aiohttp_transport
    litellm.disable_aiohttp_transport = True
    yield
    litellm.disable_aiohttp_transport = previous


@respx.mock
def test_given_cartesia_returns_a_transcript_when_transcribing_then_expect_openai_shaped_response():
    respx.post(CARTESIA_STT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "type": "transcript",
                "request_id": "req-1",
                "text": "I went to the store yesterday.",
                "language": "en",
                "duration": 2.4,
                "words": [
                    {"word": "I", "start": 0.1, "end": 0.2},
                    {"word": "went", "start": 0.2, "end": 0.5},
                ],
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
    ("cartesia_response", "expected_text"),
    [({"text": ""}, ""), ({}, ""), ({"text": None}, None)],
    ids=["empty", "missing", "null"],
)
@respx.mock
def test_given_cartesia_returns_no_transcript_when_transcribing_then_expect_no_text(cartesia_response, expected_text):
    respx.post(CARTESIA_STT_URL).mock(return_value=httpx.Response(200, json=cartesia_response))

    assert _transcribe(language="en").text == expected_text


@respx.mock
def test_given_an_ink_whisper_model_when_transcribing_then_expect_model_in_form_bearer_auth_and_version_header():
    route = respx.post(CARTESIA_STT_URL).mock(return_value=httpx.Response(200, json={"text": "hello"}))

    _transcribe(language="en")

    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer test-cartesia-key"
    assert request.headers["cartesia-version"] == "2026-08-14"
    assert _form_field(request, "model") == "ink-whisper"
    assert _form_field(request, "language") == "en"
    assert b'name="file"; filename="turn.mp3"' in request.content
    assert b"ID3-fake-mp3-bytes" in request.content


@respx.mock
def test_given_no_language_when_transcribing_then_expect_no_language_field():
    route = respx.post(CARTESIA_STT_URL).mock(return_value=httpx.Response(200, json={"text": "hello"}))

    _transcribe()

    assert _form_field(route.calls.last.request, "language") is None


@respx.mock
async def test_given_cartesia_returns_400_when_transcribing_async_then_expect_bad_request_error(httpx_async_transport):
    route = respx.post(CARTESIA_STT_URL).mock(
        return_value=httpx.Response(400, json={"error": "unsupported audio format"})
    )

    with pytest.raises(litellm.BadRequestError) as error:
        await litellm.atranscription(model="cartesia/ink-whisper", file=AUDIO, api_key="test-cartesia-key")

    assert route.called
    assert error.value.status_code == 400
    assert "unsupported audio format" in str(error.value)


def test_given_response_format_when_transcribing_then_expect_unsupported_params_error():
    # Cartesia only returns JSON; callers must not send response_format (proxy has no drop_params)
    with pytest.raises(litellm.UnsupportedParamsError):
        _transcribe(response_format="json")


@respx.mock
async def test_given_m4a_audio_when_transcribing_through_router_then_expect_cost_from_cartesia_duration(
    httpx_async_transport,
):
    # Unlike Reson8, Cartesia returns the duration, so M4A (which libsndfile cannot read) is still priced
    respx.post(CARTESIA_STT_URL).mock(return_value=httpx.Response(200, json={"text": "hi", "duration": 3.0}))
    router = litellm.Router(
        model_list=[
            {
                "model_name": "cartesia-ink-whisper",
                "model_info": {
                    "base_model": "cartesia/ink-whisper",
                    "mode": "audio_transcription",
                    "input_cost_per_second": INK_WHISPER_COST_PER_SECOND,
                },
                "litellm_params": {"model": "cartesia/ink-whisper", "api_key": "test-cartesia-key"},
            }
        ]
    )

    response = await router.atranscription(
        model="cartesia-ink-whisper", file=("recording.m4a", b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 200)
    )

    assert response._hidden_params["response_cost"] == pytest.approx(3 * INK_WHISPER_COST_PER_SECOND)


def test_given_cartesia_provider_when_resolving_then_expect_cartesia_config():
    model, provider, _, _ = litellm.get_llm_provider(model="cartesia/ink-whisper")
    config = litellm.ProviderConfigManager.get_provider_audio_transcription_config(
        model=model, provider=litellm.LlmProviders.CARTESIA
    )

    assert (model, provider) == ("ink-whisper", "cartesia")
    assert config.__class__.__name__ == "CartesiaAudioTranscriptionConfig"
