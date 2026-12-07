# Loora LiteLLM fork — drop this into chat on the next upgrade

This file is the handoff for the next LiteLLM bump. Attach it instead of re-researching the fork.

## Current branch

- Branch: `1-104-2` (same convention as `1-104-0`, `1-98-0`, `1-87-4`, `1-87-4-speechace`)
- Upstream tag: `v1.104.2` (`BerriAI/litellm`)
- Fork remote: `origin` = `Loora-ai/litellm`

Previous production branch: `1-104-0` on `v1.104.0`.

## What we keep (Loora-only)

Do **not** cherry-pick the old `"changes"` commits. Re-apply these features on the new tag. Upstream rewrites the touched files between minor releases, so a patch from `1-104-0` will not apply cleanly onto a later minor tag.

Patch bumps within a minor are the exception: `1-104-2` was built with `git diff v1.104.0 origin/1-104-0 | git apply --3way` on `v1.104.2`. It applied cleanly (upstream only added the decisions API next to our edits). Still walk the checklist below after applying.

### 1. SpeechAce — `POST /v1/speechace/score`

Dedicated connector. Not a generic pass-through YAML route.

- `litellm/proxy/pass_through_endpoints/speechace_connector.py` (new file; copy it forward)
- `litellm/proxy/_types.py` — `speechace_routes = ["/v1/speechace/score"]` included in `LiteLLMRoutes.llm_api_routes`
- `litellm/proxy/proxy_server.py` — import `speechace_connector_router` and `app.include_router(speechace_connector_router)` next to the generic pass-through router
- Tests: `tests/test_litellm/proxy/pass_through_endpoints/test_speechace_connector.py`

Env:

- `SPEECHACE_TARGET_URL`
- `SPEECHACE_API_KEY`
- `SPEECHACE_USER_ID`

Auth must **not** read the multipart body (audio is streamed upstream). Logging/metrics run after the response. `custom_llm_provider="speechace"` is set on `litellm_params` for Prometheus. `x-litellm-metadata` is merged in the connector (not via generic pass-through).

**Upgrade risk:** this file calls private auth helpers (`_user_api_key_auth_builder`, `_run_centralized_common_checks`, `_ensure_parent_otel_span_on_request_state`) and `HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint` / `get_merged_query_parameters` / `get_response_headers`. Re-check signatures before copying the file. On `v1.104.0` the signatures were still compatible (`dict` vs `dict[str, object]` only).

### 2. ElevenLabs TTS — `with_timestamps` + `voice_settings`

Upstream TTS is still binary-only. We add `/with-timestamps` (JSON `audio_base64` + alignment) and merge `voice_settings` from params, kwargs, and `extra_body`. OpenAI `speed` is folded into `voice_settings.speed`.

- `litellm/llms/elevenlabs/text_to_speech/transformation.py`
  - `ELEVENLABS_WITH_TIMESTAMPS_KEY = "__elevenlabs_with_timestamps__"`
  - `get_complete_url` appends `/with-timestamps` when that key is set
  - `transform_text_to_speech_response` returns the JSON body when `content-type` contains `application/json`, otherwise binary audio
- `litellm/llms/base_llm/text_to_speech/transformation.py` — response may be `dict`
- `litellm/llms/custom_httpx/llm_http_handler.py` — TTS handler return type includes `dict`. **Do not** call `set_provider_response_headers_in_hidden_params` on a dict. `v1.104.0` added that call; a dict has no `_hidden_params` and it raises. Guard with `if not isinstance(speech_response, dict)`.
- `litellm/main.py` — `speech()` return type allows `dict`; copy the timestamps key from kwargs into `litellm_params` before the HTTP call
- `litellm/proxy/proxy_server.py` — `/v1/audio/speech` returns `ORJSONResponse` when the result is a dict (before `StreamingResponse`)
- `litellm/types/llms/elevenlabs.py` (new file; copy it forward)
- Tests: `tests/test_litellm/llms/elevenlabs/test_elevenlabs_text_to_speech_transformation.py`

### 3. Prometheus

Two layers. Both are required.

**A. Provider sync (empty `api_provider` without this)**

TTS/`speech()`, transcription, and SpeechAce pass `custom_llm_provider` as a kwarg. Deployment metrics read `litellm_params["custom_llm_provider"]`.

- `litellm/litellm_core_utils/litellm_logging.py` — `update_environment_variables` copies `additional_params["custom_llm_provider"]` into `self.litellm_params` **before** `model_call_details.update`
- `litellm/main.py` — put `custom_llm_provider` **inside** the `litellm_params` dict for `speech()` and `transcription()` (after `**kwargs`, so it wins)
- Tests: `test_update_environment_variables_syncs_custom_llm_provider_into_litellm_params` in `tests/unit/litellm_core_utils/test_litellm_logging.py`, and `tests/test_litellm/integrations/test_prometheus_tts_api_provider.py`

**B. Extra labels (`api_base` on request metrics)**

Defined in `litellm/types/integrations/prometheus.py` (`PrometheusMetricLabels`). The success-event path already fills `api_base` / `api_provider` on `UserAPIKeyLabelValues`, so adding the label name is enough for request/spend/token/latency/proxy/cache/batch metrics.

Fallback metrics do **not** fill those fields upstream. `log_success_fallback_event` and `log_failure_fallback_event` in `litellm/integrations/prometheus.py` must read `api_base` and `custom_llm_provider` from `standard_logging_object` or `litellm_params` and pass them into `UserAPIKeyLabelValues`.

`v1.104.0` already has `api_base` **and** `api_provider` on deployment metrics (`litellm_deployment_state`, `litellm_deployment_total_requests`, `litellm_deployment_success_responses`, `litellm_deployment_failure_responses`, `litellm_deployment_cooled_down`, `litellm_deployment_latency_per_output_token`, TPM/RPM limits, overhead). It also already has them on `litellm_remaining_requests_metric` / `litellm_remaining_tokens_metric`.

On `v1.104.0` we still added:

- `api_base` on request, spend, token, latency, queue time, proxy, cache, and managed-batch metrics that did not have it
- `team` / `team_alias` on `litellm_remaining_requests_metric` and `litellm_remaining_tokens_metric` (those gauges already receive team from the success-event enum)
- `api_provider` + `api_base` on `litellm_deployment_successful_fallbacks` (failed fallbacks alias that list)

**Do not append a label a metric already has.** prometheus-client 0.20 accepts duplicate `labelnames` at Gauge construction, then `.labels(**kwargs)` raises `ValueError: Incorrect label names` (kwargs are unique keys). That broke `set_llm_deployment_success_metrics` in production on `1.98.0`.

**Do not drop upstream labels while porting.** `v1.104.0` added `model_group` on several deployment metrics. Keep those. Only add labels that are still missing.

Adding labels creates new Prometheus series. Old series without `api_base` stop updating. Grafana that filters by `api_base` needs this.

### 4. Bedrock inline guardrail cost

Our Haiku deployments pass `guardrailConfig` (with `trace: enabled_full`) straight to the Bedrock call instead of using a proxy guardrail hook. Upstream only prices hook-based guardrails, so the inline guardrail (AWS bills it separately, ~$1.1k/week) was logged at $0.

- `litellm/litellm_core_utils/llm_cost_calc/guardrail_cost.py` — `bedrock_inline_guardrail_usage_units` sums `trace.guardrail.inputAssessment` + every `outputAssessments` entry's `invocationMetrics.usage`; `bedrock_inline_guardrail_cost` prices it with the existing `bedrock/guardrails` entry
- `litellm/cost_calculator.py` → `_store_cost_breakdown_in_logging_obj` → `Logging.set_cost_breakdown` (`litellm_logging.py`), plus the `CostBreakdown.bedrock_inline_guardrail_cost` key (`types/utils.py`) — **report-only**: stored as `cost_breakdown.bedrock_inline_guardrail_cost` (SpendLogs `metadata`), deliberately **not** added to `total_cost`, `response_cost`, SpendLogs `spend`, budgets, or Prometheus spend. True per-call cost = `spend + bedrock_inline_guardrail_cost`
- Tests: `tests/unit/litellm_core_utils/llm_cost_calc/test_guardrail_cost.py` (`test_bedrock_inline_guardrail_*`, `test_completion_cost_reports_bedrock_inline_guardrail_cost_outside_total`, `test_completion_cost_omits_bedrock_inline_guardrail_cost_without_trace`)

Non-streaming only: on streams the trace rides the last chunk's `provider_specific_fields`. None of our guardrail callers stream today.

### 5. Transcription provider for OpenAI-compatible STT

`OpenAIAudioTranscription` hardcoded `custom_llm_provider="openai"` in `_hidden_params`, so OpenAI-compatible providers (e.g. groq) were priced as OpenAI and often logged at $0.

- `litellm/llms/openai/transcriptions/handler.py` — `audio_transcriptions` / `async_audio_transcriptions` take `custom_llm_provider` (default `"openai"`) and put it in `hidden_params`
- `litellm/main.py` — `transcription()` passes `custom_llm_provider` to the handler
- Tests: `tests/unit/llms/openai/transcriptions/test_openai_transcriptions_handler.py`

### 6. Fish Audio speech-to-text provider — `fish_audio/transcribe-2-pro`

Native transcription provider, so `/v1/audio/transcriptions` and cost logging work like any other STT model. Fish is not an upstream provider.

- `litellm/llms/fish_audio/` — `audio_transcription/transformation.py` (`FishAudioAudioTranscriptionConfig`), `common_utils.py`
- `litellm/types/utils.py` — `LlmProviders.FISH_AUDIO`
- `litellm/utils.py` — `ProviderConfigManager.get_provider_audio_transcription_config`
- `litellm/litellm_core_utils/get_supported_openai_params.py` — transcription branch
- `tests/test_litellm/proxy/public_endpoints/test_public_endpoints.py` — `fish_audio` in `ADD_MODEL_UNLISTED_PROVIDERS` (configured in YAML, not the admin UI)
- Tests: `tests/unit/llms/fish_audio/audio_transcription/test_fish_audio_audio_transcription_transformation.py`

Env: `FISH_AUDIO_API_KEY` (or `api_key` in the model's `litellm_params`).

Fish selects the model from a `model` HTTP header, not the body. A missing or misspelled value is silently billed as the deprecated `transcribe-1`. The adapter sends `diarize=false` and `tag_audio_events=false` so `text` has no `<|speaker:N|>` markers or `[laughter]` cues. Only `language` is a supported OpenAI param: `response_format` or `prompt` raise `UnsupportedParamsError` (no `drop_params` in our proxy).

### 7. Reson8 speech-to-text provider — `reson8/rumble-2`

Native transcription provider, same shape as Fish (section 6). Reson8 is not an upstream provider.

- `litellm/llms/reson8/` — `audio_transcription/transformation.py` (`Reson8AudioTranscriptionConfig`), `common_utils.py`
- `litellm/types/utils.py` — `LlmProviders.RESON8`
- `litellm/utils.py` — `ProviderConfigManager.get_provider_audio_transcription_config`
- `litellm/litellm_core_utils/get_supported_openai_params.py` — transcription branch
- `tests/test_litellm/proxy/public_endpoints/test_public_endpoints.py` — `reson8` in `ADD_MODEL_UNLISTED_PROVIDERS`
- Tests: `tests/unit/llms/reson8/audio_transcription/test_reson8_audio_transcription_transformation.py`

Env: `RESON8_API_KEY` (or `api_key` in the model's `litellm_params`).

The body is the raw audio bytes (`application/octet-stream`); model and options go in the query string. Auth is `Authorization: ApiKey <key>`, not `Bearer`. Reson8 returns no duration unless `include_timestamps=true`, so LiteLLM prices by the duration `soundfile` reads from the file: MP3 works, M4A/AAC logs $0 (pinned by a test). Only `language` is a supported OpenAI param.

### 8. Cartesia speech-to-text provider — `cartesia/ink-whisper`

Native transcription provider, same shape as Fish (section 6). Cartesia is not an upstream provider.

- `litellm/llms/cartesia/` — `audio_transcription/transformation.py` (`CartesiaAudioTranscriptionConfig`), `common_utils.py`
- `litellm/types/utils.py` — `LlmProviders.CARTESIA`
- `litellm/utils.py` — `ProviderConfigManager.get_provider_audio_transcription_config`
- `litellm/litellm_core_utils/get_supported_openai_params.py` — transcription branch
- `tests/test_litellm/proxy/public_endpoints/test_public_endpoints.py` — `cartesia` in `ADD_MODEL_UNLISTED_PROVIDERS`
- Tests: `tests/unit/llms/cartesia/audio_transcription/test_cartesia_audio_transcription_transformation.py`

Env: `CARTESIA_API_KEY` (or `api_key` in the model's `litellm_params`).

Batch `/stt` only runs `ink-whisper`; `ink-2` is WebSocket-only. Multipart `file` + `model` + `language`, `Authorization: Bearer`, and a required `Cartesia-Version: 2026-08-14` header. Cartesia returns `duration`, so cost works for M4A too. The returned `language` is the one sent (default `en`), not a detected one. Only `language` is a supported OpenAI param.

## What we do **not** keep

- Generic pass-through YAML extras (`os.environ/` on `target` / `default_query_params`, YAML `custom_llm_provider`, multipart query-merge fix). SpeechAce does not use them.
- Blind cherry-pick of `1-87-4-speechace` or `1-98-0` onto a new tag. `pass_through_endpoints.py`, TTS, and `all_litellm_params` have been rewritten.
- The `client_side_timeout` entry that `1-98-0` added to the old `all_litellm_params` tuple. `v1.104.0` already strips that marker before the provider call (`OWNED_KWARG_NAMES`). Re-check on the next tag; do not add it again if upstream owns it.

## How to bump next time

```text
1. git fetch upstream tag v1.XX.Y --no-tags
   (a full `git fetch upstream --tags` is slow on this repo)
2. git checkout -b 1-XX-Y v1.XX.Y
3. Copy the Loora-only files from the previous branch (do not replay old commits):
   - litellm/proxy/pass_through_endpoints/speechace_connector.py
   - litellm/types/llms/elevenlabs.py
   - litellm/llms/fish_audio/ and tests/unit/llms/fish_audio/
   - litellm/llms/reson8/ and tests/unit/llms/reson8/
   - litellm/llms/cartesia/ and tests/unit/llms/cartesia/
   - tests/test_litellm/proxy/pass_through_endpoints/test_speechace_connector.py
   - tests/test_litellm/llms/elevenlabs/test_elevenlabs_text_to_speech_transformation.py
   - tests/test_litellm/integrations/test_prometheus_tts_api_provider.py
4. Re-apply the edits in sections 1–3 against the new code. Diff
   PrometheusMetricLabels vs the new tag first. Only add labels we still
   need. Never duplicate api_base / api_provider. Never remove a label
   upstream added.
5. If text_to_speech_handler calls set_provider_response_headers_in_hidden_params,
   skip that call when the response is a dict.
6. Re-check SpeechAce private helper signatures.
7. Run:
   - tests/test_litellm/proxy/pass_through_endpoints/test_speechace_connector.py
   - tests/test_litellm/llms/elevenlabs/test_elevenlabs_text_to_speech_transformation.py
   - tests/test_litellm/integrations/test_prometheus_tts_api_provider.py
   - tests/unit/integrations/test_prometheus_labels.py
     (test_prometheus_metric_label_lists_have_no_duplicates,
      test_set_deployment_healthy_accepts_standard_labels)
   - tests/unit/litellm_core_utils/test_litellm_logging.py::test_update_environment_variables_syncs_custom_llm_provider_into_litellm_params
   - tests/unit/litellm_core_utils/llm_cost_calc/test_guardrail_cost.py
   - tests/unit/llms/openai/transcriptions/test_openai_transcriptions_handler.py
   - tests/unit/llms/fish_audio/
   - tests/unit/llms/reson8/
   - tests/unit/llms/cartesia/
```

`v1.104.0` moved a lot of tests from `tests/test_litellm/` to `tests/unit/`. The Loora tests above still live under `tests/test_litellm/` and pytest collects both.

## Deploy config (outside this repo)

- `loora-k8s-deployments` — SpeechAce env + ElevenLabs model list. Point the image at the new fork tag after this branch is built.
- Prometheus: `custom_prometheus_metadata_labels: [metadata.service, metadata.module, metadata.prompt]`
- Alerts: `loora-k8s-deployments/.../alertmanager-rules/rules/litellm-alerts.yaml`
