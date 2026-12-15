# Loora LiteLLM fork — drop this into chat on the next upgrade

This file is the handoff for the next LiteLLM bump. Attach it instead of re-researching the fork.

## Current branch

- Branch: `1-108-31` (same convention as `1-108-8`, `1-104-2`, `1-104-0`, `1-98-0`, `1-87-4`)
- Upstream tag: `v1.108.31` (`BerriAI/litellm`, `lts/1.108.x` line)
- Fork remote: `origin` = `Loora-ai/litellm`

Previous branches: `1-108-8` on `v1.108.8`, `1-104-2` on `v1.104.2`.

`v1.108.31` descends from `v1.108.8` on `lts/1.108.x`, and `1-108-8` is a single fork commit on `v1.108.8`, so `1-108-31` is `git cherry-pick -x origin/1-108-8` on `v1.108.31`. Three files conflicted: `types/llms/elevenlabs.py` (upstream added realtime STT types; both kept), the transcription handler (upstreamed, see section 5) and the tail of `test_litellm_logging.py` (both sides appended tests).

`v1.104.x` is a stable backport line, **not** an ancestor of `v1.108.8` (merge base is ~65 commits behind `v1.104.2`, ~1.9k behind `v1.108.8`). `1-108-8` was still built with `git diff v1.104.2 origin/1-104-2 -- . ':!poetry.lock' | git apply --3way` on `v1.108.8`: six files conflicted, all trivial except the Bedrock guardrail cost (section 4), which upstream replaced.

Do not carry `poetry.lock`. `1-104-2` committed one by accident; upstream and the Docker build use `uv.lock`.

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

Upstream errors are mapped in `_speechace_http_exception`: SpeechAce's own 4xx/5xx pass through, `httpx.TimeoutException` → 504, other `httpx.TransportError` → 502 (timeout is `SPEECHACE_TIMEOUT_SECONDS = 10`). Do not let a raw httpx error escape: the proxy's catch-all handler treats httpx transport errors as Prisma outages and returns 503 "Database unavailable" (seen in prod on `1-108-31`, ~40–65 SpeechAce read timeouts/day out of ~600k calls). Test: `test_speechace_score_maps_transport_errors_to_gateway_errors`.

Auth must **not** read the multipart body (audio is streamed upstream). Logging/metrics run after the response. `custom_llm_provider="speechace"` is set on `litellm_params` for Prometheus. `x-litellm-metadata` is merged in the connector (not via generic pass-through).

**Upgrade risk:** this file calls proxy auth internals (`user_api_key_auth_builder`, `run_centralized_common_checks`, `_ensure_parent_otel_span_on_request_state`) and `HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint` / `get_merged_query_parameters` / `get_response_headers`. Re-check signatures before copying the file. `v1.108.x` made the first three public and kept the old `_`-prefixed names only as aliases; `1-108-8` switched to the public names (connector and the test's `patch` targets).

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

### 4. Bedrock inline guardrail cost — upstream now, kept report-only

Our Haiku deployments pass `guardrailConfig` (with `trace: enabled_full`) straight to the Bedrock call instead of using a proxy guardrail hook. AWS bills that guardrail separately (~$1.1k/week).

Up to `1-104-2` we priced it ourselves (`bedrock_inline_guardrail_cost`, stored in `cost_breakdown`). `v1.108.x` ships this natively ([BerriAI/litellm#48278](https://github.com/BerriAI/litellm/pull/48278)): `Logging.record_native_bedrock_guardrail` → `native_bedrock_guardrail_information` records a `standard_logging_guardrail_information` entry for Converse, Invoke, streaming, and pass-through, and skips cache hits. Our implementation is **removed**. Keeping both would double count.

Upstream adds that entry **into spend** (SpendLogs `spend`, budgets, Prometheus spend, `x-litellm-response-cost`). We keep it **report-only**, and keep writing the old `cost_breakdown` key so downstream doesn't change:

- `litellm/litellm_core_utils/llm_cost_calc/guardrail_cost.py`
  - `native_bedrock_guardrail_information` returns `"guardrail_cost_in_spend": False` (same flag Azure Prompt Shield uses). `guardrail_cost` / `guardrail_usage` stay on the entry. True per-call cost = `spend + guardrail_cost`
  - `cost_breakdown_with_bedrock_inline_guardrail` sums report-only `bedrock` entries into `cost_breakdown["bedrock_inline_guardrail_cost"]` (never into `total_cost`)
- `litellm/litellm_core_utils/litellm_logging.py` — `get_standard_logging_object_payload` wraps upstream's `cost_breakdown_with_guardrail(...)` call with it
- `litellm/types/utils.py` — `CostBreakdown.bedrock_inline_guardrail_cost`
- Tests: `test_native_trace_sums_every_assessment_and_prices_it_like_the_proxy_guardrail`, `test_bedrock_inline_guardrail_cost_*` (`tests/unit/litellm_core_utils/llm_cost_calc/test_guardrail_cost.py`), `test_native_bedrock_guardrail_cost_lands_in_cost_breakdown_without_changing_spend` (`tests/unit/litellm_core_utils/test_litellm_logging.py`), `tests/integration/providers/test_bedrock_native_guardrail_trace_spend.py`

Why the key matters: `loora-litellm-spend-logs-cdc` (`SpendLogsCdcJob.kt`) reads `$.cost_breakdown.bedrock_inline_guardrail_cost` as `bedrock_guardrail_cost`, and loora-datalake dbt (`stg_litellm_spend_logs`, `fct_litellm_spend_hourly.guardrail_spend`) builds on it. The same number is also at `metadata.guardrail_information[].guardrail_cost` (`guardrail_provider = "bedrock"`) if you ever want to drop the shim and move CDC to upstream's field.

To bill it into spend instead: delete the `guardrail_cost_in_spend` line (the shim then writes nothing, so CDC must move to `guardrail_cost` / `guardrail_information`) and revert the test edits.

### 5. Transcription provider for OpenAI-compatible STT

**Upstreamed in `v1.108.31`** (`cb033385db4`, "bill OpenAI-compatible transcription from its provider's price row"). We no longer patch `litellm/llms/openai/transcriptions/handler.py` or its test; take upstream's version on conflict.

The bug was: `OpenAIAudioTranscription` hardcoded `custom_llm_provider="openai"` in `_hidden_params`, so OpenAI-compatible providers (e.g. groq) were priced as OpenAI and often logged at $0. Upstream's `tests/unit/llms/openai/transcriptions/test_openai_transcriptions_handler.py` covers it.

What is still ours: `transcription()` in `litellm/main.py` puts `custom_llm_provider` into `litellm_params` for the Prometheus `api_provider` label (same as `speech()`).

### 6. OpenTelemetry on binary speech responses

Added on `1-108-31` (`13c6ce08de5`). Without it, every `/v1/audio/speech` call that returns audio logs `OpenTelemetry logging error in set_attributes 'HttpxBinaryResponseContent' object has no attribute 'get'`. When that happens, the span loses `gen_ai.request.model`, `gen_ai.response.id`, the operation name and the request ID, and the proxy counts a callback failure. This was ~450/h per proxy in prod.

- `litellm/integrations/opentelemetry.py` — in `set_attributes`, right after the `standard_logging_payload is None` check, set `response_obj = None` when it has no callable `.get` (binary audio has no id, model, usage or choices). Request-side attributes still come from `standard_logging_payload`.
- Test: `test_v1_binary_speech_response_keeps_span_attributes` in `tests/unit/integrations/test_opentelemetry.py`

Upstream fixed this inside the big typing refactor ([BerriAI/litellm#49986](https://github.com/BerriAI/litellm/pull/49986), `_response_field` helpers), which is not on `lts/1.108.x`. On a tag that has it, drop our three lines and keep the test if it still passes.

### 7. Prometheus cooldown metric with custom metadata labels

Added on `1-108-31`. `PrometheusMetricLabels.get_labels` appends `custom_prometheus_metadata_labels` (we set three, see Deploy config) to every metric, so `litellm_deployment_cooled_down` has 8 label names. `increment_deployment_cooled_down` passed its 5 values positionally, so every router cooldown logged `ValueError: Incorrect label count` from `router_cooldown_event_callback` and the counter never moved. `v1.104.2` has the same bug.

- `litellm/integrations/prometheus.py` — `increment_deployment_cooled_down` builds labels with `prometheus_label_factory(...)` and calls `.labels(**_labels)` (unset custom labels become `"None"`, like every other metric)
- Tests: `test_increment_deployment_cooled_down_with_custom_metadata_labels` (real counter, our three labels) and the kwargs assertion in `test_increment_deployment_cooled_down`, both in `tests/unit/enterprise/enterprise_callbacks/test_prometheus_logging_callbacks.py`

Upstream `main` has the identical change. On a tag that has it, take upstream's version and keep the test.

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
   - tests/test_litellm/proxy/pass_through_endpoints/test_speechace_connector.py
   - tests/test_litellm/llms/elevenlabs/test_elevenlabs_text_to_speech_transformation.py
   - tests/test_litellm/integrations/test_prometheus_tts_api_provider.py
4. Re-apply the edits in sections 1–3, the main.py line in section 5, the one-line report-only
   flag from section 4, the OTEL guard in section 6 (skip if upstream has
   `_response_field`), and the cooldown metric fix in section 7 (skip if
   upstream already uses prometheus_label_factory there), against the new code. Diff
   PrometheusMetricLabels vs the new tag first. Only add labels we still
   need. Never duplicate api_base / api_provider. Never remove a label
   upstream added.
5. If text_to_speech_handler calls set_provider_response_headers_in_hidden_params,
   skip that call when the response is a dict.
6. Re-check SpeechAce private helper signatures.
   Check names our edits use still exist upstream. `proxy_server.py` does
   `from litellm.proxy._types import *`, which disables ruff's undefined-name
   check (F821), so a removed import is invisible to the repo's lint config:
     git diff --name-only -z v1.XX.Y -- 'litellm/*.py' | xargs -0 \
       uv run --frozen --no-sync ruff check --isolated --select F821,F405
   Any hit on a line we added is a bug. `1-108-31` shipped `ORJSONResponse`
   (removed upstream in favour of `MeteorJSONResponse`) and 500'd every
   ElevenLabs with_timestamps speech call.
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
   - tests/unit/integrations/test_opentelemetry.py::test_v1_binary_speech_response_keeps_span_attributes
   - tests/unit/enterprise/enterprise_callbacks/test_prometheus_logging_callbacks.py -k increment_deployment_cooled_down
     (7 other tests in that file already fail on 1-108-31 before this fix; compare against the branch, not zero)
   Then the upstream suites around our edits:
   - tests/unit/integrations/ -k prometheus
   - tests/unit/llms/elevenlabs, tests/unit/proxy/proxy_server/test_routes_audio.py,
     tests/unit/proxy/test_audio_speech_prometheus_hooks.py
   - tests/unit/litellm_core_utils/test_litellm_logging.py
   - tests/unit/integrations/test_opentelemetry.py, tests/unit/integrations/otel
```

Env: `uv sync --frozen --group proxy-dev --extra proxy`. Without `prisma generate`, `test_prometheus_user_team_metrics.py::...test_initialize_counts_total_and_active_users` fails locally on `cannot import name 'Json' from 'prisma'`; that is environmental.

`v1.104.0` moved a lot of tests from `tests/test_litellm/` to `tests/unit/`. The Loora tests above still live under `tests/test_litellm/` and pytest collects both.

## Deploy config (outside this repo)

- `loora-k8s-deployments` — SpeechAce env + ElevenLabs model list. Point the image at the new fork tag after this branch is built.
- Prometheus: `custom_prometheus_metadata_labels: [metadata.service, metadata.module, metadata.prompt]`
- Alerts: `loora-k8s-deployments/.../alertmanager-rules/rules/litellm-alerts.yaml`
