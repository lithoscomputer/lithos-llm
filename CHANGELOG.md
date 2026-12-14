# Changelog

All notable changes to `lithos-llm` will be documented in this file.

This project follows [Semantic Versioning](https://semver.org/).

## Unreleased

- OpenRouter gains DeepSeek V4.1 Flash 1214 (`deepseek-v4.1-flash-1214`,
  wire id `deepseek/deepseek-v4.1-flash-1214`), DeepSeek's December 14
  checkpoint, at OpenRouter's listed $0.15/$0.60 per million tokens with
  cache reads at $0.003. It takes no aliases: `deepseek-v4.1-flash` stays the
  October 17 checkpoint that Venice and Particle serve. Live probes and 19
  recorded E2E cells confirm its listed capabilities: forced tool choice,
  JSON Schema output, sampling, image input, and efforts low, high, and max.

- The built-in catalog adds Claude Mythos 5.2 (`claude-mythos-5.2`) to the
  `anthropic` provider: Fable 5.2's limits, capabilities, and prices, fast
  mode included, for organizations Anthropic has verified. It takes no
  aliases, so `fable` still resolves to Fable 5.2.

- The Venice rows take Venice's live listing of 2026-12-11. Gemini 4 Carbon
  and Argon rise to $5/$25 per million tokens from $2.50/$12.50. Claude Fable
  5, Opus 5.5, Opus 5, and Opus 4.8, GPT-6 Sol and Luna, GPT-5.6 Sol, Terra,
  and Luna, and GPT-5.5 fall to Anthropic's and OpenAI's own rates, and
  DeepSeek V4 Flash to $0.13/$0.26. Grok 4.6, GPT-5.6, and GPT-5.5 gain the
  long-context rates Venice lists above 200,000 and 272,000 input tokens.

- `CatalogProvider::error_from_response` classifies an HTTP error response
  a caller read itself, such as a proxy deciding whether to fail over, into
  the `Error` the client reports for it: its kind (`RateLimit`,
  `QuotaExceeded`, `Server`, and the rest), retry classification, and the
  provider's advised wait from `Retry-After` or, for a 429 without one, the
  rate-limit reset headers. The client's own error path now goes through it.

- The `astra` and `gpt-astra` aliases move to GPT-6.3 Astra, which OpenAI's
  models page now names its flagship. OpenRouter gains a `gpt-6.3-astra`
  row at its listed rates, the same as GPT-6.2 Astra's, so the aliases name
  the same model there too. `gpt-6.2-astra` keeps its id.

- OpenAI's `gpt-5.6-sol` takes OpenAI's current rates: $5/$30 per million
  tokens, from $4/$20, with the cache, long-context, fast, and Flex rates
  scaled to match. `claude-opus-4.8` no longer claims fast mode or carries
  fast rates, because Anthropic's fast mode page lists only Fable 5.2, Mythos
  5.2, Opus 5.5, and Opus 5. A fast request to Opus 4.8 now fails before
  sending, as it does for other models without fast mode.

- GPT-6.3 Astra (`gpt-6.3-astra`) joins the built-in catalog on OpenAI, at
  GPT-6.2 Astra's rates ($8/$40, 2x/1.5x above 272K input tokens) and with
  fast mode but neither Ultrafast nor Flex, from its model and pricing pages
  on 2026-12-12. Nothing was probed live, so it has an E2E catalog row but no
  cells, and it is not on the Codex seat until its availability there is
  verified. The `astra` and `gpt-astra` aliases stay on GPT-6.2 Astra.

- `credentials::AnthropicFederation` authenticates to Anthropic through
  workload identity federation. It gets a JWT from an `IdentityTokenSource`
  for each exchange (`IdentityTokenFile` rereads a file, such as a
  Kubernetes projected token), exchanges it at the provider's
  `/v1/oauth/token` with the `jwt-bearer` grant, and supplies the access
  token as a bearer credential. The token is cached. A caller refreshes it
  from two minutes before expiry and stops sending it 30 seconds before,
  and a failed refresh is not retried for five seconds. It answers only for
  `anthropic`, so it chains in front of other stores. The `runtime` feature
  now enables Tokio's `fs` feature.

- A `header` auth scheme can set `accepts_bearer = true` to also take a
  bearer credential, sent as `authorization: Bearer`. The built-in
  `anthropic` provider sets it, so `Credentials::bearer` works there, as an
  Anthropic workload identity federation access token needs; an API key
  still goes in `x-api-key`. `AuthScheme::Header` gains the
  `accepts_bearer` field, which breaks code that builds or matches it
  exhaustively.

- `lithos_llm::credentials::async_trait` re-exports the attribute that
  `CredentialProvider` implementations need, so an application implements
  the trait without depending on `async-trait` itself.

- The built-in catalog adds Particle AI as the `particle` provider, on the
  `openai-chat` codec with `PARTICLE_API_KEY`: its own Particle-1
  (`particle-1`) and its hosted DeepSeek V4.1 Flash, Kimi K3.1 Pro, and GLM
  5.3 Flash under the ids the other providers' rows use. Every row reasons by
  default, takes low, high, and max effort, routes caching by
  `prompt_cache_key`, and claims JSON mode but not JSON Schema, which
  Particle accepts without guaranteeing conformance. Particle reports no
  in-band cost, so the rows' rates, from Particle's live model listing,
  price every response; its documentation says off-peak responses cost half
  that. Priority 32, below Venice's 35, keeps the shared
  models on Venice first. Particle's WebSocket-only Responses API is not
  listed. The E2E suite gains a `particle` module, a ninth twin proxy, and a
  committed recording.

- A 429 that sends no `Retry-After` now advises the wait until its spent
  rate-limit allowance resets, so `RetryMiddleware` waits for the reset
  instead of backing off for milliseconds. The wait is the latest reset among
  the allowances the response reports as spent (`remaining` of 0), read from
  the `x-ratelimit-reset-*` and `anthropic-ratelimit-*-reset` headers; a
  response that reports no spent allowance advises nothing. The headers may
  be Go durations (OpenAI), RFC 3339 instants (Anthropic), epoch milliseconds
  (Venice's per-minute limits), epoch seconds, or seconds to wait. An
  absolute reset is measured against the response's `Date` header, so a
  skewed local clock does not change the wait. The wait is
  `Error::retry_after`, and the 60-second `Retry-After` cap applies to it: a
  reset further away ends the retries.

- `RetryPolicy` budgets attempts separately for failures that advise a wait
  it follows (a `Retry-After` or rate-limit reset within the cap) and for
  failures it computes the backoff for. `max_attempts` now covers only the
  second kind; the new `max_advised_attempts` covers the first and defaults
  to 30, so a request the provider keeps throttling is sent up to 30 times,
  each after the advised wait, where it was sent `max_attempts` times before.
  Set both to 1 to send each request once. `RetryPolicy::next_delay` takes
  the count of failures that spend the same budget, and the new
  `RetryPolicy::advised_wait` says which budget a failure spends. A loop that
  passes its total attempt count stops no later than the middleware would,
  and it too now follows advised waits up to `max_advised_attempts`.

- The built-in catalog adds Grok 4.7 (`grok-4.7`, Venice's `grok-4-7`) to
  Venice, from Venice's live model listing on 2026-11-30. `grok` still names
  Grok 4.6.

- The built-in catalog adds Muse Wonder (`muse-wonder-1.0`, Venice's
  `muse-wonder`) to Venice, from Venice's live model listing on 2026-11-30.

- The built-in catalog adds Gemini 4 Carbon, Argon, Neon, and Hydrogen
  (`gemini-4-carbon`, `gemini-4-argon`, `gemini-4-neon`,
  `gemini-4-hydrogen`) to Venice, from Venice's live model listing and one
  live call each on 2026-11-26. Venice labels them `anonymized`.

- `wire::openai_responses` reads Venice's Responses bodies for models it
  serves by translating Chat Completions, which failed to parse before, so
  their outcome had no usage or cost. `SummaryPart::Plain` holds a reasoning
  summary written as a bare string, and `Usage::input_tokens_details` and
  `Usage::output_tokens_details` are now `Field`s, because Venice omits the
  first. Read them with `as_option()`.

- The built-in catalog adds Kimi K3.1 Pro (`kimi-k3.1-pro`), DeepSeek V4.1
  Flash (`deepseek-v4.1-flash`, Venice's `deepseek-v4-1-flash-1017`), and
  GLM 5.3 Flash (`glm-5.3-flash`) to Venice, from Venice's live model listing
  on 2026-11-26. Existing aliases, such as `kimi` and `deepseek`, do not move.

- A line's unversioned aliases now name the newest generally available model
  of that line in the built-in catalog: `fable` and `claude-fable` name
  Claude Fable 5.2 (was Fable 5), `sonnet` and `claude-sonnet` Sonnet 5.5
  (was Sonnet 5), `haiku` and `claude-haiku` Haiku 5.5 (was Haiku 4.5),
  `astra` and `gpt-astra` GPT-6.2 Astra (was GPT-6 Astra), `sol` and
  `gpt-sol` GPT-6.2 Sol (was GPT-5.6 Sol), `terra` and `gpt-terra` GPT-6.1
  Terra (was GPT-5.6 Terra), and `luna` and `gpt-luna` GPT-6 Luna (was
  GPT-5.6 Luna). An alias names one model on every provider: a provider
  without the newest model, such as `vercel` for Fable 5.2 or `openai-codex`
  for GPT-6.2 Sol, no longer carries the alias. Versioned ids and aliases,
  such as `claude-fable-5`, `claude-haiku-4-5`, `gpt-5.6`, and `gpt-6`, are
  unchanged.

- `wire::Outcome` reads how a response ended, which model served it, and what
  it was billed for. Each format's `Response::outcome()` builds one, and
  `StreamEvent::fold_into` folds a stream into one event by event. It
  reports the served model, the provider's stop reason and the normalized
  `FinishReason`, a `Refusal` with its category and explanation, each
  server-side `Fallback`, an `InBandError` from a stream or a failed
  response, the served tier as a `ServedTier`, the provider's own charge,
  and each billed `Pass`. `Offering::estimate_outcome_cost` prices the
  passes at the rates of the model that ran each, on the offering's provider
  and at the served tier, and prices nothing when a pass's model has no rates
  for the served speed: an Anthropic fallback bills the declined attempt
  and the answer separately, a compaction pass is billed beside the message,
  and a refusal before any output costs nothing unless its category is
  `bio`, `frontier_llm`, or `reasoning_extraction`, as Anthropic bills.
  `CatalogProvider::served_offering` finds the offering a response's `model`
  names, a dated snapshot such as `gpt-6-luna-2026-10-01` included.

- Provider-reported costs follow OpenRouter's and Venice's billing. A Chat
  Completions response from OpenRouter on the caller's own key
  (`usage.is_byok`) now costs `usage.cost` plus
  `usage.cost_details.upstream_inference_cost`, OpenRouter's fee plus the
  provider's charge, and Venice's `cost.diem` is now counted at one dollar
  beside `cost.usd`. `Response::cost` was OpenRouter's fee alone, and Venice's
  dollars alone.

- The `wire` types name the fields that report refusals, fallbacks, and the
  passes a request was billed for, which were kept in `extra`.
  `anthropic_messages` has `StopDetails` (`type`, `category`,
  `explanation`, `recommended_model`) as `stop_details` on `Response` and
  `MessageDeltaFields`; a `fallback` content block,
  `ContentBlock::Fallback(FallbackBlock)`, which was `Unknown`; and
  `iterations` on `Usage` and `DeltaUsage`, each an `Iteration` with its
  `type`, optional `model`, and its own `Usage`, which server-side fallback
  and compaction report and the top-level counters leave out.
  `openai_responses::Response` has `error` (`ResponseError`) and
  `incomplete_details` (`IncompleteDetails`), and `openai_chat`'s `Message`
  and `Delta` have `refusal`. Serialized JSON is unchanged. A known field
  that no longer matches its type, such as a `fallback` block without `to`,
  is now an error rather than kept in `extra`. These structs built with
  struct literals need the new fields.

- `Speed::Ultrafast` is OpenAI's Ultrafast tier, sent as `service_tier:
  "ultrafast"`, with `SpeedSupport::ultrafast` and `SpeedPricing::ultrafast`.
  GPT-6.2 Astra, GPT-6.2 Sol, GPT-6 Astra, and GPT-6.1 Sol claim and price
  it: 6x Standard, or 3x for the GPT-6.2 models through 2027-02-28. Unlike
  the other speeds, a row that does not claim it does not support it, so a
  request for it fails validation everywhere else; a passthrough model may
  still ask for any speed. `Speed` was already non-exhaustive, but
  `Speed::ALL` is now `[Speed; 4]`, and `SpeedSupport` and `SpeedPricing`
  built with struct literals need the new field. The CLI's capability
  output lists `ultrafast`.

- The GPT-5.5 Pro and GPT-5.4 Pro rows price Flex, which OpenAI's pricing
  page now lists for them; their speed claims are unchanged until a flex
  request is probed.

- Cache writes are priced by lifetime. `TokenCounts::long_cache_write` is
  the share of `cache_write` written with the provider's longer lifetime,
  Anthropic's 1-hour cache and OpenAI's 12-hour cache, and
  `long_cache_write_usd_micros_per_million` on `Pricing`,
  `LongContextPricing`, and `SpeedRates` is its rate. Estimates bill those
  tokens at it: a 1-hour write on Claude Opus 5.5 costs $8 per million
  tokens, not the 5-minute $5. Anthropic usage reads the share from
  `cache_creation.ephemeral_1h_input_tokens`, and Responses usage from
  `input_tokens_details.cache_write_tokens_details.ttl_12h_tokens`; Chat
  Completions reports no split. Anthropic and Bedrock rates without the field
  derive it as 2x input, Anthropic's published premium. Every built-in
  Anthropic row and every OpenAI row that prices cache writes carries it.
  `TokenCounts::total` is unchanged, since the share is not a sixth bucket,
  and serialized counts omit it when zero. `TokenCounts`, `Pricing`,
  `LongContextPricing`, and `SpeedRates` built with struct literals need the
  new field; `TokenCounts::with_long_cache_write` sets it.

- `Pricing::for_request` selects the rates for a prompt length and speed,
  and `LongContextPricing::scales_speeds` marks a long-context tier whose
  premium also applies at a priced speed. Cost estimates use it. OpenAI
  prices Fast and Flex above 272K input tokens at the speed's rate times the
  standard long-context premium, so a Fast request over 272K input tokens on
  GPT-6 Sol now costs $8 per million input tokens and $30 per million output
  tokens, not the $4 and $20 short-context Fast rates the catalog charged.
  Every built-in OpenAI long-context tier sets it. A tier without it keeps
  the old behavior, in which a speed's rates apply across the whole prompt,
  as Anthropic's fast mode does. A `LongContextPricing` built with a struct
  literal needs the new field.

- Each `wire` format's `Usage` has `token_counts()`, which returns the
  `TokenCounts` the client would report for it: five disjoint buckets that
  `Offering::estimate_cost` prices. It runs the codecs' own normalization,
  which now lives in the `wire` modules, so a proxy that reads usage off a
  response or stream counts tokens as the client does. Chat Completions and
  Responses counters include their details, so cached, cache-write, and
  reasoning tokens come out of the totals; Chat also reads the flat spellings
  in `extra`, such as DeepSeek's `prompt_cache_hit_tokens`. Anthropic
  counters are already disjoint, and a stream splits them between
  `message_start` and `message_delta`: `anthropic_messages::DeltaUsage::fold_into`
  folds each delta into the start's counts, replacing every counter it
  restates. The client's decoding is unchanged.

- `Catalog::selector_matches` returns what `offerings_matching` returns, in
  the same order, with a new `catalog::SelectorMatch` for each offering: how
  the selector named it. The kinds are `ProviderQualified`
  (`anthropic/claude-opus-5-5`), `ProviderAliasQualified`
  (`claude/claude-opus-5-5`, through Anthropic's alias), `Id`, `Alias`, and
  `WireId`, declared and ordered as the lookup ranks them, so the first
  entry's kind is the best match. A caller that accepts only provider ids as
  qualifiers skips `ProviderAliasQualified` entries. `offerings_matching` is
  unchanged.

- The built-in `openai` provider now lists `openai-chat` after
  `openai-responses`, so `CatalogProvider::endpoints` gives
  `https://api.openai.com/v1/chat/completions` for Chat Completions. OpenAI's
  model pages list Chat Completions for every built-in row except
  `gpt-5.5-pro` and `gpt-5.4-pro`, which are Responses only, so those two
  rows narrow `codecs` to `["openai-responses"]` and every other row's
  `CatalogModel::codecs()` includes Chat. Responses comes first, so the
  client still sends every OpenAI call through Responses. No Chat
  Completions exchange with OpenAI is recorded.

- `ConventionalCredentials` treats a secret whose value is empty or only
  whitespace, such as `OPENROUTER_API_KEY=`, as unset, from the process
  environment and from a `with_lookup` store alike. Such a provider now
  fails with `CredentialError::MissingSecret`, so `is_not_configured()` is
  true and `readiness` leaves it out, instead of resolving credentials with
  an empty key. A blank preferred name falls through to its fallback, such
  as `KIMI_API_KEY` for Moonshot, and Modal is not configured when either of
  its two secrets is blank. A non-blank value is still sent exactly as
  stored.

- `CatalogProvider::default_http_headers()` returns the provider's catalog
  `default_headers` as a `HeaderMap`, converted the way the client converts
  them for a request. The values are not secrets, so none is marked
  sensitive. A caller that makes its own requests, such as a proxy, no longer
  converts the string map itself; an invalid name or value is an
  `ErrorKind::Configuration` error, though a built catalog already rejects
  one. Extending the map with `Credentials::http_headers` gives the client's
  precedence, credentials winning a collision. The client builds its default
  headers through the same function, so its behavior is unchanged. The method
  needs the `runtime` feature.

- `Endpoints::inference_path_under(base_url)` returns the part of
  `inference_url` that follows `base_url`: the codec's path without the
  version segment `base_url` already ends with. Under each provider's own
  `base_url`, OpenRouter's Chat Completions, Messages, and
  Responses give `/chat/completions`, `/messages`, and `/responses`, Venice's
  give `/chat/completions` and `/responses`, and Anthropic and OpenAI give
  `/v1/messages` and `/v1/responses`. A caller that replaces the catalog base
  URL with its own in the provider's shape appends this path to it unchanged,
  instead of stripping the base URL off `inference_url`.

- `Catalog::offering(&ProviderId, &ModelId)` returns one provider's offering
  of one canonical model id. It matches canonical ids only: a provider alias
  does not name the provider, and a different model that carries the id as an
  alias is never returned. A disabled provider offers nothing, so it returns
  `None` for one; `Catalog::provider_by_id` still finds the provider.

- `openai_chat::ErrorResponse::with_code`, also reachable through
  `openai_responses::ErrorResponse`, sets the error's `code` to a text code,
  so a proxy writes `{"error": {..., "code": "model_not_found"}}` without
  building the `Field` and `ErrorCode` itself. `ErrorResponse::new` still
  writes `"code": null`.

- The built-in `openrouter` provider now lists `anthropic-messages`, so its
  codecs are `["openai-chat", "openai-responses", "anthropic-messages",
  "systemone"]` and every
  generation row's `CatalogModel::codecs()` includes Messages. OpenRouter
  documents `POST /api/v1/messages` (its "Anthropic Skin") on the same bearer
  key, with no model restriction in the API reference. Messages comes after
  Chat, so the client still sends every OpenRouter completion, stream, and
  token count through Chat Completions, and the Jev rows still evaluate
  through `systemone`. No Messages exchange through OpenRouter is recorded.

- The built-in Venice and OpenRouter providers list the `openai-responses`
  codec after `openai-chat`, so the catalog says they accept the OpenAI
  Responses format, and `CatalogProvider::endpoints` gives
  `https://api.venice.ai/api/v1/responses` and
  `https://openrouter.ai/api/v1/responses`. The client still sends their
  calls through Chat Completions, the first codec listed. Both Responses
  endpoints are stateless, and no E2E cell covers them yet.

- `CatalogProvider::endpoints` returns the new `catalog::Endpoints` for
  Anthropic Messages, OpenAI Responses, and OpenAI Chat Completions: the
  inference path the codec uses on that provider, with its `codec_options`
  applied. `inference_url` joins it to the provider's base URL or a
  replacement for it without repeating a version segment, so OpenRouter's
  `https://openrouter.ai/api/v1` gives
  `https://openrouter.ai/api/v1/chat/completions`. The codecs now take their
  inference paths from the same values, so the URLs they send are unchanged.

- `Catalog::offerings_matching`, and so `is_model_selector` and
  `canonical_model_id`, now find a model by its wire id, bare or prefixed
  with its provider, as `CatalogProvider::model` and the resolver's
  `provider/model` form already do. `claude-opus-5-5` matches Anthropic's and
  Venice's `claude-opus-5.5` rows, after any model named or aliased
  `claude-opus-5-5`, and `anthropic/claude-opus-5-5` names Anthropic's row
  first, ahead of OpenRouter's and Vercel's rows whose wire id is the whole
  string. `CatalogResolver` also resolves a bare wire id, ranked after
  canonical ids and aliases, instead of failing with `ModelNotFound`.

- `Credentials::http_headers(&CatalogProvider)` returns the authentication
  headers the client sends to a provider, such as `authorization: Bearer
  <key>` or `x-api-key`, followed by any extra credential headers, as a
  `HeaderMap` of sensitive values. A caller that makes its own requests, such
  as a proxy, no longer has to copy the scheme-matching rules. The client
  builds its credential headers through the same function, so its behavior is
  unchanged.

- The `wire` module adds error bodies: `anthropic_messages::ErrorResponse`
  for `{"type": "error", "error": {...}}`, and `openai_chat::ErrorResponse`,
  also exported from `openai_responses`, for `{"error": {...}}`. They follow
  the module's lossless rules, and `ErrorResponse::new(kind, message)` builds
  one, so a proxy can render its own errors in the caller's format. The OpenAI
  `new` sets `param` and `code` to `null`, as OpenAI does, and `code` takes
  OpenRouter's numeric status as well as OpenAI's string codes.

- The built-in `anthropic` provider now lists `anthropic-version: 2023-06-01`
  in its `default_headers`, so a caller that reaches the Messages API without
  the codec, such as a proxy, reads the required protocol header from the
  catalog instead of hard-coding it. Requests from the client are unchanged:
  the codec still sends the header for every provider it serves, and the
  catalog's copy replaces it, so it goes out once. No other built-in provider
  has a protocol header that applies to every request it serves.

- Claude Fable 5.2 (`claude-fable-5.2`), Claude Sonnet 5.5
  (`claude-sonnet-5.5`), and Claude Haiku 5.5 (`claude-haiku-5.5`) join the
  built-in catalog on Anthropic, OpenRouter, and Venice, and GPT-6.1 Sol
  (`gpt-6.1-sol`), GPT-6.1 Terra (`gpt-6.1-terra`), GPT-6.2 Astra
  (`gpt-6.2-astra`), and GPT-6.2 Sol (`gpt-6.2-sol`) join it on OpenAI,
  OpenRouter, and Venice. Ids, limits, and rates come from Anthropic's and
  OpenAI's model and pricing pages and from OpenRouter's and Venice's model
  listings. Capability claims follow the closest existing row; Sonnet 5.5,
  like Opus 5.5, claims no forced tool choice, and Haiku 5.5 is priced higher
  above 100,000 input tokens. Nothing was probed live, so the rows have E2E
  catalog rows but no cells yet, and the GPT rows are not on the Codex seat
  until its availability is verified. No alias moves.

- The new `wire` module adds lossless provider-native types for Anthropic
  Messages, OpenAI Responses, and OpenAI Chat Completions: a request, a
  response, and an SSE event payload for each. Serializing a parsed value
  gives back the same JSON value. Unknown fields stay in each object's
  `extra` map, unmodeled block, item, and event types stay in `Unknown`
  variants, and `Field<T>` keeps an absent field apart from a `null` one. The
  client and codecs are unchanged.

- GPT-6 Sol (`gpt-6-sol`) and GPT-6 Luna (`gpt-6-luna`) join the built-in
  catalog on OpenAI, the OpenAI Codex seat, OpenRouter, Vercel, and Venice.
  OpenAI's rates are $2/$10 for Sol and $0.10/$0.50 for Luna, with long-context
  rates above 272K input tokens. OpenRouter and Vercel pass those rates
  through, and Venice charges 1.25x. Both models reject `temperature` and
  `top_p` on OpenAI and take effort `none` through `max` but not `minimal`.
  Forced tool choice works on every route. Tool calls also work above effort
  `none` through the gateways, although the model page limits Chat Completions
  tool calls to effort `none`. The OpenRouter, Vercel, and Venice rows were
  verified live, with E2E cells recorded in append mode. The OpenAI rows come
  from the model pages plus parameter-validation probes only, because the API
  account had no credits, so they have no cells yet, like GPT-6 Astra. The
  Codex rows' cells passed live but could not be recorded: the twin records a
  stream only when the upstream closes it, and the Codex deployment holds it
  open. No aliases move.

- Claude Opus 5.5 joins the built-in catalog as `claude-opus-5.5` on
  Anthropic, OpenRouter, Venice, Vercel, and Bedrock, and the `opus` and
  `claude-opus` aliases move to it from Claude Opus 5 on every provider
  that had them (Anthropic, OpenRouter, Vercel). Every row denies forced
  tool choice. Anthropic and OpenRouter return a 400 for one. Venice and
  Vercel drop it silently and answer in plain text, which is worse for a
  caller who needs the call. The Anthropic row claims fast mode at $8/$40,
  twice the $4/$20 base rate; cache reads are $0.20 everywhere Anthropic
  sets the price, and Venice charges 1.2x. The Anthropic, OpenRouter,
  Venice, and Vercel rows were verified live on 2026-09-22, with new E2E
  cells (live for Anthropic, recorded in append mode for the three
  gateways). The Bedrock row comes from the release notes alone: it is not
  probed and not priced.

- Breaking: `InlineLocalFiles` reads only inside the directories it is
  given. `InlineLocalFiles::new(directories)` replaces `new()`,
  `InlineLocalFiles::unrestricted()` keeps the old read-anywhere behavior for
  trusted local use, and `with_env_lookup` is now a builder method. A path is
  checked by name, with `.` and `..` resolved, and again after symlinks
  resolve. The middleware also reads only regular files, up to 32 MiB by
  default (`max_file_bytes`), with a bounded read. A path outside the
  directories, a directory, pipe, or device such as `/dev/zero`, or a larger
  file now fails the call with `InvalidRequest` instead of being read: a
  tool result or an end user's message could name any readable file, a
  device never ended, and a pipe could block forever. A missing or
  unreadable file inside an allowed directory is still dropped with a
  warning. The `local-files` feature now enables `tokio/io-util`.

- Credentials are never sent over unencrypted HTTP to another machine. A
  call whose credentials add any header, bound for an `http://` URL whose
  host is not `localhost`, a `.localhost` name, or a loopback address, now
  fails before sending with a `Configuration` error. Local servers such as
  the built-in Ollama and LiteLLM entries, and calls without credentials,
  are unaffected.

- The default HTTP client follows no redirects. A 3xx response now fails
  the call as a non-retryable `Provider` error carrying its status. A
  followed redirect to another host kept every credential header except
  `authorization`, such as Anthropic's `x-api-key` or Gemini's
  `x-goog-api-key`, and resent the request body there. An application that
  injects its own client with `ClientBuilder::http` should build it with
  `redirect(reqwest::redirect::Policy::none())`.

- A stream delivers at most one `Started`. A provider or proxy that repeats
  its opening event — Anthropic's `message_start` or Bedrock's
  `messageStart` — no longer produces a second `Started`; the stream keeps
  the id it announced first.

- SSE responses are parsed as the WHATWG specification defines. Lines may
  end with LF, CRLF, or a bare CR, mixed within one stream and split across
  network chunks. A stream-leading byte-order mark is stripped, a bare `data`
  line is an empty data line, and exactly one space after a field's colon is
  removed, so `data:  x` carries ` x`. Two deviations are deliberate: an event
  the stream ends inside is still delivered, and a line that is not UTF-8
  fails the stream with a retryable `stream_decode` error, whose message now
  reads "an SSE line was not UTF-8". `ResponseLimits::max_frame_bytes` bounds
  one SSE event while it is read: its data and name so far plus the current
  line. Streams whose events a lenient proxy separates by single line breaks
  now keep an `event:` name on the next data line.
  `[DONE]` is no longer dropped by the transport. The Chat Completions,
  Responses, and Gemini decoders complete the response on it, so `Ended`
  arrives at the terminator rather than when the connection closes. A stream
  now ends at its `Ended` event: nothing the provider sends afterward,
  including a late connection error, is delivered.

- The built-in `openrouter` provider serves TypeSafe's Jev through
  OpenRouter's Decisions API, on the `OPENROUTER_API_KEY` credential it
  already uses. It now lists `codecs = ["openai-chat", "systemone"]` with
  `codec_options = { systemone = { dialect = "openrouter" } }`, and gains
  two evaluation rows from the 2026-09-22 listing: `jev-latest`
  (`~typesafe/jev-latest`) and `jev-1.13` (`typesafe/jev-1.13`), each
  priced at $0.042 per million input tokens with free output. The rows
  derive `["systemone"]` from their evaluation claim, post to
  `/api/alpha/decisions`, and report the in-band `usage.cost` as
  `CostSource::Provider`. Both rows answered a live evaluation on
  2026-09-22, and `Verdict::served_by` names OpenRouter's dated slug,
  `typesafe/jev-1.13-20260917`. The OpenRouter wire fixture is now that
  real body in place of the hand-written one. Every other OpenRouter row
  stays on Chat Completions. A bare `jev-latest` still resolves to the
  higher-priority `typesafe` provider when both are enabled.

- Breaking: `Observer::on_retry` takes one `middleware::RetryEvent` in
  place of its four positional values. The struct carries `error`,
  `attempt`, `delay`, and `stage` as named fields and is
  `#[non_exhaustive]`, so a later field — the abandoned response, for
  example — can be added without another breaking change. An observer
  that read `(call, error, attempt, delay, stage)` reads
  `(call, retry)` and the same values from `retry.error`, `retry.attempt`,
  `retry.delay`, and `retry.stage`.

- The three Claude 5 flagships on Vercel — `claude-opus-5`, `claude-fable-5`,
  and `claude-fable-5.1` — join the Vercel E2E roster, recorded on
  2026-09-19 after Vercel lifted the per-model rate limit measured on
  2026-09-17. One catalog correction from the run: `claude-opus-5` and
  `claude-fable-5` now claim `sampling`, because the gateway accepted a
  temperature on both with a 200 and no warning where the listing says
  `temperature: false`. Every other claim on the three rows held: JSON
  object and JSON Schema output conformed, every listed effort level was
  accepted, a `cache_control` breakpoint wrote and read back, and Fable
  5.1's forced tool choice is still refused upstream with a 400.

- The `systemone` codec (`codec_ids::SYSTEMONE`) speaks TypeSafe's System
  One evaluation protocol, and the built-in catalog gains the `typesafe`
  provider (`catalog::builtin::ids::TYPESAFE`, bearer auth from
  `TYPESAFE_API_KEY`) with three evaluation rows: `jev-latest` (the
  default), `jev-preview`, and `jev-1.13.0`, each priced at $0.042 per
  million input tokens with free output. The codec posts
  `{model, state, questions}` to `/v1/systemone` with `noul` as the yes/no
  question type, refuses more than 10 score levels before dispatch with
  code `invalid_evaluation` (TypeSafe documents no option maximum, so none
  is enforced), and warns with `unsupported_control` on evaluation metadata
  and on any provider options. It decodes the inline `confidence` on
  choice and score answers, checks a score answer's `legend` against the
  question's levels and drops it (a mismatch is `ResponseDecode`), rejects
  an answer type outside `choice`, `score`, and `noul` (TypeSafe's
  validation error lists an undocumented `bounding_box`), sets
  `Verdict::served_by` from the body's versioned `model`, declares 2/2
  rounding because the API answers to two decimals and declares none, and
  names `x-typesafe-request-id` as the header the `http` adapter fills
  `Verdict::id` from. A second dialect selected with
  `codec_options = { systemone = { dialect = "openrouter" } }` speaks
  OpenRouter's Decisions API at `/alpha/decisions`: it forwards
  `session_id`, `user`, `trace`, and `provider` from the `openrouter`
  provider-options namespace, and lifts the body's `id`, `usage.cost` (as
  `CostSource::Provider`), and `provider` (into
  `provider_metadata["openrouter"]`). The built-in `openrouter` provider's
  Jev rows use the dialect (see the OpenRouter Jev entry above). The shared evaluation encoding and decoding helpers moved out of
  the Vercel codec into `codecs::evaluation_common`; the Vercel wire is
  unchanged. Error classification learned the FastAPI shapes TypeSafe
  sends: `detail` as an object with `error_type` and `message`, and
  `detail` as a validation array whose first entry carries `type` and
  `msg`. The E2E suite gains a `typesafe` module with the mixed and
  200-question evaluation cells recorded through an eighth twin on
  127.0.0.1:3928, plus a preflight and a live-only bad-key cell, and
  `twin-openai` moves to the revision that proxies `/v1/systemone` and
  records the request id header (twins PR #12).

- Breaking: the catalog schema names one adapter and many codecs per
  provider. The provider `codec` field is removed; write `codecs = ["x"]`
  in place of `codec = "x"`. The four protocol-named adapter ids are removed
  and the loader rejects each with an error naming the fix: delete
  `adapter = "openai-compatible"` (the defaults cover it), and replace
  `adapter = "openai"` with `codecs = ["openai-responses"]`,
  `adapter = "anthropic"` with `codecs = ["anthropic-messages"]`, and
  `adapter = "gemini"` with `codecs = ["gemini-generate"]`. `adapter` now
  defaults to `"http"`; its built-in values are `"http"` and `"bedrock"`,
  and any other id still names a custom factory. `codecs` defaults to
  `["openai-chat"]`, may list several codecs in preference order, and may
  not be empty. `codec_options` is a new provider table keyed by codec id
  that carries one codec's own options; a key naming an unlisted codec is
  a loader error. Z.ai's `base_url_is_api_root` moves there under
  `openai-chat`, and Codex splits into
  `codec_options = { openai-responses = { mode = "codex" } }` plus
  `adapter_options = { force_streaming_complete = true, identify_application
  = true }`; `adapter_options` now carries transport concerns only.
  `CatalogProvider::codec()` is replaced by `codecs() -> &[CodecId]` and
  `codec_options(&CodecId) -> &Value`; `adapter_ids` shrinks to `HTTP` and
  `BEDROCK` (`ANTHROPIC`, `GEMINI`, `OPENAI`, `OPENAI_COMPATIBLE`, and
  `VERCEL_EVALUATION` are gone; `codec_ids::VERCEL_EVALUATION` stays).
  Model rows gain `codecs`, an optional subset of the provider's list that
  `CatalogModel::codecs()` returns; without it the set derives at load time
  from the row's explicit claims only: a generation claim that is not
  `false` reaches the provider's generation codecs, an explicit
  `capabilities.evaluation` with a kind `true` reaches its evaluation
  codecs, and a row claiming neither keeps the generation codecs. The
  derived judge claim of a JSON Schema row never reaches an evaluation
  codec. Passthrough rows get the generation codecs only. The row-level
  `adapter` field and `CatalogModel::adapter()` added by the previous entry
  are removed; `vercel/jev` derives `["vercel-evaluation"]` from its claim.
  The built-in catalog and every test and documentation catalog migrate in
  this change. The client now selects one codec per call: the operation's
  family (generation for `complete`, `stream`, and `count_input_tokens`;
  evaluation for `evaluate`) filters the row's codec set, and the first
  match in the provider's list order wins. A generation call on a row that
  reaches no generation codec is refused before dispatch with
  `unsupported_capability` and a message naming the family; an evaluation
  on a row that reaches an evaluation codec runs natively, and one on a row
  that reaches none runs through the judge. The selected codec is exposed
  as `Call::codec()`, `ResolvedCall::codec()`, and
  `ResolvedEvaluation::codec()`, each `Option<CodecId>`; `ResolvedCall` and
  `ResolvedEvaluation` gain `with_codec`. One `http` factory now builds
  every codec a provider lists, so a provider may speak several protocols;
  the `vercel-evaluation` adapter id is gone (the codec stays) and the
  four one-codec factories with it. `AdapterBuildError` gains
  `InvalidCodecOptions { provider, codec, source }`. `ProviderBuildIssue`
  loses `model` (no row-level adapters remain: a provider with a codec
  that does not build has no adapter at all) and gains
  `codec: Option<CodecId>`, naming the codec that failed. `Verdict` gains
  `rate_limits: Option<RateLimits>`, filled from the provider's headers as
  on `Response`. Custom adapters are unaffected: an adapter registered
  with `ClientBuilder::adapter` or built by a custom `adapter_factory`
  receives every operation with `codec()` equal to `None`, and its own
  `evaluates_natively()` still decides native versus judge.

- Evaluation: typed questions about one piece of state. `Client::evaluate`
  answers an `Evaluation` with a `Verdict`; `evaluate_with_context` takes an
  application call context and `resolve_evaluation_route` returns the route it
  would use without dispatching. `Evaluation`, `EvaluationBuilder`, and
  `Verdict` are root exports; `types` gains `Answer`, `AnswerError`,
  `BooleanAnswer`, `ChoiceAnswer`, `EvaluationBuildError`, `Instructions`,
  `IntoLevel`, `Question`, `QuestionId`, `QuestionKind`, `Rounding`,
  `ScoreAnswer`, and `State`. `indexmap` 2 becomes a public dependency: choice
  options and choice probabilities are `IndexMap`s that keep the caller's
  order. Two backends answer the same `Evaluation`. A row whose adapter
  evaluates natively answers through its own protocol; every other row that
  claims `json_schema` output is a judge, and the client runs one JSON Schema
  completion whose system prompt is the Vercel AI SDK's, verbatim, and reads
  the object back into answers. A judge returns point estimates, so
  `probabilities`, `confidence`, and `rounding` are optional on a `Verdict`.
  The client validates every verdict on both paths: exactly the questions
  asked are answered, each with its kind, a choice names a known option and is
  the most probable one, scores and probabilities are in range, and
  distributions sum to one within the declared rounding; a malformed verdict
  is `ResponseDecode` and is never retried. The catalog gains a derived
  `evaluation` capability: `ModelCapabilities::evaluation(kind)` and
  `evaluates()` read `EvaluationSupport`, which follows the row's
  `json_schema` support unless the row writes `capabilities.evaluation`
  itself, and `ResolvedRoute` refuses a question kind the row does not claim
  with `unsupported_capability` before dispatch. The `vercel-evaluation`
  adapter and codec (`adapter_ids::VERCEL_EVALUATION`,
  `codec_ids::VERCEL_EVALUATION`) speak the gateway's `POST
  /v4/ai/evaluation-model`, derive `/v4/ai` from a `/v1` base URL, and refuse
  more than 255 options or 10 levels with code `invalid_evaluation`. The
  `vercel` catalog gains `jev` (`typesafe-ai/jev`, $0.042 per million input
  tokens, output free), the one row on that adapter.
  `ProviderAdapter::evaluate` and `evaluates_natively` have defaults, so an
  existing adapter needs no change. Middleware and observers see
  `Operation::Evaluate`, `Output::Verdict`, `Call::evaluation()`, and
  `CallOutcome::Verdict`. Breaking: `middleware::Output` gained the `Verdict`
  variant and is not `#[non_exhaustive]`, so an exhaustive `match` on it needs
  a `Verdict` arm. The E2E suite gains four Jev cells recorded through the
  twin and one judge cell per family, and `twin-openai` moves to the revision
  that proxies the evaluation endpoint (twins PR #11).

- A model row may name its own `adapter`, and the client honors it. A row
  with `adapter = "..."` gets a second adapter from that factory, built with
  its provider's credentials and base URL; every `complete`, `stream`,
  `count_input_tokens`, and `evaluate` on that row goes to it, while the
  provider's own adapter keeps serving the provider's other rows.
  `Client::available_providers` still reads the provider-level outcome only.
  `ProviderBuildIssue` gains `model: Option<ModelId>`: `Some` names a row
  whose own adapter did not build (the provider stays available), `None` is
  the provider-level failure it always reported. `ClientBuilder::adapter`
  replaces the provider-level adapter only; a row override always comes from
  a factory. `ModelHandle` now derives `Ord` and `PartialOrd`, ordering by
  provider then model.

- Breaking: the `openai`, `anthropic`, `gemini`, and `openai-compatible`
  features are gone. Each expanded to `runtime` and pulled no dependency of
  its own, so the four HTTP adapters now compile whenever `runtime` is on;
  only `bedrock` and `bedrock-aws` still gate real crates. `default` is
  `builtin-catalog`, `runtime`, and `environment-credentials`. A consumer that
  listed any of the four names replaces them with `runtime` in its
  `features` list; Cargo rejects the old names.

- Vercel AI Gateway joins the built-in catalog as `vercel`: 31 models
  mirroring the OpenRouter roster (every OpenRouter row the gateway lists,
  under the same ids and aliases) with the gateway's namespaced wire ids,
  limits, effort levels, and upstream rates from its public model listing,
  checked against live probes on 2026-09-17. The gateway reports cost and
  Anthropic-style cache counters in-band, forwards `cache_control`
  breakpoints and `reasoning_effort`, and returns `reasoning_details` the
  Chat codec already replays, so no adapter or codec change was needed.
  `ConventionalCredentials::new()` (and so `Client::from_env()`) reads
  `AI_GATEWAY_API_KEY`, then `VERCEL_OIDC_TOKEN`. The live E2E suite gains a
  `vercel` module, a seventh twin, and a committed recording.

- OpenRouter and Fireworks now ship enabled. Both need only an API key, so
  credentials already decide whether they are ready; the `enabled = false`
  gate stays on the providers that need deployment-specific setup or have no
  portable roster (Bedrock, Bedrock OpenAI, LiteLLM, Modal, Ollama). An
  application that layers the built-in catalog with an `OPENROUTER_API_KEY`
  or `FIREWORKS_API_KEY` present now resolves routes through those providers
  at their catalog priorities (25 and 30) without an overlay.

- One usage type. `types::Usage` pairs a `TokenCounts` with an optional
  `Cost`: what a call or a run used and, when known, what it cost. On the
  wire the two sit side by side as `tokens` and `cost`, with `cost` omitted
  when there is no cost data. `Usage::saturating_add` sums two: tokens bucket
  by bucket, cost only when every part that used tokens is priced, and the
  shared source or `application` when the sources differ. `Usage::default`
  is the identity for a fold. `Response::usage_with_cost` reads a response's
  `usage` and `cost` as one `Usage`, `Usage::from(TokenCounts)` carries no
  cost, and `TokenCounts::saturating_add` adds two counts bucket by bucket.

- `catalog::builtin::ids` names every provider the built-in catalog ships, with
  `anthropic()`, `openai()`, `openai_codex()`, and `gemini()` constructors for
  the ones applications drive directly. A test keeps the list equal to the
  shipped rows.

- `ModelCapabilities::closest_supported_effort` picks the supported reasoning
  level nearest to a requested one, ties to the higher level, for sending a
  request written for one model to another.


- Readable reasoning, normalized. `types::ReasoningOutput` reduces a
  response's reasoning to a summary and a verbatim trace across every channel
  the codecs store: `ReasoningContent` blocks, OpenAI Responses `reasoning`
  items, and OpenAI-compatible `reasoning_details`. Structured channels win and
  a flattened duplicate of the summary is dropped. At least one field is
  always present: deserialization rejects an empty object and absent fields
  are omitted on the wire. `Response::reasoning()` applies it;
  `ContentPart::is_replay_material()` (every reasoning and opaque part, so
  paired OpenAI items stay together) and `is_opaque_openai()` name the parts a
  conversation keeps for replay. Fabro and Pebble each carried a copy of this.


- Local files as media. Behind the new `local-files` feature,
  `middleware::InlineLocalFiles` rewrites an image, document, or audio part
  whose source is a local path (`/…`, `./…`, `~/…`, or `file://`) to inline
  base64 with a media type inferred from the extension, inside tool results
  too. A file that cannot be read is dropped with a warning rather than failing
  the request. `media_type_for_path` is the inference on its own.

- Structured output in one call. `Client::complete_object` attaches a JSON
  schema as the request's response format, completes it, and parses the reply
  into a `StructuredCompletion` holding the response and the document.
  `Response::json_object` does the parsing on its own: a `Json` part is taken
  as is, otherwise the text is parsed, and anything else is a `ResponseDecode`
  error.

- Error policy predicates. `Error` and `ErrorData` both answer `is_retryable`,
  `is_auth_error`, `is_cancelled`, and `failover_eligible` (retryable, or local
  to this provider: credentials, access, model inventory, quota, rate limit,
  server, network, timeout, stream decode, or a `refusal` content filter).
  `ErrorData` gains the same readers `Error` has (`kind`, `message`,
  `provider`, `status`, `provider_code`, `retry_classification`,
  `retry_after`, `provider_retry_after`, `raw_data`, `source_message`), prints
  its message through `Display`, implements `std::error::Error`, and converts
  from an owned `Error`. Its serialized shape is unchanged.

- Catalog queries. `Offering` is the borrowed provider-and-model pair a listing
  or a picker works with; `ResolvedRoute` stays the owned form a request
  carries. `Catalog` gains `enabled_providers` (priority order),
  `listed_providers` (enabled and not a stand-in), `enabled_provider`,
  `enabled_provider_ids`, `offerings_matching` (ranked as the resolver ranks),
  `is_model_selector`, `canonical_model_id`, `default_offering_for` and
  `small_default_for` (over a set of ready providers), and `estimate_cost` by
  model handle. `CatalogProvider` gains `offering`, `offerings`,
  `default_offering`, `probe_offering`, and `closest_offering` (same tool,
  image, and reasoning support, nearest input price). Every query skips
  disabled providers.

- Provider readiness. `credentials::readiness` resolves a set of providers once
  and separates the ones that resolved from the ones whose stored material
  cannot be used; a store that holds nothing for a provider is silence, not an
  issue. `ClientBuilder::build_ready` runs it over the builder's own selection
  and builds adapters only for ready providers, never widening the selection; a
  provider with an explicit adapter counts as ready without a lookup.
  `ClientBuild` gains `ready` and `credential_issues` beside `issues`.
  `CredentialError::Unusable` names present-but-unusable material, with an
  operator-facing reason and an optional source. `CredentialProvider` gains
  `is_configured`, a presence check stores can answer without refreshing.
  `CredentialError::provider` and `is_not_configured` are new.

- Breaking: the catalog owns the facts applications used to keep under
  `metadata.fabro`. Model rows gain optional `family`, `training_cutoff`,
  `knowledge_cutoff`, and `estimated_output_tps`, plus `small_default` and
  `probe` booleans that name the provider's model for cheap utility calls and
  for connectivity probes. Provider rows gain optional `api_key_url`, a
  `stands_in_for` provider the resolver reroutes to when the named provider
  has no adapter, and `enabled` (default `true`). A disabled provider stays
  visible in the catalog but builds no adapter and resolves no route; an
  overlay turns it on with `enabled = true`. The built-in bedrock,
  bedrock-openai, fireworks, litellm, modal, ollama, and openrouter providers
  ship disabled because each needs deployment-specific setup.

- The client builds no adapter for a catalog-disabled provider, reports no
  issue for it, and `ClientBuilder::enabled_providers` can only narrow that
  set. `CatalogResolver` refuses every route to a disabled provider with the
  new `ModelSelectionError::ProviderDisabled`, skips it for the `default`
  selector and bare model selectors, and reroutes an explicit or provider
  default route onto the available provider that `stands_in_for` the one
  asked for. `AvailableProviders::all` leaves disabled providers out.

- Breaking: the `metadata.pebble` and `metadata.fabro` namespaces are gone
  from the built-in catalog. Agent runtimes read one shared `metadata.agent`
  namespace with `profile` and `reasoning_by_default`. Claude 4.x rows take
  the `anthropic` profile and only Claude 5 rows take `claude-5`; Kimi rows
  take `kimi` wherever they are served, including Bedrock.

- Add the OpenAI Codex deployment as the built-in `openai-codex` provider.
  It serves the platform GPT-5 roster minus the pro rows through
  `chatgpt.com/backend-api/codex` in codex mode, carries no per-token
  pricing because requests are seat-billed, and stands in for `openai`, so
  a client with a ChatGPT credential but no platform key still serves
  `openai/<model>` routes.

- Kimi K3 declares its reasoning effort levels on every provider that serves
  it: `low`, `high`, and `max` are supported, the rest are not. The levels
  were `unknown` before, so a request for `medium` reached the provider and
  failed there.

- Bedrock defaults to `claude-sonnet-5` at priority 20, matching the other
  providers that serve Sonnet 5 and placing Bedrock below the direct
  providers as a fallback route rather than a first choice.

- Add `ClientBuilder::application`, which names the calling application to
  providers that expect a client to identify itself. The OpenAI adapter sends
  it as the `originator` header in codex mode, so the name no longer has to
  be written into the catalog as a default header. Custom adapters read it
  through `AdapterContext::application`.

- `ReasoningEffort` and `Speed` implement `Display` and `FromStr` using their
  serde spelling, expose that spelling as `as_str`, and list every variant in
  `ALL`, so applications stop keeping their own copies of the vocabulary for
  flags and settings. A misspelling parses to `UnknownControlValue`.

- Breaking: `EnvironmentCredentials` is now `ConventionalCredentials`. The
  table of which named secrets each provider expects is the library's; where
  a secret lives is the application's. `ConventionalCredentials::new()` reads
  the process environment, `with_lookup` reads the same names from any other
  store, `secret_names` lists a provider's names for install flows, and the
  new `ChainedCredentials` tries several providers in order. A provider the
  table does not list, such as one added through a catalog overlay, reads a
  name derived from its id (`acme` reads `ACME_API_KEY`) shaped into its
  `auth` scheme, so an application no longer declares where each custom
  provider's key lives. The `CredentialError::Environment` variant becomes
  `MissingSecret { provider, name }` with no source, since a store other than
  the environment has no `VarError` to report.

- Usage records accept added fields without changing the five existing buckets.
  Historical bucket names remain errors to avoid silently losing usage.
  Unknown error categories round-trip through `ErrorKind::Unknown(String)`;
  these runtime errors never enable automatic retry. `ErrorKind` is no longer
  `Copy` and exposes its stored spelling through `as_str()`.

- Unknown transcript content types round-trip as their full JSON objects through
  `ContentPart::Unknown`. Known malformed types still fail to parse. Clients
  reject unknown content before dispatch, including nested tool-result content.

- Unfinished turns (`Length` and `Incomplete`) withhold all tool calls and
  preserve them in `Response::suppressed_tool_calls` for diagnostics. The policy
  also applies to custom adapters and middleware responses, independently of raw
  response retention. Warnings describe the unfinished turn.

- Retry middleware now retries incomplete responses before content reaches
  the caller, including blocking calls. It preserves the final partial response
  when no retry fits the attempt or deadline budget, and never retries `Length`.

- Breaking: rename the terminal `StreamEvent::Completed` to `Ended`, with
  JSON type `ended`. The terminal response can be incomplete or length-limited;
  callers must inspect its finish reason before accepting a turn.

### Added

- Add an optional Fabro policy overlay for provider priorities, defaults,
  enablement metadata, and model selection metadata. Core defaults stay intact.

- Add dedicated and shared-router Modal overlay templates for `modal/kimi-k3`,
  with explicit deployment placeholders, offline tests, and live-test TODOs.

- Add OpenRouter Kimi K2.6 and Nemotron 3 Super, Fireworks MiniMax M2.7,
  and Moonshot Kimi K2.5. Drop GPT-OSS from the built-in catalog and
  model parity scope at user request.

- Add 13 provisional Bedrock models with native Converse IDs, family profiles,
  limits, and prices. Reject unmapped effort controls and Claude 5 sampling.
  Sonnet 5 uses standard post-promotion input/output prices and, as of the
  catalog convergence above, is the default. Each imported model has offline coverage and a live-test TODO.

- Preserve seven Fabro model selectors as catalog aliases. A pinned 99-route
  inventory verifies 94 built-in mappings, one Modal deployment mapping, and
  four GPT-OSS exclusions, including catalog-only builds and policy overlays.

- Import DeepSeek, Inception, MiniMax, Z.ai, Poolside, LiteLLM, Ollama, and
  Bedrock OpenAI provider entries from Fabro, with Lithos catalog fields,
  credential mappings, and offline HTTP coverage. Z.ai uses the new compatible
  adapter option `base_url_is_api_root` to keep its `/v4` endpoint intact.
  The imports are provisional; live verification and recording TODOs are in
  `docs/provider-live-tests.md`.

- The built-in OpenAI catalog now includes GPT-6 Astra (`gpt-6-astra`) with
  the published 1,050,000-token context window, 128,000-token output limit,
  pricing, long-context threshold, cache-write rate, speed tiers, and
  capability claims. The `astra`, `gpt-astra`, `gpt6`, and `gpt-6` aliases
  resolve to it. These facts come from the official OpenAI documentation on
  2026-09-03. API access was still rolling out: an authenticated model listing
  omitted Astra, and a live lithos-llm request returned 404 `model_not_found`.
  GPT-5.6 Sol therefore remains the provider default, and Astra is not yet in
  the recorded per-model E2E cells. The Astra row selects Pebble's `gpt6`
  agent profile.

- The built-in Anthropic, OpenRouter, and Venice catalogs carry Claude
  Fable 5.1 (`claude-fable-5.1`, wire ids `claude-fable-5-1` on Anthropic
  and Venice, `anthropic/claude-fable-5.1` on OpenRouter), verified live on
  2026-09-01: Fable 5's limits, effort levels, and rates, with cache reads
  at $0.25 per million tokens instead of $1.00. Venice lists it at
  Anthropic's own rates rather than its marked-up Fable 5 rates. Claude
  Fable 5 stays in every roster, and the `fable` and `claude-fable` aliases
  still resolve to it. The live suites cover the new rows end to end —
  roster, family, effort-level, vision, and structured cells on Anthropic;
  roster, effort-probe, and reasoning round-trip cells on OpenRouter and
  roster, family, effort-probe, and round-trip cells on Venice, both
  recorded for offline replay — plus two
  cells specific to what changed: one pins Anthropic's 400 for a forced
  tool choice on Fable 5.1, and one replays a signed thinking block under
  the `thinking-binding-controls-2026-08-01` beta with
  `prefix_mismatch_behavior: "error"`, proving the codec's merged tool
  results and moved cache markers pass the model's preserved-thinking
  prefix check.

- `ModelCapabilities::system_turns` records that a model's endpoint takes
  `role: "system"` messages inside the conversation. The Anthropic codec used
  to hoist every system and developer message into the top-level `system`
  field, so an instruction an agent loop appended mid-conversation rewrote
  that field between requests — and on Claude Fable 5.1, whose thinking
  blocks are bound to that prefix, invalidated every earlier thinking block
  (a 400 for accounts created on or after 2026-08-31). Where the row claims
  the capability, only the leading run of system messages is hoisted and a
  later one is sent in place as a `system` turn; everywhere else hoisting is
  unchanged. Live probes on 2026-09-01 settled the rows: Claude Fable 5.1,
  Fable 5, Opus 5, Sonnet 5, and Opus 4.8 take the turn (Sonnet 5 contrary
  to its launch notes), and Opus 4.7 and every older row reject it. The
  Anthropic live suite exercises a mid-conversation system message on every
  roster row, pins the rejection on Haiku, and the Fable 5.1 enforcement
  round trip now appends one after the tool result, so the prefix check has
  to pass with a system turn present. The OpenAI-compatible codec already
  carried system messages in place, but its Anthropic-style system cache
  breakpoint landed on the *last* system message, so an appended
  instruction moved the breakpoint every turn and the prefix written a turn
  earlier was never read back; the breakpoint now stays on the leading run.
  The OpenRouter and Venice suites gain a recorded family cell for the
  shape. Venice's Claude rows skip it: Venice's translation rejects a cached
  system prompt followed by a second system message (`system: text content
  blocks must contain non-whitespace text`, probed 2026-09-01), which a
  negative cell pins until Venice fixes it.

- `ModelCapabilities::forced_tool_choice` records whether a model takes a
  forced tool choice (`required`, or one named tool). It defaults to true,
  so every existing row and every application-supplied catalog keeps its
  behavior; Claude Fable 5.1 is the first row to deny it. The client refuses
  `required` and named choices before dispatch on a row that denies the
  capability, with the same `unsupported_capability` error an unclaimed
  sampling control gets, while `auto` and `none` are unaffected.
  `ToolChoice::is_forced` names the distinction for callers.

- The wire suites now cover the last of the reference implementation's
  request corpus: Codex-mode streaming of a blocking call with sampling
  controls dropped and a `reasoning.effort` field on OpenAI Responses, a
  `status: incomplete` document and an Anthropic `max_tokens` stop decoding
  as `Length`, a Venice top-level cost inside a stream, and streams that end
  without `[DONE]` or a Gemini `finishReason` completing once as
  `incomplete`. Every intentional departure from the reference is now
  explained beside its fixture.

- The serialized forms of `Request`, `Response`, every `StreamEvent`,
  `ErrorData`, `TokenCounts`, and the `ErrorKind` and `RetryClassification`
  vocabularies are pinned by snapshot tests in `tests/serialization.rs`.
  Applications persist and stream these shapes, so a changed snapshot is a
  compatibility break to review as one, not test noise to accept.

- `Client::probe` (and `probe_with_context`) runs a cheap diagnostic against
  one model selector and returns a `ProbeReport` — the resolved route, the
  latency, the summed usage, and a `ProbeOutcome` — instead of an error.
  The default probe sends one short prompt; `ProbeOptions::tools(true)` runs
  an `add`-tool exchange and checks that the model calls the tool and reaches
  the right total. `Failed` carries the classified `ErrorData`, so catalog
  rejections, authentication failures, unknown models, and timeouts are told
  apart by the existing `ErrorKind`; `Incorrect` marks a model that answered
  but skipped the tool or got the total wrong. The probe honors an outer
  cancellation or deadline through `CallContext`.

- The optional `lllm` CLI exposes that diagnostic as `lllm probe`. It follows
  the normal model-selection precedence and supports basic and fixed add-tool
  probes, reasoning effort, a whole-probe timeout, compact text output, and a
  versioned JSON report. Passed probes return status 0. Failed and incorrect
  probes return status 1, so scripts can use the command as a health check.

- A local token estimator, `lithos_llm::estimate`, sizes text, messages,
  content parts, tool definitions, request controls, and whole requests
  synchronously and deterministically, with no provider call and no feature
  flag. Each `TokenEstimate` carries typed `EstimateWarning`s — `Media`,
  `OpaqueContent`, `ProviderOptions` — naming the inputs it could only
  approximate, and estimates add together. The estimator is heuristic;
  `Client::count_input_tokens` stays the authoritative path and never
  substitutes an estimate.

- Retries are observable. `Observer` gains a defaulted `on_retry` hook, and
  `RetryMiddleware::observer` (or `observer_arc`) reports every retried
  attempt through it: the failed attempt number, its error, the wait before
  the next attempt, and a `RetryStage` — `Request` for a request that never
  became a stream, `Stream` for a stream that failed before it delivered
  visible output. An application that mirrors these retries onto its own
  event stream can name the phase without inferring it. Refused retries are
  not reported; their error reaches the caller. The retry decision itself,
  `RetryPolicy::next_delay`, is now public so an application-owned retry
  loop — such as replaying a turn after a stream already delivered visible
  output — can share the middleware's policy instead of reimplementing
  backoff.

- Every built-in provider and every model whose family differs from its
  provider now carries a `metadata.pebble.profile`: the agent profile an
  agent runtime prompts and formats tools with. The values are `anthropic`,
  `claude-5`, `openai`, `gemini`, `kimi`, and `gpt56`, mirroring fabro's
  profiles; the profile follows the model, so a Claude row on an
  OpenAI-compatible provider says `claude-5`. A model row overrides its
  provider's value. The existing `fabro` metadata namespace is unchanged.

- The built-in catalog now includes Fireworks with live-verified model routes,
  pricing, capabilities, and conventional `FIREWORKS_API_KEY` credentials.
- The built-in catalog now includes Modal as a portable passthrough provider.
  It reads `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` and resolves the
  workspace-specific endpoint hostnames returned by Modal.
- Anthropic and Gemini now have current, live-verified model rosters, pricing,
  limits, and capability claims. Their native E2E suites cover completion,
  tools, structured output, reasoning, caching, media, and error behavior.
- Gemini reasoning effort now maps to the native low, medium, and high
  `thinkingLevel` values without enabling thought-summary disclosure.
- The built-in catalog now includes Moonshot AI with a live-verified Kimi K3
  route, pricing and capability data, plus conventional
  `MOONSHOT_API_KEY` credentials with `KIMI_API_KEY` as a fallback.
- The built-in catalog now includes OpenRouter with live-verified model routes,
  provider-reported cost support, and conventional
  `OPENROUTER_API_KEY` credentials.
- The Anthropic and Gemini E2E suites pin native token counting live: every
  roster model answers `count_input_tokens`, which also confirms Gemini's
  `countTokens` body shape (the `model` field nested inside
  `generateContentRequest`) against the real API.
- The built-in OpenAI provider gained a live-verified GPT-5 roster:
  the three GPT-5.6 models, GPT-5.4, GPT-5.5, both Pro models, and
  GPT-5.4 Mini, with pricing (long-context tiers above 272K input,
  priority and flex speed tiers, and the 5.6 family's billed cache
  writes), limits, per-model sampling and reasoning-effort claims, and
  fabro metadata — every claim checked against the live listing, the
  developer docs, and raw `/v1/responses` probes. The pro rows claim no
  speed tier because OpenAI silently downgrades their priority requests.
- Every OpenAI roster row claims `documents`, verified live per row on
  2026-08-30: an inline PDF rides `input_file` as `file_data` with a
  `filename`, and `file_url` fetches a remote PDF. The live API requires
  the filename — omitting it draws 400 "Missing required parameter" — so
  the codec now refuses an inline document without a file name before
  dispatch instead of sending a request the provider rejects. The E2E
  document cells record and replay through the twin, whose pin moved to a
  revision that accepts `input_file` parts (lithoscomputer/twins#7 carries
  the same fix to main).
  The catalog header documents the second access path — the ChatGPT
  subscription's Codex deployment — and the overlay entry that selects
  it, since the two paths serve different rosters with different field
  sets.
- The OpenAI live E2E suite covers completion, streaming, tools,
  structured output, reasoning (with each model's live effort
  vocabulary), caching, vision, sampling, native token counting, and
  error classification across the eight-model roster, with a committed
  record/replay recording behind a fifth twin.
- The Codex E2E suite (`tests/e2e/openai/codex.rs`) drives the full
  client through the ChatGPT-subscription deployment across its
  six-model roster — completion through the forced stream with hoisted
  instructions, streaming, multi-turn history, forced tools surviving
  the deployment's empty terminal `output` array, structured output,
  vision, each model's effort vocabulary, and the encrypted-reasoning
  tool round trip — plus the envelope cells: the dropped output cap's
  warning, the local sampling refusal, the seat roster's pro-row
  refusal, and the local no-native-count answer. The suite records and
  replays behind a sixth twin (the twins `codex-passthrough` revision
  rebases the upstream path, forwards the seat headers, and classifies
  the deployment's header-less SSE responses by the request's stream
  flag); replay runs offline in `mise run check` from the committed
  recording, recording needs `OPENAI_CODEX_TOKEN` and
  `CHATGPT_ACCOUNT_ID` exported, and live runs unproxied with the same
  variables. The wire suite pins the codex dialect offline too: the
  unversioned request path, the tool round trip with hoisted
  instructions, and a tool call assembled from streamed items when the
  terminal document's `output` is empty.

### Changed

- A tool call the model's output limit cut short is no longer a tool call.
  Every codec drops it from `Response::content`, on the blocking path and on
  the stream's completed response alike, and adds a `truncated_tool_call`
  warning naming the tool. The finish reason stays `length`, so a consumer
  branches on it alone and never sees a call with half its arguments. The
  wire shapes were verified live: OpenAI Responses reports the item as
  `incomplete` with a truncated JSON prefix, Chat Completions reports
  `finish_reason: length` beside the prefix, and Anthropic reports
  `max_tokens` beside an empty `input`. Before this, `parse_arguments`
  turned the prefix into `{}` and the call reached the consumer as a
  complete call with no arguments. The stream's block events still deliver
  the call as it arrives, and the provider's item stays in `Response::raw`.
  A malformed argument string on any other finish is unchanged.

- The root `lithos-llm` package now provides the `lllm` executable behind the
  optional `cli` feature. It replaces the separate, unpublished
  `lithos-llm-cli` workspace package and the former `lithos` executable name.

- Gemini deliberately declares no speed pricing tiers: the protocol has no
  speed control, so `fast` and `economical` requests on its priced models
  fail locally before dispatch. The OpenRouter Gemini 3.1 Pro long-context
  tier states its cache-write rate explicitly (OpenRouter's listing prices
  `input_cache_write` with no long-context override).

- The built-in `default` selector now resolves Anthropic's Claude Sonnet 5,
  following the provider priority in the source catalog.
- Provider catalog tests now check resolution and behavior without copying
  exact roster counts or model tables.
- The minimum supported Rust version is 1.88 (from 1.85): the codecs now
  use let-chains, which need it.

### Fixed

- The OpenAI Responses codec builds the reasoning part of a `reasoning`
  output item from its `content` entries of type `reasoning_text` — the
  trace itself — joined by a blank line, and falls back to its `summary`
  blocks of type `summary_text`, joined the same way, when there are none.
  It used to concatenate every `summary` block and every `content` entry
  with nothing between them, so an item with two summary blocks and no
  content produced a run-together copy of the summary that a consumer
  comparing it against the summary on the opaque `openai.reasoning` item
  took for a distinct trace; with the same separator the two agree.
  Entries of any other type are skipped. The stream decoder agrees:
  `response.reasoning_text.delta` and `response.reasoning_summary_text.delta`
  both feed the reasoning block live, a fragment that opens a later entry
  of the same list carries the blank-line separator, and an item that
  streams both lists is settled on its `content` alone by the terminal
  item, so a streamed and a blocking decode of the same item yield the
  same parts.
- Anthropic JSON-object responses ask for free-form JSON through a system-text
  instruction. The earlier closed object schema admitted only the empty
  object, so provider-enforced structured output discarded the answer.
- The OpenAI Responses codec decodes
  `usage.input_tokens_details.cache_write_tokens` into the cache-write
  bucket. The GPT-5.6 family bills cache writes at 1.25x input; the
  decoder's hardcoded zero silently priced those tokens at the plain
  input rate.
- The OpenAI Responses codec no longer sends stop sequences: the live
  `/v1/responses` endpoint rejects a `stop` member with a 400 on every
  model, so any request carrying one failed outright. The sequences are
  dropped with an unsupported-control warning instead, and raw provider
  options remain the escape hatch for a compatible skin that takes one.
- Codex mode posts to the unversioned `<base>/responses` path. The codec
  appended `/v1/responses` there too, which the live Codex deployment
  answers with an HTML 403, so the documented codex overlay could never
  complete a request.
- Codex mode reports no native token count instead of posting to a
  `/responses/input_tokens` path the Codex deployment does not serve.

### Round-6 parity fixes

A sixth differential review against the reference implementation
(`.ai/reviews/lithos-llm-vs-fabro-llm-round-6.md`) landed these:

- Anthropic `ResponseFormat::JsonObject` no longer encodes an
  `output_config.format` schema that only admitted the empty object; the
  JSON-only instruction rides on the system text, as the reference did.
- The OpenAI Responses codec sends `service_tier: "priority"` for
  `Speed::Fast`; the invalid `"fast"` drew a provider 400.
- The client again rejects a request's `speed` before dispatch when the
  catalog prices no such tier for the model, restoring the reference's local
  `InvalidRequest` instead of a wasted provider round trip. `balanced` and
  models the catalog does not price (including passthrough) are unaffected.
- A server-side deadline expiry carried on a 5xx status (Gemini's 504
  `DEADLINE_EXCEEDED`) classifies as a non-retryable timeout instead of a
  retryable server error, so already-executed and possibly billed work is
  not re-sent.
- Streaming no longer leaks a provider's sealed redacted-reasoning payload
  (opaque base64) through live `ReasoningDelta` events on Anthropic and
  Bedrock streams; the blob still arrives whole on the block-end part with
  `redacted` set.
- Catalog cost estimation refuses to stamp a cost when the input or output
  base rate is missing for a non-empty token bucket, and a long-context
  pricing tier inherits unstated rates from the base instead of dropping
  them.
- A raw `anthropic` `thinking` provider option sent with a forced tool
  choice is reported as an unsupported control instead of silently building
  a request Anthropic rejects.
- The OpenAI-compatible stream decoder no longer fails a stream whose first
  tool-call fragment carries only arguments; the slot opens on the arguments
  and the identity is accepted from later fragments.
- A `response.failed` stream event without a `response` wrapper keeps its
  provider error code and message.
- Streams from lenient OpenAI-compatible skins that separate SSE events with
  single newlines parse again: the `openai_chat` and `gemini` codecs frame
  their streams at each complete `data:` line, as the reference transport
  did.
- Bedrock Converse encoding coerces every non-object tool-call argument
  value to `{}` in `toolUse.input`, not just `null` — Converse requires an
  object document.
- A decoded Gemini function call in a payload without a `responseId` gets a
  per-response nonce in its synthesized id, so repeated calls to the same
  tool across turns no longer collide or replay duplicate ids.
- A successful Gemini tool result that is one JSON object is sent verbatim
  as the whole `functionResponse.response` struct again; non-object values,
  text, and errors keep the `output`/`error` wrapping.
- Gemini URL media without a declared media type sends `fileData.mimeType`
  defaulted by attachment kind (`image/png`, `audio/wav`,
  `application/pdf`), which Vertex-style surfaces require.
- Blocking OpenAI-compatible requests omit the `stream` member instead of
  sending `"stream": false`, and a JSON tool result whose value is a bare
  string is sent as the raw text rather than a quoted JSON literal, both
  matching the reference encoder's wire shape.

### Round-5 parity fixes

A fifth differential review against the reference implementation
(`.ai/reviews/lithos-llm-vs-fabro-llm-regressions.md`, punch list in
`.ai/plans/lithos-llm-punch-list-5.md`) landed these:

- The stream retry drops the failed attempt's stream before it sleeps and
  reconnects. The abandoned stream could hold a resource a layer below
  the retry releases only on drop — the concurrency limiter's permit —
  so a retry inside a limit-1 limiter deadlocked waiting on its own
  abandoned attempt.
- A raw `thinking` provider option replaces the Anthropic codec's derived
  thinking object instead of merging into it, which left a stray
  `budget_tokens` on `{"type": "disabled"}` that the API rejects, and
  `max_tokens` stays unlifted when the caller overrides thinking.
- Provider-scoped selectors resolve wire model ids: `provider.model(..)`
  falls back to `api_model` after canonical ids and aliases, so
  `bedrock/us.anthropic.claude-sonnet-4-6` finds its catalog entry
  (pricing, capabilities, limits) instead of a passthrough model.
- Chat messages with no content parts omit the `content` member instead
  of sending `"content": null`, the shape the reference client sent and
  strict OpenAI-compatible skins require on tool round-trips.
- The Chat stream decoder reads array-form content deltas through the
  same both-shapes helper the blocking path uses; they were silently
  discarded, completing such streams as empty successes.
- `MediaSource::Url` can carry a media type
  (`MediaSource::url_with_media_type`), and the Gemini codec sends it as
  `fileData.mimeType`, which Vertex-style surfaces require.
- The Responses codec no longer warns "replaying reasoning text" on its
  own round trip: the warning fires only when a reasoning part has no
  opaque `openai.reasoning` sibling replaying the same text.
- A streamed Gemini blocked prompt fails as a ContentFilter error through
  the same classifier the blocking path uses, instead of streaming as an
  empty success.
- Catalog cost estimation refuses to price a call whose cache-read or
  cache-write tokens have no catalog rate, rather than billing those
  tokens at zero and reporting a confidently wrong figure.
- The Responses codec keeps media out of system and developer input
  items — the protocol accepts only `input_text` there — and reports the
  drop with the non-text-system warning in standard mode as well as
  Codex mode.
- Errors expose the provider's advised wait separately from the retry
  classification (`Error::provider_retry_after`,
  `ErrorData::provider_retry_after_millis`), so a never-retried failure
  such as a spent-quota 429 still carries its `Retry-After` hint.
- The Responses codec skips history tool calls with an empty name, which
  previously encoded as `"name": ""` and drew a provider 400.
- The Bedrock stream keeps text and `redactedContent` reasoning deltas
  apart: text after a sealed blob is dropped (the blob is what the
  provider verifies on replay), and a blob after text fails the stream
  retryably instead of assembling a corrupted sealed payload.
- Decided and recorded (no code change): the legacy
  `prompt-caching-2024-07-31` beta header stays off Anthropic requests.
  The GA API does not need it, and a gateway that still does can add it
  through catalog `default_headers` or the `beta_headers` provider
  option.

### Built-in catalog: Venice

- The built-in catalog now ships one TOML file per provider
  (`src/catalog/builtin/`), each its own named layer, so a catalog error
  names the exact file and the catalog grows one provider at a time.
- A Venice provider joins the built-in catalog: sixteen models merged from
  fabro's `venice.toml` and the live E2E findings, with live-verified
  api_model ids, limits, capability corrections, cache flags, Venice's
  listed prices, and `default_options` turning off the injected system
  prompt. `EnvironmentCredentials::conventional()` (and so
  `Client::from_env()`) reads `VENICE_API_KEY`.

### Venice live-testing findings

The first live E2E runs against Venice
(`.ai/plans/live-e2e-test-matrix.md`, production plan in
`.ai/plans/venice-production-fixes.md`) landed these:

- A catalog provider row can declare `default_options`: raw request options
  for the provider's own namespace, applied to every request, with
  request-level `provider_options` winning key by key. The E2E Venice
  catalog uses it to turn off Venice's injected system prompt
  (`venice_parameters.include_venice_system_prompt = false`), which
  otherwise costs every request roughly two thousand prompt tokens.
- The Chat codec decodes Anthropic-style cache writes: a skin fronting a
  Claude model reports `cache_creation_input_tokens` (Venice sends it
  nested and flat), which previously decoded as a zero `cache_write`
  bucket.
- A complete Chat response that carries tool calls finishes as `ToolCall`
  when the wire said `stop`, matching the rule the streaming path already
  applied (qwen on Venice answers forced tool calls this way).
- A typed cache-routing hint: `Request::cache_hint` takes
  `CacheHint::{Auto, Key, Disabled}`, with `cache_key(..)` as builder
  shorthand. Where a model row claims the new `cache_routing` capability,
  the default sends a stable fingerprint of the system messages and tool
  definitions as `prompt_cache_key` on the OpenAI-style protocols, so
  every turn of a conversation routes to the backend session holding its
  cache entry (OpenAI documents the field; Venice maps it to session
  affinity on several of its backends). `auto_cache: false` or
  `CacheHint::Disabled` turns it off; a raw `prompt_cache_key` in
  `provider_options` still wins.

### Round-4 parity fixes

A fourth differential review against the reference implementation
(`.ai/reviews/lithos-llm-vs-fabro-llm-round-4.md`, punch list in
`.ai/plans/lithos-llm-punch-list-4.md`) landed these on top of the round-3
work:

- Structural decode failures and garbled stream data are classified
  retryable (`Safe`) on every codec, extending the round-3 Chat rule to
  Anthropic, Gemini, Bedrock, and OpenAI Responses — a 200 missing the
  fields its protocol requires, a stream event that is not JSON, and every
  Bedrock event-stream framing failure (checksum, length, header block,
  non-UTF-8 payload). The reference client retried all of these; stream
  failures still stop retrying once visible output has streamed.
- A tool result whose text is empty — a command with no stdout — encodes as
  the empty string on both OpenAI codecs, as the reference client sent it,
  instead of a serialized `ContentPart` envelope the model would read as
  the tool's answer.
- A passthrough (uncataloged) model with a `reasoning_effort` takes the
  modern `output_config.effort` dialect on the Anthropic and Bedrock
  codecs, restoring the reference client's guess for unknown models. The
  conservative passthrough capabilities previously routed it to a manual
  thinking budget, which the always-adaptive models — the models
  passthrough exists to reach — reject with a 400.
- A Responses `refusal` content part is a classified `ContentFilter` error,
  blocking and streaming, instead of a successful empty response — the last
  codec brought under the refusal-as-error contract (Anthropic and Bedrock
  in round 1, Chat in round 2). A json_schema request the model refuses now
  fails visibly and failover-eligibly instead of handing the caller empty
  content.
- Anthropic: an `input_json_delta` for a block whose `content_block_start`
  never arrived fails the stream retryably instead of fabricating a
  nameless tool call — the contract the Chat and Bedrock codecs already
  apply.
- Chat: a streamed `tool_calls` fragment without a valid `index` fails the
  stream retryably, as the reference decoder did, instead of defaulting to
  slot 0 — which silently merged parallel calls into one call with the
  second call's identity and garbled arguments.
- Anthropic: a thinking signature arriving on `content_block_stop` replaces
  the captured one, as the reference decoder preferred it, so a dialect
  sending the signature only there no longer closes the block unsigned.
- Chat: several replayed reasoning parts join into `reasoning_content`
  unseparated, byte for byte what the reference client sent, instead of
  with a `"\n\n"` separator — the same rule the text join follows.
- Responses: a lost `output_item.added` for a model-internal call no longer
  leaves a phantom nameless `ToolCall` part in the streamed content or
  flips the finish reason — the fallback-latched block closes for
  consumers but its part is discarded, matching blocking decode of the
  same body.
- Chat and Gemini streams treat an explicit `"error": null` member on a
  chunk as absent instead of failing the stream, so a skin that spells the
  field out on success chunks keeps working.

### Round-3 parity fixes

A third differential review against the reference implementation
(`.ai/reviews/lithos-llm-vs-fabro-llm-round-3.md`, punch list in
`.ai/plans/lithos-llm-punch-list-3.md`) landed these on top of the round-2
work:

- Chat structural decode failures — a 200 with no choices, a choice without a
  message object, a tool call missing its id or name, and a stream chunk that
  is not JSON — are classified retryable (`Safe`), restoring the reference
  retry behavior for transiently garbled bodies.
- A Chat stream that carried tool calls finishes as `ToolCall` when the wire
  said `stop` or reported no reason, matching the Responses codec's rule and
  the reference client; an explicit non-stop reason such as `length` still
  wins.
- Complete-response `reasoning_details` are preserved verbatim — order,
  count, and shape — instead of passing through the stream coalescer, which
  merged same-type unindexed entries and dropped the second entry's
  signature.
- A Responses stream reconciles every block with its terminal
  `output_item.done` item: a delta lost in transit has its missing tail
  delivered, and a buffer the deltas garbled is replaced, so streaming and
  blocking decode the same response identically instead of keeping silently
  truncated tool arguments.
- Migration compatibility: histories the reference implementation persisted
  replay on the Responses codec — the underscore opaque kinds
  `openai_reasoning` and `openai_message` are read like this crate's dotted
  kinds, and a tool call's un-namespaced `id` metadata still restores the
  `fc_` item id, so `store: false` tool calling keeps its reasoning chain.
- Migration compatibility: `TokenCounts` deserializes the reference
  implementation's `input_tokens`-style field names as aliases, so persisted
  usage keeps its values instead of silently loading as all-zero buckets.
- Migration compatibility: the Chat codec replays the legacy
  `openai_compat_reasoning_details` opaque kind into `reasoning_details`,
  so histories the reference implementation persisted keep their signed
  reasoning.
- Bedrock: a thinking budget always travels with an explicit `maxTokens`
  (request limit, else the catalog limit, else 65,536; lifted when the
  budget would not fit under it), so a request without a caller limit can
  no longer draw a ValidationException from AWS's per-model default.
- Bedrock: a `toolUse` input fragment for a block whose `contentBlockStart`
  never arrived fails the stream retryably instead of fabricating a nameless
  tool call, the contract the Chat codec already applies.
- Chat: a tool-call id or name arriving on a later stream fragment repairs
  the open block instead of being discarded, so a skin that splits identity
  across fragments no longer produces a call answered with the synthesized
  block id.
- Responses: the terminal stream event is read tolerantly again — a
  document trimmed below the decodable shape completes from the streamed
  blocks with its id, usage, and status salvaged, and a gateway that
  flattens the document into the event itself is read field-by-field
  instead of failing or discarding a fully delivered answer.
- Responses: a streamed `message` item opens its text block on the first
  text that arrives, so a refusal-only or empty assistant message no longer
  emits an empty `Text` part the blocking decode of the same body omits.
- Responses: a text-only Tool message answering a custom tool call routes
  to `custom_tool_call_output` by the seen custom call ids as well as the
  declared names, the same rule the `ToolResult` path already applies.
- Streamed reasoning signatures replace instead of appending: every
  protocol sends each signature whole, so a blob repeated on a start
  snapshot and a delta no longer concatenates into a signature the
  provider rejects on replay — the reference decoders' behavior on both
  Anthropic and Bedrock.
- The AWS event-stream parser validates the prelude CRC as soon as the
  12-byte prelude arrives, so a corrupted in-bounds frame length fails the
  stream immediately instead of stalling silently until the idle timeout.
- Chat: text-only content always uses the plain string form, joining
  several text parts unseparated as the reference client did; the
  part-array form is reserved for messages carrying media, so strict
  text-only skins no longer receive a shape they reject.

Round-3 migration notes (documented differences, no code change):

- Anthropic requests no longer send the `prompt-caching-2024-07-31` beta
  header alongside `cache_control` markers — prompt caching is GA on the
  direct API. A gateway that still gates caching on that beta header would
  silently stop caching; add it back per request via
  `provider_options.anthropic.beta_headers` if one is in the path.
- The Anthropic codec no longer carries the reference client's special
  handling for non-Anthropic endpoints speaking the Anthropic protocol
  (bearer auth, no version header, no count-tokens, forced streaming for
  blocking calls). Skins of that shape route through the OpenAI-compatible
  codec instead; a catalog pairing `codec = "anthropic-messages"` with such
  an endpoint gets direct-API behavior.
- Anthropic `count_input_tokens` excludes the native structured-output
  configuration (`output_config`), which the count endpoint does not accept,
  so counts for `ResponseFormat::JsonSchema` requests slightly undercount
  the schema overhead. The reference client counted the schema because it
  rode as a synthetic tool.
- SSE framing is spec-strict: events are separated by blank lines, and
  multiple `data:` lines within one event join with a newline. A
  noncompliant skin that separates events with single newlines only — the
  old per-line framing tolerated this — now fails to parse.

### Round-2 parity fixes

A second differential review against the reference implementation
(`.ai/reviews/lithos-llm-vs-fabro-llm-round-2.md`, punch list in
`.ai/plans/lithos-llm-punch-list-2.md`) landed these on top of the round-1
work:

- Passthrough routes skip capability validation: the catalog cannot describe
  an uncataloged model, so tools, media, sampling, and structured output
  dispatch and the provider judges them.
- A `cache_breakpoints` model capability gates the OpenAI-compatible codec's
  Anthropic-style breakpoints. `caching = true` alone no longer rewrites
  string content into part arrays; entries for aggregator-fronted Anthropic
  models must now set both flags.
- Cost estimates price the speed the codec put on the wire, and the Chat
  codec reports the speed control it cannot express instead of silently
  billing a fast tier for a standard call.
- Cache buckets without a catalog rate bill at zero instead of the input
  rate, and the Anthropic and Bedrock protocols derive a missing cache-write
  rate as 1.25x input, restoring the reference billing policy.
- A 200 body without a Responses `output` array, a Chat choice without a
  message object or with a tool call missing its id or function name, and a
  Converse body without its output message are decode errors instead of
  successful empty responses.
- A refusal is a classified content-filter error on the Chat codec too, on
  both the blocking and streaming paths.
- A caller's request timeout expiring mid-stream keeps the never-retry rule
  and reports as a timeout; a usage snapshot no longer closes the
  stream-retry window before content exists.
- Streaming replay integrity: an unknown Anthropic block keeps its streamed
  `input`; each streamed Gemini thought signature seals its own reasoning
  part instead of concatenating; a lost OpenAI `output_item.added` recovers
  the call id and name from the terminal item event; and a Chat argument
  fragment for a never-opened slot fails the stream instead of fabricating a
  nameless call.
- `ReasoningContent` records the signature family that minted its signature
  (`signature_origin`), and each encoder skips a foreign-signed reasoning
  part with a warning instead of replaying a signature the provider rejects.
  Anthropic Messages and Bedrock Converse share one family, so failover
  between them keeps signatures. Parts persisted without an origin replay
  unchanged.
- Migration compatibility: `"tool_calls"` still deserializes as the
  tool-call finish reason, a stored `Warning` with `"code": null` loads, and
  a Gemini `thoughtSignature` persisted at the metadata top level still
  replays.
- Bedrock: `reasoning_effort` gets the effort-levels gate, the thinking
  budget translation, and forced-tool-choice suppression the Anthropic codec
  applies; `tool_choice: none` keeps `toolConfig` when the history carries
  tool blocks, since Converse requires it; streaming requests send
  `accept: application/vnd.amazon.eventstream` again.
- Whitespace-only system prompts are omitted again on Anthropic, Bedrock,
  and Gemini.
- Gemini `countTokens` carries the required nested
  `generateContentRequest.model` field.
- OpenAI Responses requests `reasoning.encrypted_content` unconditionally
  and preserves every reasoning item — summary-only ones included — so
  multi-turn tool calling with `store=false` survives an overlay catalog
  that omits the `reasoning` flag.
- An unknown Responses status keeps its spelling instead of collapsing into
  `stop`, and a stream whose terminal document lost its output still reports
  a tool-call finish reason from the assembled blocks.
- Usage detail counters clamp to their parent totals, so an inconsistent
  skin counter cannot inflate totals or estimated cost.

Migration notes: `json_schema` response formats are always `strict: true`
(the raw `response_format` provider option is the escape hatch); manual
`provider_options.anthropic.thinking` toggles on always-adaptive models now
fail at the provider instead of locally; `ReasoningContent` and
`ModelCapabilities` gained public fields, which breaks struct-literal
construction downstream.

### Added

- Named catalog layers through `CatalogBuilder::toml_layer`, with the layer
  name in parse and validation errors.
- Validated non-secret provider `default_headers` and typed provider
  `adapter_options` in the catalog.
- `ClientBuilder::enabled_providers` for building only the providers a
  deployment has configured, while keeping the complete catalog.
- `Client::resolve_route` for resolving a request's provider and model without
  dispatching it.
- Composite HTTP credentials with a primary authentication method plus extra
  credential headers.
- Lossless content: message names and tool-call ids, typed media sources,
  redacted reasoning, structured JSON parts, and provider-namespaced opaque
  parts for replay.
- Custom tool definitions as a typed kind alongside function tools.
- Request stop sequences, request metadata, and provider options keyed by the
  canonical provider id.
- Response `raw` payloads, separate request and token rate-limit resets, and
  provider-reported cost.
- Stable streaming content-block identity with explicit block boundaries and a
  single terminal completed response.
- Provider error categories for access, not found, quota, content filter,
  server, and response decode failures, plus the cloneable `ErrorData`
  projection.
- Provider-native input token counting for OpenAI Responses, Anthropic
  Messages, Gemini, and Bedrock Runtime.
- A `bedrock-aws` feature carrying the AWS credential chain and SigV4 signing.
- A wire-parity test suite covering each provider protocol against local mock
  endpoints.
- Default transport timeouts: a 30-second connect timeout and a 300-second
  stream-idle timeout, both configurable through the client builder.
- Anthropic beta headers through `provider_options.anthropic.beta_headers`;
  fast-speed requests add the fast-mode beta automatically.
- Per-speed pricing in the catalog schema. The builtin entries carry no fast
  rates yet: the reference priced a fast tier only for Opus models, and a
  missing tier falls back to the base rates.
- A `reasoning_effort_levels` model capability. Models with it take
  `output_config.effort`; reasoning models without it get a
  `thinking.budget_tokens` translation, and levels models default to adaptive
  thinking.
- `ReasoningEffort::Max`, making `xhigh` and `max` distinct Anthropic wire
  values again.
- A retry warning log before each attempt and an optional jitter setting on
  the retry policy.

### Changed

- A `refusal` stop reason is a classified content-filter error on every
  protocol, carrying the provider's explanation and the raw payload, instead
  of decoding as a successful empty response.
- `Retry-After` is honored exactly up to a 60-second cap; a longer wait
  surfaces the error instead of retrying against the provider's guidance.
- A complete-call request timeout is not retried; stream-establishment and
  stream-idle timeouts are.
- `FinishReason` serializes every value as one bare string, and unknown
  incoming strings parse instead of failing.
- Endpoint joining drops a version segment the configured base URL already
  carries, so gateway base URLs ending in `/v1` keep working.
- Gemini requests carry the reference default safety settings when the caller
  supplies none.
- Chat Completions sends developer messages as `system` and reports request
  metadata as unsupported instead of sending a field strict skins reject.

- `ClientBuilder::build` returns a `ClientBuild` carrying the client and every
  provider construction issue, instead of failing the whole client.
- `ClientBuilder::http_client` is now `ClientBuilder::http`.
- Token usage is five disjoint buckets: input, output, reasoning, cache read,
  and cache write.
- Bedrock uses one HTTP transport and codec for bearer and SigV4 requests.
- `reqwest` moved from 0.12 to 0.13.

### Fixed

- Audio, documents, and other content a provider protocol cannot carry now fail
  before dispatch instead of being dropped or replaced with placeholder text.
- A truncated stream reports an incomplete finish reason rather than `stop`.
- Parallel tool results merge into one turn for the protocols that alternate
  roles, instead of being sent as consecutive same-role turns.
- Bedrock `error` stream frames fail the stream instead of being ignored.
- Token counting refuses the same requests completion refuses.
- Sampling controls keep the decimal the caller wrote.
- `stop_sequence`, `RECITATION`, and Bedrock's `model_context_window_exceeded`
  stop reasons map to their finish reasons instead of falling through as
  unrecognized values, and Gemini infers a tool-call finish reason from
  function-call parts.
- A Gemini prompt block, an Anthropic body that is not a Messages response,
  and a Chat Completions 200 without choices are errors instead of successful
  empty responses.
- Bedrock cache points are gated on the model's caching capability, so
  passthrough models without prompt caching no longer receive requests AWS
  rejects.
- Bedrock validates historical tool names and ids against Converse's rules,
  carries JSON, image, and document tool-result content without a false
  flattening warning, and skips reasoning parts a tool result cannot hold.
- Chat Completions encodes `reasoning_effort`, decodes OpenRouter
  `reasoning_details` for lossless replay, and restores Anthropic-style cache
  breakpoints for aggregators fronting models that cache.
- OpenAI Responses preserves assistant message items with their ids and
  replays a turn's items in their original order, so reasoning items keep
  their required pairings.
- Anthropic tool results carry structured JSON, `max_tokens` defaults to the
  model's output limit, and forced tool choice suppresses the thinking
  configuration the endpoint would reject.
- Gemini recovers tool-result function names from the assistant turn, keeps
  the response id on streams, and synthesizes tool-call ids that stay unique
  across turns.
- The builtin catalog's gpt-5.6-luna pricing and context window, the
  claude-sonnet-4-6 limits, and the Bedrock model id (an inference profile
  with pricing) match the reference data; Anthropic cache writes bill at
  1.25x input.
- `Client::from_env()` accepts `GOOGLE_API_KEY` for Gemini and
  `BEDROCK_API_KEY` or the AWS default chain for Bedrock again.
- Canonical model ids outrank provider aliases in unqualified resolution, and
  Gemini long-context tiers count cached prompt tokens.
- A malformed 200 body is retryable, non-JSON error bodies keep their text
  for classification, a retried stream emits its bookkeeping events once, and
  the final SSE frame survives a stream that ends without its terminator.
- A request timeout expiring while a success body is still arriving keeps the
  complete path's never-retry rule instead of being retried as a decode
  failure.
- Gemini carries an all-JSON tool result in the `functionResponse` struct
  instead of flattening it to empty text.

### Removed

- The `aws-sdk-bedrockruntime` dependency and its request, response, and stream
  conversions.
- Local input token estimation. `count_input_tokens` now reports only
  provider-authoritative counts and returns `None` when a provider has no
  native endpoint.

### Initial groundwork

- Provider-neutral request, response, content, tool, and error types.
- A versioned provider and model catalog with recursive TOML overlays.
- OpenAI, Anthropic, Gemini, OpenAI-compatible, and optional Amazon Bedrock
  adapters.
- Runtime extension points for model resolution, credentials, adapters, and
  middleware.
- `Client::from_env()` for the built-in catalog and conventional provider
  environment variables.
- Retry, timeout, concurrency, tracing, and observer middleware.
- Catalog-only and provider-specific Cargo feature boundaries.
