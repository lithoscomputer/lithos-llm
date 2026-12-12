use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[cfg(feature = "runtime")]
use reqwest::header::HeaderMap;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use super::model::{ModelRecord, is_false};
use super::{CatalogError, CatalogModel, Endpoints, endpoints};
#[cfg(feature = "runtime")]
use crate::transport::{default_header_map, error_response};

macro_rules! string_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(
            Clone, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize,
        )]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_string(self) -> String {
                self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::new(value)
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self::new(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl std::borrow::Borrow<str> for $name {
            fn borrow(&self) -> &str {
                self.as_str()
            }
        }
    };
}

pub(crate) use string_id;

string_id!(ProviderId);
string_id!(ModelId);
string_id!(AdapterId);
string_id!(CodecId);

/// Built-in adapter identifiers.
///
/// An adapter owns transport and signing. `http` is the default and serves
/// every codec that speaks plain HTTPS with a bearer or header credential;
/// `bedrock` adds SigV4 signing and binary event-stream framing. Any other
/// id names a factory the application registers through
/// `ClientBuilder::adapter_factory`.
pub mod adapter_ids {
    pub const BEDROCK: &str = "bedrock";
    pub const HTTP: &str = "http";
}

/// Built-in wire codec identifiers.
///
/// A codec owns one wire protocol and serves one operation family: the
/// generation codecs serve `complete`, `stream`, and `count_input_tokens`;
/// the evaluation codecs serve `evaluate`. A provider lists the codecs its
/// host speaks in `codecs`, and each model row reaches a subset of them.
pub mod codec_ids {
    pub const ANTHROPIC_MESSAGES: &str = "anthropic-messages";
    pub const BEDROCK_CONVERSE: &str = "bedrock-converse";
    pub const GEMINI_GENERATE: &str = "gemini-generate";
    pub const OPENAI_CHAT: &str = "openai-chat";
    pub const OPENAI_RESPONSES: &str = "openai-responses";
    /// The Vercel AI Gateway's evaluation protocol, `POST
    /// /v4/ai/evaluation-model`.
    pub const VERCEL_EVALUATION: &str = "vercel-evaluation";
    /// TypeSafe's System One protocol, `POST /v1/systemone` on TypeSafe's
    /// own API or `POST /alpha/decisions` on OpenRouter, chosen by
    /// `codec_options.systemone.dialect`.
    pub const SYSTEMONE: &str = "systemone";
}

/// The operation family a codec serves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CodecFamily {
    /// `complete`, `stream`, and `count_input_tokens`.
    Generation,
    /// `evaluate`.
    Evaluation,
    /// A codec id this crate does not know: a custom adapter's own protocol
    /// name. Row codec derivation treats it as a generation codec, because
    /// custom adapters bypass codec selection and serve every operation
    /// themselves.
    Unknown,
}

/// The operation family of a codec id.
pub(crate) fn family(codec: &CodecId) -> CodecFamily {
    match codec.as_str() {
        codec_ids::ANTHROPIC_MESSAGES
        | codec_ids::BEDROCK_CONVERSE
        | codec_ids::GEMINI_GENERATE
        | codec_ids::OPENAI_CHAT
        | codec_ids::OPENAI_RESPONSES => CodecFamily::Generation,
        codec_ids::VERCEL_EVALUATION | codec_ids::SYSTEMONE => CodecFamily::Evaluation,
        _ => CodecFamily::Unknown,
    }
}

/// Whether a codec serves generation calls for row derivation: a known
/// generation codec or an unknown one.
pub(crate) fn serves_generation(codec: &CodecId) -> bool {
    family(codec) != CodecFamily::Evaluation
}

/// The adapter ids the schema named before `adapter` and `codecs` were
/// split, each with the codec it stood for. The loader rejects them with a
/// message naming the replacement.
const RETIRED_ADAPTER_IDS: [(&str, &str); 4] = [
    ("openai-compatible", codec_ids::OPENAI_CHAT),
    ("openai", codec_ids::OPENAI_RESPONSES),
    ("anthropic", codec_ids::ANTHROPIC_MESSAGES),
    ("gemini", codec_ids::GEMINI_GENERATE),
];

fn default_adapter() -> AdapterId {
    AdapterId::new(adapter_ids::HTTP)
}

fn default_codecs() -> Vec<CodecId> {
    vec![CodecId::new(codec_ids::OPENAI_CHAT)]
}

/// A resolved provider and model identity.
///
/// Handles order by provider, then model, so a sorted collection keyed by
/// handle lists one provider's rows together.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct ModelHandle {
    provider: ProviderId,
    model:    ModelId,
}

impl ModelHandle {
    pub fn new(provider: ProviderId, model: ModelId) -> Self {
        Self { provider, model }
    }

    pub fn provider(&self) -> &ProviderId {
        &self.provider
    }

    pub fn model(&self) -> &ModelId {
        &self.model
    }
}

impl fmt::Display for ModelHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/{}", self.provider, self.model)
    }
}

/// Deterministic application-owned extension metadata.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Metadata(BTreeMap<String, Value>);

impl Metadata {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn namespace<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>, MetadataError> {
        self.0
            .get(name)
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|source| MetadataError {
                namespace: name.to_owned(),
                source,
            })
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.0.get(name)
    }
}

/// An application metadata namespace has the wrong shape.
#[derive(Debug, Error)]
#[error("metadata namespace `{namespace}` is invalid")]
pub struct MetadataError {
    namespace: String,
    #[source]
    source:    serde_json::Error,
}

/// The authentication shape declared by a provider.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AuthScheme {
    None,
    Bearer {
        #[serde(default = "authorization_header")]
        header: String,
        #[serde(default = "bearer_prefix")]
        prefix: String,
    },
    /// The secret goes in the header `name`. With `accepts_bearer`, the
    /// provider also takes a bearer token as `authorization: Bearer`, which a
    /// `Credentials::bearer` credential selects: Anthropic takes an API key
    /// as `x-api-key` and a workload identity federation access token as a
    /// bearer token.
    Header {
        name:           String,
        #[serde(default, skip_serializing_if = "is_false")]
        accepts_bearer: bool,
    },
    Headers,
    Aws {
        region: Option<String>,
    },
    BedrockBearer,
}

fn authorization_header() -> String {
    "authorization".to_owned()
}

fn bearer_prefix() -> String {
    "Bearer ".to_owned()
}

fn enabled_by_default() -> bool {
    true
}

/// Parsing record whose models and provider identity are not yet validated.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ProviderRecord {
    display_name:      String,
    #[serde(default)]
    aliases:           Vec<String>,
    #[serde(default = "default_adapter")]
    adapter:           AdapterId,
    /// The retired one-codec field, accepted only so the loader can name
    /// its replacement instead of reporting an unknown field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    codec:             Option<String>,
    #[serde(default = "default_codecs")]
    codecs:            Vec<CodecId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    codec_options:     BTreeMap<CodecId, Value>,
    base_url:          String,
    auth:              AuthScheme,
    #[serde(default)]
    priority:          i32,
    #[serde(default)]
    allow_passthrough: bool,
    #[serde(default = "enabled_by_default", skip_serializing_if = "Clone::clone")]
    enabled:           bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stands_in_for:     Option<ProviderId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    api_key_url:       Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_model:     Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    default_headers:   BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    adapter_options:   Value,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    default_options:   serde_json::Map<String, Value>,
    #[serde(default, skip_serializing_if = "Metadata::is_empty")]
    metadata:          Metadata,
    #[serde(default)]
    models:            BTreeMap<ModelId, ModelRecord>,
}

/// Provider-level catalog facts.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogProvider {
    #[serde(skip)]
    id:                ProviderId,
    display_name:      String,
    #[serde(default)]
    aliases:           Vec<String>,
    adapter:           AdapterId,
    codecs:            Vec<CodecId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    codec_options:     BTreeMap<CodecId, Value>,
    base_url:          String,
    auth:              AuthScheme,
    #[serde(default)]
    priority:          i32,
    #[serde(default)]
    allow_passthrough: bool,
    #[serde(default = "enabled_by_default", skip_serializing_if = "Clone::clone")]
    enabled:           bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stands_in_for:     Option<ProviderId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    api_key_url:       Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_model:     Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    default_headers:   BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    adapter_options:   Value,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    default_options:   serde_json::Map<String, Value>,
    #[serde(default, skip_serializing_if = "Metadata::is_empty")]
    metadata:          Metadata,
    #[serde(default)]
    models:            BTreeMap<ModelId, CatalogModel>,
}

impl CatalogProvider {
    pub fn id(&self) -> &ProviderId {
        &self.id
    }

    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    /// The adapter that carries this provider's requests: `http` (the
    /// default), `bedrock`, or a custom factory id registered through
    /// `ClientBuilder::adapter_factory`.
    pub fn adapter(&self) -> &AdapterId {
        &self.adapter
    }

    /// The wire protocols this host speaks, in catalog order.
    ///
    /// Defaults to `["openai-chat"]`. The client picks one codec per call:
    /// the operation names the family, the row's [`CatalogModel::codecs`]
    /// gives the candidates, and this list's order breaks ties.
    pub fn codecs(&self) -> &[CodecId] {
        &self.codecs
    }

    /// Raw options for one of this provider's codecs.
    ///
    /// The catalog does not interpret these. Each codec constructor
    /// deserializes its own typed shape and reports its own errors. The
    /// value is [`Value::Null`] when the catalog declares no options for
    /// `codec`. Every key of `codec_options` names a codec in
    /// [`codecs`](Self::codecs); the loader rejects any other.
    pub fn codec_options(&self, codec: &CodecId) -> &Value {
        self.codec_options.get(codec).unwrap_or(&Value::Null)
    }

    /// The inference endpoint of `codec` on this provider, with its
    /// [`codec_options`](Self::codec_options) applied.
    ///
    /// `None` when this provider does not list `codec`, when the codec has no
    /// single inference path (Gemini and Bedrock put the model in the path,
    /// and the evaluation codecs serve no generation), and when its options
    /// are invalid. Join the path to [`base_url`](Self::base_url), or to a
    /// replacement for it, with [`Endpoints::inference_url`].
    pub fn endpoints(&self, codec: &CodecId) -> Option<Endpoints> {
        if !self.codecs.contains(codec) {
            return None;
        }
        endpoints::for_codec(codec, self.codec_options(codec))
    }

    /// The listed codecs that serve generation calls, in catalog order.
    pub(crate) fn generation_codecs(&self) -> impl Iterator<Item = &CodecId> {
        self.codecs.iter().filter(|codec| serves_generation(codec))
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn auth(&self) -> &AuthScheme {
        &self.auth
    }

    pub fn priority(&self) -> i32 {
        self.priority
    }

    pub fn allows_passthrough(&self) -> bool {
        self.allow_passthrough
    }

    /// Whether the catalog offers this provider at all.
    ///
    /// A disabled provider stays in the catalog for inspection, but the
    /// client builds no adapter for it and the resolver refuses every route
    /// to it. Built-in providers that need deployment-specific setup ship
    /// disabled; an application or operator overlay turns one on with
    /// `enabled = true`.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Another provider this one answers for when that provider is not
    /// available.
    ///
    /// The resolver reroutes an explicit or default route for the named
    /// provider onto this one when the named provider has no adapter. The
    /// OpenAI Codex deployment stands in for `openai`, so a request for
    /// `openai/gpt-5.6-sol` reaches the ChatGPT-subscription path when the
    /// application holds an OAuth credential but no platform API key.
    pub fn stands_in_for(&self) -> Option<&ProviderId> {
        self.stands_in_for.as_ref()
    }

    /// Where an operator obtains an API key for this provider.
    pub fn api_key_url(&self) -> Option<&str> {
        self.api_key_url.as_deref()
    }

    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// Headers applied to every request for this provider.
    ///
    /// These are ordinary catalog data. They are not secret, they are not
    /// redacted, and they can appear in debug output and logs. Keep API keys
    /// and other secrets in credentials instead. Credential headers are applied
    /// after these and win a collision.
    ///
    /// Names and values are validated when the catalog is built.
    pub fn default_headers(&self) -> &BTreeMap<String, String> {
        &self.default_headers
    }

    /// The [`default_headers`](Self::default_headers) as a [`HeaderMap`],
    /// converted the way the client converts them for a request.
    ///
    /// This is for callers that make their own requests to a provider, such
    /// as a proxy. The values are not secret, so none is marked sensitive.
    /// Pair it with
    /// [`Credentials::http_headers`](crate::credentials::Credentials::http_headers)
    /// and extend this map with the credential headers so they win a
    /// collision, as the client does.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Configuration`](crate::types::ErrorKind::Configuration)
    /// when a header name or value is not valid HTTP. A built catalog has
    /// already rejected such headers.
    #[cfg(feature = "runtime")]
    pub fn default_http_headers(&self) -> Result<HeaderMap, crate::Error> {
        default_header_map(&self.id, &self.default_headers)
    }

    /// The error the client reports for an HTTP error response from this
    /// provider, for callers that make their own requests to it, such as a
    /// proxy that decides whether to fail over.
    ///
    /// `status`, `headers`, and `body` are the response's, as received. The
    /// error's [`kind`](crate::Error::kind) says what failed, such as
    /// [`RateLimit`](crate::types::ErrorKind::RateLimit) for a throttle and
    /// [`QuotaExceeded`](crate::types::ErrorKind::QuotaExceeded) for an
    /// account out of credit, which waiting never clears;
    /// [`retry_classification`](crate::Error::retry_classification) says
    /// whether the same request may be sent again; and
    /// [`provider_retry_after`](crate::Error::provider_retry_after) is the
    /// wait the provider advised, from `Retry-After` as seconds or an HTTP
    /// date, or for a 429 without one, from its rate-limit reset headers.
    /// The provider's message, code, and body are on the error too.
    #[cfg(feature = "runtime")]
    pub fn error_from_response(
        &self,
        status: u16,
        headers: &HeaderMap,
        body: &[u8],
    ) -> crate::Error {
        error_response(self, status, headers, body)
    }

    /// Raw adapter options for this provider.
    ///
    /// These are transport concerns: how the adapter dispatches, not what
    /// goes in a request body. Options that change the wire protocol belong
    /// in [`codec_options`](Self::codec_options) under their codec's id. The
    /// catalog does not interpret either table. Each adapter factory
    /// deserializes its own typed shape and reports its own errors. The
    /// value is [`Value::Null`] when the catalog declares no options.
    pub fn adapter_options(&self) -> &Value {
        &self.adapter_options
    }

    /// Default request options for this provider's own namespace.
    ///
    /// Codecs treat these exactly like request-level
    /// [`provider_options`](crate::Request::provider_options) for this
    /// provider, except that request-level values win a collision. This is
    /// where a catalog turns off a gateway behavior for every request, such
    /// as Venice's injected system prompt:
    ///
    /// ```toml
    /// [providers.venice.default_options]
    /// venice_parameters = { include_venice_system_prompt = false }
    /// ```
    ///
    /// Control keys such as `auto_cache` work here too and are consumed, not
    /// sent.
    pub fn default_options(&self) -> &serde_json::Map<String, Value> {
        &self.default_options
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    pub fn models(&self) -> impl ExactSizeIterator<Item = &CatalogModel> {
        self.models.values()
    }

    /// Finds a model by canonical id only.
    pub(super) fn model_by_id(&self, id: &ModelId) -> Option<&CatalogModel> {
        self.models.get(id)
    }

    /// Finds a model by canonical id, alias, or wire id, in that order.
    ///
    /// The wire id (`api_model`) resolves so a selector copied from provider
    /// documentation — `us.anthropic.claude-sonnet-4-6` on Bedrock — lands on
    /// the catalog entry that prices and describes it, rather than falling
    /// through to passthrough with no pricing or capabilities.
    pub fn model(&self, selector: &str) -> Option<&CatalogModel> {
        self.models
            .get(selector)
            .or_else(|| {
                self.models
                    .values()
                    .find(|model| model.aliases().iter().any(|alias| alias == selector))
            })
            .or_else(|| {
                self.models
                    .values()
                    .find(|model| model.api_model() == selector)
            })
    }

    pub(super) fn try_from_record(
        id: ProviderId,
        record: ProviderRecord,
    ) -> Result<Self, CatalogError> {
        super::validate_identifier("provider", id.as_str(), false)?;
        if record.display_name.trim().is_empty() {
            return Err(CatalogError::EmptyDisplayName {
                item: id.to_string(),
            });
        }
        if record.base_url.trim().is_empty() {
            return Err(CatalogError::EmptyBaseUrl {
                provider: id.clone(),
            });
        }
        for alias in &record.aliases {
            super::validate_identifier("provider alias", alias, false)?;
        }
        if let Some(codec) = record.codec {
            return Err(CatalogError::RemovedCodecField {
                provider: id.clone(),
                codec,
            });
        }
        if let Some((_, codec)) = RETIRED_ADAPTER_IDS
            .iter()
            .find(|(retired, _)| *retired == record.adapter.as_str())
        {
            return Err(CatalogError::RemovedAdapterId {
                provider: id.clone(),
                adapter:  record.adapter,
                codec:    CodecId::new(*codec),
            });
        }
        super::validate_identifier("adapter", record.adapter.as_str(), false)?;
        if record.codecs.is_empty() {
            return Err(CatalogError::EmptyCodecs {
                provider: id.clone(),
            });
        }
        for codec in &record.codecs {
            super::validate_identifier("codec", codec.as_str(), false)?;
        }
        if let Some(codec) = record
            .codec_options
            .keys()
            .find(|codec| !record.codecs.contains(codec))
        {
            return Err(CatalogError::UnknownCodecOptions {
                provider: id.clone(),
                codec:    codec.clone(),
            });
        }
        super::validate_default_headers(&id, &record.default_headers)?;
        let mut selectors = record
            .models
            .keys()
            .map(ToString::to_string)
            .collect::<BTreeSet<_>>();
        let mut models = BTreeMap::new();
        for (model_id, raw) in record.models {
            let model =
                CatalogModel::try_from_record(id.clone(), model_id.clone(), raw, &record.codecs)?;
            for alias in model.aliases() {
                if !selectors.insert(alias.clone()) {
                    return Err(CatalogError::DuplicateModelSelector {
                        provider: id.clone(),
                        selector: alias.clone(),
                    });
                }
            }
            models.insert(model_id, model);
        }
        if let Some(default_model) = &record.default_model
            && !models.contains_key(default_model.as_str())
        {
            return Err(CatalogError::UnknownDefaultModel {
                provider: id.clone(),
                model:    default_model.clone(),
            });
        }
        if record.stands_in_for.as_ref() == Some(&id) {
            return Err(CatalogError::StandsInForItself {
                provider: id.clone(),
            });
        }
        Ok(Self {
            id,
            models,
            display_name: record.display_name,
            aliases: record.aliases,
            adapter: record.adapter,
            codecs: record.codecs,
            codec_options: record.codec_options,
            base_url: record.base_url,
            auth: record.auth,
            priority: record.priority,
            allow_passthrough: record.allow_passthrough,
            enabled: record.enabled,
            stands_in_for: record.stands_in_for,
            api_key_url: record.api_key_url,
            default_model: record.default_model,
            default_headers: record.default_headers,
            adapter_options: record.adapter_options,
            default_options: record.default_options,
            metadata: record.metadata,
        })
    }
}
