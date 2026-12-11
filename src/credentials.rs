//! Secret-safe credential resolution.
//!
//! A [`CredentialProvider`] answers one question per provider attempt: what
//! credentials to send. [`readiness`] asks it once for every provider up front,
//! so an application can list which providers it can serve and report the
//! ones whose stored material cannot be used.

mod anthropic_federation;

use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;
#[cfg(feature = "environment-credentials")]
use std::{env, mem};

/// The attribute an implementation of [`CredentialProvider`] needs, so an
/// application implements the trait without depending on `async-trait`
/// itself:
///
/// ```
/// use lithos_llm::catalog::CatalogProvider;
/// use lithos_llm::credentials::{
///     CredentialError, CredentialProvider, Credentials, SecretValue, async_trait,
/// };
///
/// struct Vault;
///
/// #[async_trait]
/// impl CredentialProvider for Vault {
///     async fn credentials(
///         &self,
///         _provider: &CatalogProvider,
///     ) -> Result<Credentials, CredentialError> {
///         Ok(Credentials::bearer(SecretValue::new("from-the-vault")))
///     }
/// }
/// ```
pub use async_trait::async_trait;
use reqwest::header::HeaderMap;
use thiserror::Error;

pub use self::anthropic_federation::{AnthropicFederation, IdentityTokenFile, IdentityTokenSource};
#[cfg(feature = "environment-credentials")]
use crate::catalog::AuthScheme;
use crate::catalog::{CatalogProvider, ProviderId};
use crate::transport::credential_header_map;

/// A secret string whose debug output is always redacted.
#[derive(Clone, Eq, PartialEq)]
pub struct SecretValue(String);

impl SecretValue {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Exposes the secret for an outbound authentication boundary.
    pub fn expose_secret(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SecretValue(<redacted>)")
    }
}

/// One resolved secret HTTP header.
#[derive(Clone, Eq, PartialEq)]
pub struct CredentialHeader {
    pub name:  String,
    pub value: SecretValue,
}

impl CredentialHeader {
    /// Builds one secret header from a name and a secret value.
    pub fn new(name: impl Into<String>, value: SecretValue) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

impl fmt::Debug for CredentialHeader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialHeader")
            .field("name", &self.name)
            .field("value", &"<redacted>")
            .finish()
    }
}

/// The primary HTTP authentication method for one provider attempt.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum HttpAuthentication {
    /// The provider needs no primary authentication header.
    None,
    /// The secret is sent through the provider's bearer header.
    Bearer(SecretValue),
    /// The secret is sent through one named header.
    Header(CredentialHeader),
}

impl fmt::Debug for HttpAuthentication {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => formatter.write_str("HttpAuthentication::None"),
            Self::Bearer(_) => formatter.write_str("HttpAuthentication::Bearer(<redacted>)"),
            Self::Header(header) => formatter
                .debug_tuple("HttpAuthentication::Header")
                .field(&header.name)
                .finish(),
        }
    }
}

/// Resolved HTTP authentication plus any extra credential headers.
///
/// Extra headers are applied after the primary authentication header, in the
/// order they were added. They carry secrets such as OpenAI organization and
/// project identifiers or proxy tokens.
#[derive(Clone, Eq, PartialEq)]
pub struct HttpCredentials {
    pub auth:          HttpAuthentication,
    pub extra_headers: Vec<CredentialHeader>,
}

impl HttpCredentials {
    /// Builds credentials with one authentication method and no extra headers.
    pub fn new(auth: HttpAuthentication) -> Self {
        Self {
            auth,
            extra_headers: Vec::new(),
        }
    }

    /// Adds one extra credential header.
    #[must_use]
    pub fn with_header(mut self, header: CredentialHeader) -> Self {
        self.extra_headers.push(header);
        self
    }
}

impl fmt::Debug for HttpCredentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self
            .extra_headers
            .iter()
            .map(|header| header.name.as_str())
            .collect();
        formatter
            .debug_struct("HttpCredentials")
            .field("auth", &self.auth)
            .field("extra_header_names", &names)
            .finish()
    }
}

/// Resolved credentials for one provider attempt.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum Credentials {
    /// Header-based credentials for an ordinary HTTP provider.
    Http(HttpCredentials),
    /// AWS credentials taken from the default provider chain.
    AwsDefaultChain { region: Option<String> },
    /// A long-lived Amazon Bedrock API key.
    BedrockBearer(SecretValue),
}

impl Credentials {
    /// Builds credentials that send no authentication and no extra headers.
    pub fn none() -> Self {
        Self::Http(HttpCredentials::new(HttpAuthentication::None))
    }

    /// Builds bearer credentials with no extra headers.
    pub fn bearer(secret: SecretValue) -> Self {
        Self::Http(HttpCredentials::new(HttpAuthentication::Bearer(secret)))
    }

    /// Builds single-header credentials with no extra headers.
    pub fn header(header: CredentialHeader) -> Self {
        Self::Http(HttpCredentials::new(HttpAuthentication::Header(header)))
    }

    /// Builds unauthenticated credentials that send every given header.
    ///
    /// This is the multi-header path for providers that authenticate through
    /// several proxy headers rather than one primary header.
    pub fn headers(headers: impl IntoIterator<Item = CredentialHeader>) -> Self {
        Self::Http(HttpCredentials {
            auth:          HttpAuthentication::None,
            extra_headers: headers.into_iter().collect(),
        })
    }

    /// The HTTP headers these credentials authenticate a request to
    /// `provider` with, shaped by its catalog authentication scheme.
    ///
    /// This is the header set the client sends, for callers that make their
    /// own requests to a provider, such as a proxy. A bearer scheme gives one
    /// header carrying the scheme's prefix and the secret, such as
    /// `authorization: Bearer <key>`; a header scheme gives its named header,
    /// such as `x-api-key`. Extra credential headers follow, and a later header
    /// with the same name replaces an earlier one. Every value is marked
    /// sensitive.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Authentication`](crate::types::ErrorKind::Authentication)
    /// when the credentials do not match the provider's scheme.
    /// [`ErrorKind::Configuration`](crate::types::ErrorKind::Configuration)
    /// when a header name or value is not valid HTTP, and for AWS
    /// default-chain credentials, which sign a request rather than add a
    /// header.
    pub fn http_headers(&self, provider: &CatalogProvider) -> Result<HeaderMap, crate::Error> {
        credential_header_map(provider.id(), provider.auth(), self)
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(credentials) => formatter
                .debug_tuple("Credentials::Http")
                .field(credentials)
                .finish(),
            Self::AwsDefaultChain { region } => formatter
                .debug_struct("Credentials::AwsDefaultChain")
                .field("region", region)
                .finish(),
            Self::BedrockBearer(_) => formatter.write_str("Credentials::BedrockBearer(<redacted>)"),
        }
    }
}

/// Supplies credentials for each provider attempt.
///
/// Instances may serve concurrent calls. Resolve secrets lazily so each retry
/// can observe refreshed credentials. If caching or refresh is needed, the
/// implementation owns its synchronization and expiry policy. Never log secret
/// material or include it in error messages.
#[async_trait]
pub trait CredentialProvider: Send + Sync {
    /// Returns credentials matching the provider's declared authentication
    /// scheme.
    ///
    /// This future may be dropped when a call is cancelled or times out. Do not
    /// block a runtime thread or detach refresh work without an explicit owner.
    /// A failed refresh must not leave shared credential state partially
    /// updated.
    ///
    /// # Errors
    ///
    /// Return [`CredentialError`] for missing or invalid credentials or refresh
    /// failures. Preserve a useful source without exposing secrets. Return
    /// `Credentials::none()` only when no authentication is intended, not as a
    /// substitute for a failed credential lookup.
    async fn credentials(&self, provider: &CatalogProvider)
    -> Result<Credentials, CredentialError>;

    /// Whether this store holds material for `provider`, without saying
    /// whether that material works.
    ///
    /// The default resolves the credentials and reports success. A store
    /// whose resolution has side effects or cost, such as refreshing an OAuth
    /// token, should override this with a cheaper check so that listings and
    /// startup diagnostics do not trigger a refresh.
    async fn is_configured(&self, provider: &CatalogProvider) -> bool {
        self.credentials(provider).await.is_ok()
    }
}

/// A provider that supplies no authentication.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoCredentials;

#[async_trait]
impl CredentialProvider for NoCredentials {
    async fn credentials(
        &self,
        _provider: &CatalogProvider,
    ) -> Result<Credentials, CredentialError> {
        Ok(Credentials::none())
    }
}

/// Fixed credentials for tests, local providers, and application-managed
/// secrets.
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct StaticCredentials {
    credentials: BTreeMap<ProviderId, Credentials>,
}

impl StaticCredentials {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, provider: impl Into<ProviderId>, credentials: Credentials) -> Self {
        self.credentials.insert(provider.into(), credentials);
        self
    }
}

#[async_trait]
impl CredentialProvider for StaticCredentials {
    async fn credentials(
        &self,
        provider: &CatalogProvider,
    ) -> Result<Credentials, CredentialError> {
        self.credentials
            .get(provider.id())
            .cloned()
            .ok_or_else(|| CredentialError::NotConfigured {
                provider: provider.id().clone(),
            })
    }

    async fn is_configured(&self, provider: &CatalogProvider) -> bool {
        self.credentials.contains_key(provider.id())
    }
}

/// Resolves the secrets each provider conventionally expects from a
/// name-to-value store.
///
/// The table says which named secrets a provider wants and how they shape into
/// its authentication: OpenAI takes a bearer token from `OPENAI_API_KEY`,
/// Anthropic an `x-api-key` header from `ANTHROPIC_API_KEY`, Modal two headers
/// from `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. That knowledge belongs to
/// the library. Where a named secret lives belongs to the application: the
/// default lookup reads the process environment, and
/// [`with_lookup`](Self::with_lookup) swaps in any other store keyed by the
/// same names, such as an encrypted vault.
///
/// A provider holds an ordered chain of mappings. The first mapping that
/// resolves wins, so a provider can name a preferred secret, one or more
/// fallback secrets, and a final mapping that needs no secret at all.
///
/// A provider the table does not list, such as one an application adds
/// through a catalog overlay, reads a name derived from its id: `acme` reads
/// `ACME_API_KEY`, and `my-gateway` reads `MY_GATEWAY_API_KEY`. The derived
/// secret shapes into whatever the provider's `auth` scheme takes. A provider
/// whose scheme is `none` needs no secret, and one whose scheme is `headers`
/// or `aws` has no single secret to derive, so those stay not configured
/// unless the table names them.
#[cfg(feature = "environment-credentials")]
#[derive(Clone)]
pub struct ConventionalCredentials {
    specs:  BTreeMap<ProviderId, Vec<EnvironmentSpec>>,
    lookup: Arc<SecretStore>,
}

/// A name-to-value secret store. `None` means the store holds no such secret,
/// and an empty or whitespace-only value reads the same way.
#[cfg(feature = "environment-credentials")]
type SecretStore = dyn Fn(&str) -> Option<String> + Send + Sync;

#[cfg(feature = "environment-credentials")]
impl fmt::Debug for ConventionalCredentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ConventionalCredentials")
            .field("specs", &self.specs)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "environment-credentials")]
impl ConventionalCredentials {
    /// The conventional mappings for every built-in provider, read from the
    /// process environment.
    ///
    /// Gemini reads `GEMINI_API_KEY` and falls back to `GOOGLE_API_KEY`.
    /// Bedrock reads `AWS_BEARER_TOKEN_BEDROCK`, the name the AWS tools use,
    /// and falls back to `BEDROCK_API_KEY`. With the `bedrock-aws` feature,
    /// Bedrock falls back once more to the AWS default credential chain, so a
    /// host with only an instance role or a profile still resolves.
    /// `bedrock-openai` reads the same key variables as plain HTTP bearer
    /// credentials and has no AWS default-chain fallback. Ollama needs no key.
    pub fn new() -> Self {
        let builder = ConventionalCredentialsBuilder::default()
            .bearer("openai", "OPENAI_API_KEY")
            .header("anthropic", "x-api-key", "ANTHROPIC_API_KEY")
            .bearer("fireworks", "FIREWORKS_API_KEY")
            .bearer("deepseek", "DEEPSEEK_API_KEY")
            .bearer("inception", "INCEPTION_API_KEY")
            .bearer("minimax", "MINIMAX_API_KEY")
            .bearer("zai", "ZAI_API_KEY")
            .bearer("poolside", "POOLSIDE_API_KEY")
            .bearer("litellm", "LITELLM_API_KEY")
            // Local Ollama serves requests without an authentication secret.
            .with_http(ProviderId::new("ollama"), |_| {})
            // Mantle uses HTTP bearer auth; the Converse credential variant
            // and its AWS default-chain fallback cannot be used here.
            .bearer("bedrock-openai", "AWS_BEARER_TOKEN_BEDROCK")
            .or_bearer("bedrock-openai", "BEDROCK_API_KEY")
            .header("gemini", "x-goog-api-key", "GEMINI_API_KEY")
            .or_header("gemini", "x-goog-api-key", "GOOGLE_API_KEY")
            .header("modal", "Modal-Key", "MODAL_TOKEN_ID")
            .header("modal", "Modal-Secret", "MODAL_TOKEN_SECRET")
            .bearer("moonshot", "MOONSHOT_API_KEY")
            .or_bearer("moonshot", "KIMI_API_KEY")
            .bearer("openrouter", "OPENROUTER_API_KEY")
            .bearer("particle", "PARTICLE_API_KEY")
            .bearer("typesafe", "TYPESAFE_API_KEY")
            .bearer("venice", "VENICE_API_KEY")
            // Vercel documents `AI_GATEWAY_API_KEY`; a Vercel deployment can
            // present its OIDC token as the same bearer instead.
            .bearer("vercel", "AI_GATEWAY_API_KEY")
            .or_bearer("vercel", "VERCEL_OIDC_TOKEN")
            .bedrock_bearer("bedrock", "AWS_BEARER_TOKEN_BEDROCK")
            .or_bedrock_bearer("bedrock", "BEDROCK_API_KEY");
        #[cfg(feature = "bedrock-aws")]
        let builder = builder.or_aws_default_chain("bedrock", None);
        builder.build()
    }

    /// A table with no mappings, to be filled through the builder.
    pub fn builder() -> ConventionalCredentialsBuilder {
        ConventionalCredentialsBuilder::default()
    }

    /// Reads every named secret through `lookup` instead of the process
    /// environment.
    ///
    /// The names stay the conventional ones, so a vault that stores a key
    /// under `OPENAI_API_KEY` serves the same table the environment would.
    /// `None` means the store holds no such secret, and so does an empty or
    /// whitespace-only value, as for an environment variable that is set to
    /// nothing. A store that cannot be read should return `None` too and
    /// report its own failure elsewhere.
    #[must_use]
    pub fn with_lookup(
        mut self,
        lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.lookup = Arc::new(lookup);
        self
    }

    /// The secret names `provider` reads, preferred name first, with no
    /// repeats.
    ///
    /// An install flow shows these to an operator and writes under the first
    /// one. A provider the table does not list yields its derived name when
    /// its `auth` scheme takes one secret, and nothing otherwise. A provider
    /// that needs no secret yields an empty list.
    pub fn secret_names(&self, provider: &CatalogProvider) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for spec in self.specs_for(provider) {
            for name in spec.secret_names() {
                if !names.iter().any(|known| known == name) {
                    names.push(name.to_owned());
                }
            }
        }
        names
    }

    /// Whether the table lists `provider` itself, as opposed to deriving a
    /// name for it.
    pub fn knows(&self, provider: &ProviderId) -> bool {
        self.specs
            .get(provider)
            .is_some_and(|specs| !specs.is_empty())
    }

    /// The conventional secret name for a provider the table does not list:
    /// the provider id in upper case with `-` and `.` as `_`, then
    /// `_API_KEY`.
    pub fn derived_secret_name(provider: &ProviderId) -> String {
        let mut name: String = provider
            .as_str()
            .chars()
            .map(|character| match character {
                '-' | '.' => '_',
                other => other.to_ascii_uppercase(),
            })
            .collect();
        name.push_str("_API_KEY");
        name
    }

    /// The mappings for `provider`: the table's when it lists the provider,
    /// otherwise one derived from the provider's auth scheme.
    fn specs_for(&self, provider: &CatalogProvider) -> Vec<EnvironmentSpec> {
        if let Some(specs) = self
            .specs
            .get(provider.id())
            .filter(|specs| !specs.is_empty())
        {
            return specs.clone();
        }
        let name = Self::derived_secret_name(provider.id());
        match provider.auth() {
            AuthScheme::Bearer { .. } => vec![EnvironmentSpec::Http(HttpSpec {
                auth:          HttpAuthSpec::Bearer(name),
                extra_headers: Vec::new(),
            })],
            AuthScheme::Header { name: header, .. } => vec![EnvironmentSpec::Http(HttpSpec {
                auth:          HttpAuthSpec::Header(header.clone(), name),
                extra_headers: Vec::new(),
            })],
            AuthScheme::BedrockBearer => vec![EnvironmentSpec::BedrockBearer(name)],
            AuthScheme::None => vec![EnvironmentSpec::Http(HttpSpec::default())],
            _ => Vec::new(),
        }
    }

    /// Resolves one provider's chain.
    ///
    /// The first mapping that resolves wins. When every mapping fails, the
    /// failure of the first one is reported, because that mapping names the
    /// secret the provider expects.
    fn resolve(&self, provider: &CatalogProvider) -> Result<Credentials, CredentialError> {
        let specs = self.specs_for(provider);
        if specs.is_empty() {
            return Err(CredentialError::NotConfigured {
                provider: provider.id().clone(),
            });
        }
        let read: SecretLookup<'_> = &|name| (self.lookup)(name);
        let mut first_error = None;
        for spec in &specs {
            match spec.resolve(provider.id(), read) {
                Ok(credentials) => return Ok(credentials),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        Err(
            first_error.unwrap_or_else(|| CredentialError::NotConfigured {
                provider: provider.id().clone(),
            }),
        )
    }
}

#[cfg(feature = "environment-credentials")]
impl Default for ConventionalCredentials {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "environment-credentials")]
#[async_trait]
impl CredentialProvider for ConventionalCredentials {
    async fn credentials(
        &self,
        provider: &CatalogProvider,
    ) -> Result<Credentials, CredentialError> {
        self.resolve(provider)
    }
}

/// Reads one named secret.
///
/// Every lookup goes through one of these, so a test can resolve a chain
/// against a fixed store.
#[cfg(feature = "environment-credentials")]
type SecretLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

#[cfg(feature = "environment-credentials")]
#[derive(Clone, Debug)]
enum EnvironmentSpec {
    Http(HttpSpec),
    AwsDefaultChain(Option<String>),
    BedrockBearer(String),
}

#[cfg(feature = "environment-credentials")]
impl EnvironmentSpec {
    fn resolve(
        &self,
        provider: &ProviderId,
        read: SecretLookup<'_>,
    ) -> Result<Credentials, CredentialError> {
        match self {
            Self::Http(spec) => spec.resolve(provider, read).map(Credentials::Http),
            Self::AwsDefaultChain(region) => Ok(Credentials::AwsDefaultChain {
                region: region.clone(),
            }),
            Self::BedrockBearer(name) => {
                read_secret(provider, name, read).map(Credentials::BedrockBearer)
            }
        }
    }

    /// The secret names this mapping reads, in the order it reads them.
    fn secret_names(&self) -> Vec<&str> {
        match self {
            Self::Http(spec) => {
                let mut names = match &spec.auth {
                    HttpAuthSpec::None => Vec::new(),
                    HttpAuthSpec::Bearer(name) | HttpAuthSpec::Header(_, name) => {
                        vec![name.as_str()]
                    }
                };
                names.extend(spec.extra_headers.iter().map(|(_, name)| name.as_str()));
                names
            }
            Self::AwsDefaultChain(_) => Vec::new(),
            Self::BedrockBearer(name) => vec![name.as_str()],
        }
    }
}

/// The mapping for one HTTP provider.
///
/// Every header is stored as a header name paired with the secret name that
/// holds its value.
#[cfg(feature = "environment-credentials")]
#[derive(Clone, Debug, Default)]
struct HttpSpec {
    auth:          HttpAuthSpec,
    extra_headers: Vec<(String, String)>,
}

#[cfg(feature = "environment-credentials")]
#[derive(Clone, Debug, Default)]
enum HttpAuthSpec {
    #[default]
    None,
    Bearer(String),
    Header(String, String),
}

#[cfg(feature = "environment-credentials")]
impl HttpSpec {
    fn resolve(
        &self,
        provider: &ProviderId,
        read: SecretLookup<'_>,
    ) -> Result<HttpCredentials, CredentialError> {
        let auth = match &self.auth {
            HttpAuthSpec::None => HttpAuthentication::None,
            HttpAuthSpec::Bearer(name) => {
                HttpAuthentication::Bearer(read_secret(provider, name, read)?)
            }
            HttpAuthSpec::Header(header, name) => HttpAuthentication::Header(
                CredentialHeader::new(header.clone(), read_secret(provider, name, read)?),
            ),
        };
        let extra_headers = self
            .extra_headers
            .iter()
            .map(|(header, name)| {
                Ok(CredentialHeader::new(
                    header.clone(),
                    read_secret(provider, name, read)?,
                ))
            })
            .collect::<Result<Vec<_>, CredentialError>>()?;
        Ok(HttpCredentials {
            auth,
            extra_headers,
        })
    }
}

/// Reads one named secret, treating an empty or whitespace-only value, such as
/// `OPENAI_API_KEY=`, as unset. A non-blank value is kept exactly as stored.
#[cfg(feature = "environment-credentials")]
fn read_secret(
    provider: &ProviderId,
    name: &str,
    read: SecretLookup<'_>,
) -> Result<SecretValue, CredentialError> {
    read(name)
        .filter(|value| !value.trim().is_empty())
        .map(SecretValue::new)
        .ok_or_else(|| CredentialError::MissingSecret {
            provider: provider.clone(),
            name:     name.to_owned(),
        })
}

/// Builds the per-provider secret mappings of a [`ConventionalCredentials`].
///
/// The `bearer`, `header`, `bearer_header`, `aws_default_chain`, and
/// `bedrock_bearer` methods write the provider's primary mapping. The `or_`
/// methods append a fallback mapping, tried in the order it was added when
/// every earlier mapping finds no secret. Names are secret names: environment
/// variables under the default lookup, keys of whatever store
/// [`ConventionalCredentials::with_lookup`] installs otherwise.
#[cfg(feature = "environment-credentials")]
#[derive(Default)]
#[must_use]
pub struct ConventionalCredentialsBuilder {
    specs: BTreeMap<ProviderId, Vec<EnvironmentSpec>>,
}

#[cfg(feature = "environment-credentials")]
impl ConventionalCredentialsBuilder {
    /// Reads the provider's bearer secret from `name`.
    ///
    /// A header already registered as the provider's primary authentication
    /// header becomes an extra header, so header and bearer registrations can
    /// be made in either order.
    pub fn bearer(self, provider: impl Into<ProviderId>, name: impl Into<String>) -> Self {
        self.with_http(provider.into(), |spec| {
            if let HttpAuthSpec::Header(header, source) = mem::take(&mut spec.auth) {
                spec.extra_headers.insert(0, (header, source));
            }
            spec.auth = HttpAuthSpec::Bearer(name.into());
        })
    }

    /// Reads one provider header from `name`.
    ///
    /// The first header registered for a provider becomes its primary
    /// authentication header. Later headers become extra headers, as do all
    /// headers registered alongside a bearer secret.
    pub fn header(
        self,
        provider: impl Into<ProviderId>,
        header: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        self.with_http(provider.into(), |spec| {
            let pair = (header.into(), name.into());
            if matches!(spec.auth, HttpAuthSpec::None) {
                spec.auth = HttpAuthSpec::Header(pair.0, pair.1);
            } else {
                spec.extra_headers.push(pair);
            }
        })
    }

    /// Reads one extra provider header from `name`.
    ///
    /// The header is always an extra header, so it accompanies a bearer secret
    /// registered through [`Self::bearer`] rather than replacing it. Provider
    /// account identifiers such as the OpenAI organization and project headers
    /// use this method.
    pub fn bearer_header(
        self,
        provider: impl Into<ProviderId>,
        header: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        self.with_http(provider.into(), |spec| {
            spec.extra_headers.push((header.into(), name.into()));
        })
    }

    /// Reads one fallback provider header from `name`.
    ///
    /// The header is the provider's authentication header for that attempt,
    /// which is tried only when every earlier mapping finds no secret.
    pub fn or_header(
        self,
        provider: impl Into<ProviderId>,
        header: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        self.push(
            provider.into(),
            EnvironmentSpec::Http(HttpSpec {
                auth:          HttpAuthSpec::Header(header.into(), name.into()),
                extra_headers: Vec::new(),
            }),
        )
    }

    /// Reads a fallback bearer secret from `name`.
    pub fn or_bearer(self, provider: impl Into<ProviderId>, name: impl Into<String>) -> Self {
        self.push(
            provider.into(),
            EnvironmentSpec::Http(HttpSpec {
                auth:          HttpAuthSpec::Bearer(name.into()),
                extra_headers: Vec::new(),
            }),
        )
    }

    /// Resolves the provider through the AWS default credential chain.
    pub fn aws_default_chain(
        self,
        provider: impl Into<ProviderId>,
        region: Option<String>,
    ) -> Self {
        self.replace(provider.into(), EnvironmentSpec::AwsDefaultChain(region))
    }

    /// Falls back to the AWS default credential chain.
    ///
    /// The chain resolves from an instance role, a profile, or the AWS
    /// environment variables, so it needs no secret of its own and always
    /// ends the provider's fallbacks.
    pub fn or_aws_default_chain(
        self,
        provider: impl Into<ProviderId>,
        region: Option<String>,
    ) -> Self {
        self.push(provider.into(), EnvironmentSpec::AwsDefaultChain(region))
    }

    /// Reads the provider's Bedrock API key from `name`.
    pub fn bedrock_bearer(self, provider: impl Into<ProviderId>, name: impl Into<String>) -> Self {
        self.replace(provider.into(), EnvironmentSpec::BedrockBearer(name.into()))
    }

    /// Reads a fallback Bedrock API key from `name`.
    pub fn or_bedrock_bearer(
        self,
        provider: impl Into<ProviderId>,
        name: impl Into<String>,
    ) -> Self {
        self.push(provider.into(), EnvironmentSpec::BedrockBearer(name.into()))
    }

    /// The table, reading secrets from the process environment.
    pub fn build(self) -> ConventionalCredentials {
        ConventionalCredentials {
            specs:  self.specs,
            lookup: Arc::new(|name| env::var(name).ok()),
        }
    }

    /// Edits the provider's HTTP mapping, replacing any non-HTTP mapping.
    ///
    /// The mapping edited is the primary one, so a fallback added earlier
    /// keeps its own headers and its place in the chain.
    fn with_http(mut self, provider: ProviderId, edit: impl FnOnce(&mut HttpSpec)) -> Self {
        let chain = self.specs.entry(provider).or_default();
        let mut spec = match chain.first() {
            Some(EnvironmentSpec::Http(spec)) => spec.clone(),
            _ => HttpSpec::default(),
        };
        edit(&mut spec);
        let spec = EnvironmentSpec::Http(spec);
        match chain.first_mut() {
            Some(primary) => *primary = spec,
            None => chain.push(spec),
        }
        self
    }

    /// Makes `spec` the provider's primary mapping, dropping any fallbacks.
    fn replace(mut self, provider: ProviderId, spec: EnvironmentSpec) -> Self {
        self.specs.insert(provider, vec![spec]);
        self
    }

    /// Appends `spec` to the end of the provider's chain.
    fn push(mut self, provider: ProviderId, spec: EnvironmentSpec) -> Self {
        self.specs.entry(provider).or_default().push(spec);
        self
    }
}

/// Tries several credential providers in order.
///
/// The first provider that resolves wins, so an application can look in its
/// own store before the process environment, or keep an OAuth path beside an
/// API-key path. When none resolves, the error reported is the first one
/// that says more than "not configured", because that is the one an operator
/// can act on; otherwise the provider is simply not configured.
#[derive(Clone, Default)]
pub struct ChainedCredentials {
    links: Vec<Arc<dyn CredentialProvider>>,
}

impl fmt::Debug for ChainedCredentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChainedCredentials")
            .field("links", &self.links.len())
            .finish()
    }
}

impl ChainedCredentials {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a provider to try after every earlier one.
    #[must_use]
    pub fn then(mut self, provider: impl CredentialProvider + 'static) -> Self {
        self.links.push(Arc::new(provider));
        self
    }

    #[must_use]
    pub fn then_arc(mut self, provider: Arc<dyn CredentialProvider>) -> Self {
        self.links.push(provider);
        self
    }
}

#[async_trait]
impl CredentialProvider for ChainedCredentials {
    async fn credentials(
        &self,
        provider: &CatalogProvider,
    ) -> Result<Credentials, CredentialError> {
        let mut reported = None;
        for link in &self.links {
            match link.credentials(provider).await {
                Ok(credentials) => return Ok(credentials),
                Err(error) => {
                    let informative = !matches!(error, CredentialError::NotConfigured { .. });
                    match &reported {
                        None => reported = Some(error),
                        Some(CredentialError::NotConfigured { .. }) if informative => {
                            reported = Some(error);
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        Err(reported.unwrap_or_else(|| CredentialError::NotConfigured {
            provider: provider.id().clone(),
        }))
    }
}

/// Credential lookup failed without exposing secret content.
///
/// `NotConfigured` and `MissingSecret` mean the store holds nothing for the
/// provider; [`readiness`] treats them as silence. Every other variant means
/// material is present but cannot be used, which is an issue an operator can
/// act on.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CredentialError {
    #[error("credentials are not configured for provider {provider}")]
    NotConfigured { provider: ProviderId },
    #[error("secret `{name}` for provider {provider} is unavailable")]
    MissingSecret {
        provider: ProviderId,
        name:     String,
    },
    #[error("credentials for provider {provider} do not match its authentication scheme")]
    SchemeMismatch { provider: ProviderId },
    /// Material is present but cannot be used: an expired token with no
    /// refresh token, a stored entry of the wrong type, a header secret that
    /// did not resolve. `reason` is the operator-facing explanation and must
    /// not contain secret content.
    #[error("credentials for provider {provider} cannot be used: {reason}")]
    Unusable {
        provider: ProviderId,
        reason:   String,
        #[source]
        source:   Option<Box<dyn StdError + Send + Sync + 'static>>,
    },
}

impl CredentialError {
    /// The provider the error is about.
    pub fn provider(&self) -> &ProviderId {
        match self {
            Self::NotConfigured { provider }
            | Self::MissingSecret { provider, .. }
            | Self::SchemeMismatch { provider }
            | Self::Unusable { provider, .. } => provider,
        }
    }

    /// Whether the store simply holds nothing for the provider, as opposed to
    /// holding material that cannot be used.
    pub fn is_not_configured(&self) -> bool {
        matches!(
            self,
            Self::NotConfigured { .. } | Self::MissingSecret { .. }
        )
    }
}

/// Which providers a credential store can serve right now, and why the rest
/// cannot.
///
/// Built by [`readiness`]. A provider the store holds nothing for is in
/// neither list; only material that is present but unusable is an issue.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct Readiness {
    /// Providers whose credentials resolved, in the order they were given.
    pub ready:  Vec<ProviderId>,
    /// Providers with material that could not be used.
    pub issues: Vec<(ProviderId, CredentialError)>,
}

impl Readiness {
    /// Whether `provider` resolved.
    pub fn is_ready(&self, provider: &ProviderId) -> bool {
        self.ready.contains(provider)
    }

    /// The issue recorded for `provider`, if any.
    pub fn issue(&self, provider: &ProviderId) -> Option<&CredentialError> {
        self.issues
            .iter()
            .find(|(candidate, _)| candidate == provider)
            .map(|(_, error)| error)
    }
}

/// Resolves every provider in `providers` once against `credentials`.
///
/// This is the question a listing or a startup diagnostic asks: which
/// providers can be served right now. Resolution runs in the order given, so
/// callers that pass a catalog's providers get catalog order back. A store
/// whose resolution refreshes tokens does that work here; pass
/// [`CredentialProvider::is_configured`] results instead when only presence
/// matters.
pub async fn readiness<'a>(
    providers: impl IntoIterator<Item = &'a CatalogProvider>,
    credentials: &dyn CredentialProvider,
) -> Readiness {
    let mut readiness = Readiness::default();
    for provider in providers {
        match credentials.credentials(provider).await {
            Ok(_) => readiness.ready.push(provider.id().clone()),
            Err(error) if error.is_not_configured() => {}
            Err(error) => readiness.issues.push((provider.id().clone(), error)),
        }
    }
    readiness
}

#[cfg(test)]
mod tests {

    use async_trait::async_trait;

    #[cfg(feature = "environment-credentials")]
    use super::ConventionalCredentials;
    use super::{
        CredentialError, CredentialHeader, Credentials, HttpAuthentication, HttpCredentials,
        SecretValue,
    };
    #[cfg(feature = "environment-credentials")]
    use crate::catalog::Catalog;
    use crate::catalog::{CatalogProvider, ProviderId};

    /// A table reading from a fixed store.
    #[cfg(feature = "environment-credentials")]
    fn table(store: &[(&str, &str)]) -> ConventionalCredentials {
        let store: Vec<(String, String)> = store
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        ConventionalCredentials::new().with_lookup(move |name| {
            store
                .iter()
                .find(|(stored, _)| stored == name)
                .map(|(_, value)| value.clone())
        })
    }

    /// A built-in provider row, so the table's own mappings apply.
    #[cfg(feature = "environment-credentials")]
    fn builtin(provider: &str) -> CatalogProvider {
        Catalog::builder()
            .with_builtin()
            .build()
            .expect("the built-in catalog builds")
            .provider(provider)
            .unwrap_or_else(|_| panic!("built-in provider {provider}"))
            .clone()
    }

    /// Resolves one built-in provider against a fixed store.
    #[cfg(feature = "environment-credentials")]
    fn resolve(provider: &str, store: &[(&str, &str)]) -> Result<Credentials, String> {
        table(store)
            .resolve(&builtin(provider))
            .map_err(|error| error.to_string())
    }

    /// A provider the table does not list, with the given auth scheme.
    #[cfg(feature = "environment-credentials")]
    fn custom(id: &str, auth: &str) -> CatalogProvider {
        Catalog::builder()
            .toml_layer(
                "custom",
                &format!(
                    r#"
                    schema_version = 1
                    [providers."{id}"]
                    display_name = "Custom"
                    base_url = "http://127.0.0.1"
                    auth = {auth}
                    "#
                ),
            )
            .expect("the custom catalog parses")
            .build()
            .expect("the custom catalog builds")
            .provider(id)
            .expect("the custom provider")
            .clone()
    }

    /// The secret behind a provider's primary authentication header.
    #[cfg(feature = "environment-credentials")]
    fn header_secret(credentials: &Credentials) -> Option<&str> {
        match credentials {
            Credentials::Http(http) => match &http.auth {
                HttpAuthentication::Header(header) => Some(header.value.expose_secret()),
                _ => None,
            },
            _ => None,
        }
    }

    #[test]
    fn debug_output_redacts_secrets() {
        let credentials = Credentials::bearer(SecretValue::new("top-secret"));
        let output = format!("{credentials:?}");
        assert!(output.contains("redacted"));
        assert!(!output.contains("top-secret"));
    }

    #[test]
    fn debug_output_shows_extra_header_names_without_values() {
        let credentials = Credentials::Http(
            HttpCredentials::new(HttpAuthentication::Bearer(SecretValue::new("top-secret")))
                .with_header(CredentialHeader::new(
                    "openai-organization",
                    SecretValue::new("org-secret"),
                )),
        );

        let output = format!("{credentials:?}");

        assert!(output.contains("openai-organization"));
        assert!(!output.contains("org-secret"));
        assert!(!output.contains("top-secret"));
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn gemini_prefers_its_own_variable_over_the_google_one() -> Result<(), String> {
        let preferred = resolve("gemini", &[
            ("GEMINI_API_KEY", "gemini-key"),
            ("GOOGLE_API_KEY", "google-key"),
        ])?;
        assert_eq!(header_secret(&preferred), Some("gemini-key"));

        let fallback = resolve("gemini", &[("GOOGLE_API_KEY", "google-key")])?;
        assert_eq!(header_secret(&fallback), Some("google-key"));

        // With neither variable set, the error names the preferred one.
        let message = resolve("gemini", &[]).expect_err("gemini should not resolve");
        assert!(message.contains("GEMINI_API_KEY"), "{message}");
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn openrouter_reads_its_conventional_bearer_key() -> Result<(), String> {
        let credentials = resolve("openrouter", &[("OPENROUTER_API_KEY", "openrouter-key")])?;
        assert!(
            matches!(
                credentials,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "openrouter-key"
            ),
            "OpenRouter should resolve a bearer credential"
        );
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn vercel_reads_the_ai_gateway_key_before_the_oidc_token() -> Result<(), String> {
        let preferred = resolve("vercel", &[
            ("AI_GATEWAY_API_KEY", "gateway-key"),
            ("VERCEL_OIDC_TOKEN", "oidc-token"),
        ])?;
        assert!(
            matches!(
                &preferred,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "gateway-key"
            ),
            "Vercel should resolve the gateway key as a bearer credential"
        );

        let fallback = resolve("vercel", &[("VERCEL_OIDC_TOKEN", "oidc-token")])?;
        assert!(
            matches!(
                &fallback,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "oidc-token"
            ),
            "Vercel should fall back to the OIDC token"
        );

        // With neither variable set, the error names the documented one.
        let message = resolve("vercel", &[]).expect_err("vercel should not resolve");
        assert!(message.contains("AI_GATEWAY_API_KEY"), "{message}");
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn particle_reads_its_conventional_bearer_key() -> Result<(), String> {
        let credentials = resolve("particle", &[("PARTICLE_API_KEY", "particle-key")])?;
        assert!(
            matches!(
                credentials,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "particle-key"
            ),
            "Particle should resolve a bearer credential"
        );
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn fireworks_reads_its_conventional_bearer_key() -> Result<(), String> {
        let credentials = resolve("fireworks", &[("FIREWORKS_API_KEY", "fireworks-key")])?;
        assert!(
            matches!(
                credentials,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "fireworks-key"
            ),
            "Fireworks should resolve a bearer credential"
        );
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn moonshot_prefers_its_own_variable_over_the_kimi_one() -> Result<(), String> {
        let preferred = resolve("moonshot", &[
            ("MOONSHOT_API_KEY", "moonshot-key"),
            ("KIMI_API_KEY", "kimi-key"),
        ])?;
        assert!(
            matches!(
                preferred,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "moonshot-key"
            ),
            "Moonshot should prefer MOONSHOT_API_KEY"
        );

        let fallback = resolve("moonshot", &[("KIMI_API_KEY", "kimi-key")])?;
        assert!(
            matches!(
                fallback,
                Credentials::Http(HttpCredentials {
                    auth: HttpAuthentication::Bearer(secret),
                    ..
                }) if secret.expose_secret() == "kimi-key"
            ),
            "Moonshot should fall back to KIMI_API_KEY"
        );

        let message = resolve("moonshot", &[]).expect_err("Moonshot should not resolve");
        assert!(message.contains("MOONSHOT_API_KEY"), "{message}");
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn modal_reads_both_conventional_proxy_token_headers() -> Result<(), String> {
        let credentials = resolve("modal", &[
            ("MODAL_TOKEN_ID", "wk-modal-key"),
            ("MODAL_TOKEN_SECRET", "ws-modal-secret"),
        ])?;
        let Credentials::Http(HttpCredentials {
            auth: HttpAuthentication::Header(key),
            extra_headers,
        }) = credentials
        else {
            return Err("Modal should resolve HTTP header credentials".to_owned());
        };
        assert_eq!(key.name, "Modal-Key");
        assert_eq!(key.value.expose_secret(), "wk-modal-key");
        assert_eq!(extra_headers.len(), 1);
        assert_eq!(extra_headers[0].name, "Modal-Secret");
        assert_eq!(extra_headers[0].value.expose_secret(), "ws-modal-secret");
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn bedrock_prefers_the_aws_variable_then_the_lithos_one() -> Result<(), String> {
        let preferred = resolve("bedrock", &[
            ("AWS_BEARER_TOKEN_BEDROCK", "aws-key"),
            ("BEDROCK_API_KEY", "bedrock-key"),
        ])?;
        assert!(
            matches!(&preferred, Credentials::BedrockBearer(secret) if secret.expose_secret() == "aws-key")
        );

        let fallback = resolve("bedrock", &[("BEDROCK_API_KEY", "bedrock-key")])?;
        assert!(
            matches!(&fallback, Credentials::BedrockBearer(secret) if secret.expose_secret() == "bedrock-key")
        );
        Ok(())
    }

    /// Without an API key, Bedrock falls back to the AWS credential chain.
    #[cfg(all(feature = "environment-credentials", feature = "bedrock-aws"))]
    #[test]
    fn bedrock_falls_back_to_the_aws_default_chain() -> Result<(), String> {
        let credentials = resolve("bedrock", &[])?;

        assert!(matches!(credentials, Credentials::AwsDefaultChain { .. }));
        Ok(())
    }

    /// Without the AWS chain, the failure names the variable to set.
    #[cfg(all(feature = "environment-credentials", not(feature = "bedrock-aws")))]
    #[test]
    fn bedrock_reports_its_preferred_variable_without_the_aws_feature() {
        let message = resolve("bedrock", &[]).expect_err("bedrock should not resolve");

        assert!(message.contains("AWS_BEARER_TOKEN_BEDROCK"), "{message}");
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn imported_providers_resolve_conventional_credentials() -> Result<(), String> {
        for (provider, variable) in [
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("inception", "INCEPTION_API_KEY"),
            ("minimax", "MINIMAX_API_KEY"),
            ("zai", "ZAI_API_KEY"),
            ("poolside", "POOLSIDE_API_KEY"),
            ("litellm", "LITELLM_API_KEY"),
            ("typesafe", "TYPESAFE_API_KEY"),
        ] {
            assert_eq!(
                resolve(provider, &[(variable, "test-key")])?,
                Credentials::bearer(SecretValue::new("test-key"))
            );
            assert!(
                resolve(provider, &[])
                    .expect_err("missing key")
                    .contains(variable)
            );
        }
        assert_eq!(resolve("ollama", &[])?, Credentials::none());
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn secret_names_list_the_preferred_name_first_without_repeats() {
        let table = ConventionalCredentials::new();
        assert_eq!(table.secret_names(&builtin("openai")), ["OPENAI_API_KEY"]);
        assert_eq!(table.secret_names(&builtin("gemini")), [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY"
        ]);
        assert_eq!(table.secret_names(&builtin("modal")), [
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET"
        ]);
        assert_eq!(table.secret_names(&builtin("bedrock")), [
            "AWS_BEARER_TOKEN_BEDROCK",
            "BEDROCK_API_KEY"
        ]);
        assert!(table.secret_names(&builtin("ollama")).is_empty());
        assert!(table.knows(&ProviderId::new("ollama")));
        assert!(!table.knows(&ProviderId::new("acme")));
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn an_unlisted_provider_reads_a_name_derived_from_its_id() -> Result<(), String> {
        assert_eq!(
            ConventionalCredentials::derived_secret_name(&ProviderId::new("my-gateway.v2")),
            "MY_GATEWAY_V2_API_KEY"
        );

        let bearer = custom("acme", r#"{ type = "bearer" }"#);
        assert_eq!(ConventionalCredentials::new().secret_names(&bearer), [
            "ACME_API_KEY"
        ]);
        assert_eq!(
            table(&[("ACME_API_KEY", "acme-key")])
                .resolve(&bearer)
                .map_err(|error| error.to_string())?,
            Credentials::bearer(SecretValue::new("acme-key"))
        );
        let message = table(&[]).resolve(&bearer).expect_err("no key").to_string();
        assert_eq!(
            message,
            "secret `ACME_API_KEY` for provider acme is unavailable"
        );

        // The derived secret shapes into the provider's own header.
        let header = custom("acme", r#"{ type = "header", name = "x-acme-key" }"#);
        let credentials = table(&[("ACME_API_KEY", "acme-key")])
            .resolve(&header)
            .map_err(|error| error.to_string())?;
        assert!(matches!(
            &credentials,
            Credentials::Http(HttpCredentials { auth: HttpAuthentication::Header(header), .. })
                if header.name == "x-acme-key" && header.value.expose_secret() == "acme-key"
        ));

        // No secret to derive: `none` needs nothing, `headers` cannot be
        // derived from one name.
        let open = custom("acme", r#"{ type = "none" }"#);
        assert_eq!(
            table(&[])
                .resolve(&open)
                .map_err(|error| error.to_string())?,
            Credentials::none()
        );
        assert!(
            ConventionalCredentials::new()
                .secret_names(&open)
                .is_empty()
        );
        let headers = custom("acme", r#"{ type = "headers" }"#);
        assert!(matches!(
            table(&[("ACME_API_KEY", "acme-key")]).resolve(&headers),
            Err(CredentialError::NotConfigured { .. })
        ));
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn a_missing_secret_names_the_secret_and_carries_no_source() {
        let message = resolve("openai", &[]).expect_err("no key");
        assert_eq!(
            message,
            "secret `OPENAI_API_KEY` for provider openai is unavailable"
        );
    }

    /// An empty or whitespace-only value, such as `OPENROUTER_API_KEY=`, is
    /// not a key: the provider reads as not configured, and a fallback name
    /// is tried as if the blank one were unset.
    #[cfg(feature = "environment-credentials")]
    #[test]
    fn a_blank_secret_is_not_configured() -> Result<(), String> {
        for blank in ["", " ", "\t\n"] {
            for (provider, variable) in [
                ("openrouter", "OPENROUTER_API_KEY"),
                ("openai", "OPENAI_API_KEY"),
                ("anthropic", "ANTHROPIC_API_KEY"),
                ("venice", "VENICE_API_KEY"),
            ] {
                let error = table(&[(variable, blank)])
                    .resolve(&builtin(provider))
                    .expect_err("a blank key does not resolve");
                assert!(
                    matches!(&error, CredentialError::MissingSecret { name, .. } if name == variable),
                    "{provider} with {blank:?}: {error}"
                );
                assert!(error.is_not_configured());
            }

            // A blank derived name for an unlisted provider is not a key either.
            let acme = custom("acme", r#"{ type = "bearer" }"#);
            assert!(matches!(
                table(&[("ACME_API_KEY", blank)]).resolve(&acme),
                Err(CredentialError::MissingSecret { .. })
            ));

            // A blank preferred name falls through to the fallback name.
            assert_eq!(
                resolve("moonshot", &[
                    ("MOONSHOT_API_KEY", blank),
                    ("KIMI_API_KEY", "kimi-key")
                ])?,
                Credentials::bearer(SecretValue::new("kimi-key"))
            );
            let gemini = resolve("gemini", &[
                ("GEMINI_API_KEY", blank),
                ("GOOGLE_API_KEY", "google-key"),
            ])?;
            assert_eq!(header_secret(&gemini), Some("google-key"));
            assert!(matches!(
                resolve("bedrock", &[
                    ("AWS_BEARER_TOKEN_BEDROCK", blank),
                    ("BEDROCK_API_KEY", "bedrock-key")
                ])?,
                Credentials::BedrockBearer(secret) if secret.expose_secret() == "bedrock-key"
            ));

            // With every name blank, the error names the preferred one.
            let message = resolve("vercel", &[
                ("AI_GATEWAY_API_KEY", blank),
                ("VERCEL_OIDC_TOKEN", blank),
            ])
            .expect_err("blank keys do not resolve");
            assert!(message.contains("AI_GATEWAY_API_KEY"), "{message}");

            // A provider that needs two secrets is not configured when either
            // one is blank.
            for (present, missing) in [
                ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
                ("MODAL_TOKEN_SECRET", "MODAL_TOKEN_ID"),
            ] {
                let error = table(&[(present, "modal-value"), (missing, blank)])
                    .resolve(&builtin("modal"))
                    .expect_err("a blank Modal secret does not resolve");
                assert!(
                    matches!(&error, CredentialError::MissingSecret { name, .. } if name == missing),
                    "{error}"
                );
            }
        }

        // Whitespace around a real key is kept as given; only a value with
        // nothing else in it reads as unset.
        assert_eq!(
            resolve("openrouter", &[("OPENROUTER_API_KEY", " key ")])?,
            Credentials::bearer(SecretValue::new(" key "))
        );
        Ok(())
    }

    #[cfg(feature = "environment-credentials")]
    #[tokio::test]
    async fn a_chain_takes_the_first_store_that_has_the_secret() {
        use std::error::Error as StdError;

        use super::{ChainedCredentials, CredentialError, CredentialProvider as _};
        use crate::catalog::Catalog;

        let catalog = Catalog::builder()
            .toml_layer(
                "test",
                r#"
                schema_version = 1
                [providers.openai]
                display_name = "OpenAI"
                codecs = ["openai-responses"]
                base_url = "http://127.0.0.1"
                auth = { type = "bearer" }
                [providers.anthropic]
                display_name = "Anthropic"
                codecs = ["anthropic-messages"]
                base_url = "http://127.0.0.1"
                auth = { type = "header", name = "x-api-key" }
                "#,
            )
            .expect("parses")
            .build()
            .expect("validates");
        let vault = ConventionalCredentials::new()
            .with_lookup(|name| (name == "OPENAI_API_KEY").then(|| "from-vault".to_owned()));
        let environment = ConventionalCredentials::new().with_lookup(|name| {
            (name == "OPENAI_API_KEY" || name == "ANTHROPIC_API_KEY").then(|| "from-env".to_owned())
        });
        let chain = ChainedCredentials::new().then(vault).then(environment);

        // The vault holds an OpenAI key, so it wins over the environment.
        let openai = chain
            .credentials(catalog.provider("openai").expect("provider"))
            .await
            .expect("resolves");
        assert!(matches!(
            openai,
            Credentials::Http(HttpCredentials { auth: HttpAuthentication::Bearer(secret), .. })
                if secret.expose_secret() == "from-vault"
        ));
        // The vault has no Anthropic key, so the chain falls through.
        let anthropic = chain
            .credentials(catalog.provider("anthropic").expect("provider"))
            .await
            .expect("resolves");
        assert_eq!(header_secret(&anthropic), Some("from-env"));

        // With nothing anywhere, the first link's error is reported; it names
        // the secret the provider expects.
        let empty = ChainedCredentials::new()
            .then(ConventionalCredentials::new().with_lookup(|_| None))
            .then(ConventionalCredentials::new().with_lookup(|_| None));
        let error = empty
            .credentials(catalog.provider("openai").expect("provider"))
            .await
            .expect_err("nothing resolves");
        assert!(
            matches!(&error, CredentialError::MissingSecret { name, .. } if name == "OPENAI_API_KEY")
        );
        assert!(StdError::source(&error).is_none());

        // An empty chain is simply not configured.
        let error = ChainedCredentials::new()
            .credentials(catalog.provider("openai").expect("provider"))
            .await
            .expect_err("nothing to try");
        assert!(matches!(error, CredentialError::NotConfigured { .. }));
    }

    #[cfg(feature = "environment-credentials")]
    #[test]
    fn mantle_uses_bearer_keys_without_a_converse_or_aws_chain_fallback() -> Result<(), String> {
        assert_eq!(
            resolve("bedrock-openai", &[
                ("AWS_BEARER_TOKEN_BEDROCK", "preferred"),
                ("BEDROCK_API_KEY", "fallback")
            ])?,
            Credentials::bearer(SecretValue::new("preferred"))
        );
        assert_eq!(
            resolve("bedrock-openai", &[("BEDROCK_API_KEY", "fallback")])?,
            Credentials::bearer(SecretValue::new("fallback"))
        );
        assert!(resolve("bedrock-openai", &[]).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn readiness_separates_silence_from_issues() {
        use super::{CredentialProvider, Credentials, StaticCredentials, readiness};
        use crate::catalog::Catalog;

        struct Store;

        #[async_trait]
        impl CredentialProvider for Store {
            async fn credentials(
                &self,
                provider: &CatalogProvider,
            ) -> Result<Credentials, CredentialError> {
                match provider.id().as_str() {
                    "ready" => Ok(Credentials::none()),
                    "broken" => Err(CredentialError::Unusable {
                        provider: provider.id().clone(),
                        reason:   "stored entry is not a token".to_owned(),
                        source:   None,
                    }),
                    _ => Err(CredentialError::NotConfigured {
                        provider: provider.id().clone(),
                    }),
                }
            }
        }

        let catalog = Catalog::builder()
            .toml_layer(
                "test",
                r#"
                schema_version = 1
                [providers.ready]
                display_name = "Ready"
                base_url = "http://127.0.0.1"
                auth = { type = "none" }
                [providers.broken]
                display_name = "Broken"
                base_url = "http://127.0.0.1"
                auth = { type = "bearer" }
                [providers.silent]
                display_name = "Silent"
                base_url = "http://127.0.0.1"
                auth = { type = "bearer" }
                "#,
            )
            .expect("parses")
            .build()
            .expect("validates");

        let readiness = readiness(catalog.providers(), &Store).await;
        assert_eq!(readiness.ready, [ProviderId::new("ready")]);
        assert_eq!(readiness.issues.len(), 1);
        assert!(readiness.is_ready(&ProviderId::new("ready")));
        assert!(!readiness.is_ready(&ProviderId::new("silent")));
        let issue = readiness
            .issue(&ProviderId::new("broken"))
            .expect("broken has an issue");
        assert_eq!(
            issue.to_string(),
            "credentials for provider broken cannot be used: stored entry is not a token"
        );
        assert!(!issue.is_not_configured());
        assert!(
            CredentialError::MissingSecret {
                provider: ProviderId::new("silent"),
                name:     "SILENT_API_KEY".to_owned(),
            }
            .is_not_configured()
        );

        let fixed = StaticCredentials::new().with("ready", Credentials::none());
        assert!(
            fixed
                .is_configured(catalog.provider("ready").unwrap())
                .await
        );
        assert!(
            !fixed
                .is_configured(catalog.provider("silent").unwrap())
                .await
        );
    }
}
