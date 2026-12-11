//! Anthropic access tokens from workload identity federation.
//!
//! Instead of a stored API key, the workload proves who it is with a JWT its
//! identity provider issued, such as an AWS STS web identity token or a
//! Kubernetes projected service-account token. [`AnthropicFederation`]
//! exchanges that JWT at Anthropic's `/v1/oauth/token` with the RFC 7523
//! `jwt-bearer` grant for a short-lived access token that acts as the
//! federation rule's service account, and supplies it as a bearer credential.
//!
//! The access token is cached. The first caller to find it within
//! [`REFRESH_BEFORE`] of expiry refreshes it. While that refresh runs, or
//! after it fails, other callers keep the cached token until it is within
//! [`STOP_USING_BEFORE`] of expiry; after that, they fail with the last
//! refresh error. A failed refresh is retried after [`RETRY_AFTER`] at the
//! soonest. These are the windows Anthropic's SDKs use.

use std::error::Error as StdError;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use reqwest::StatusCode;
use reqwest::header::CONTENT_TYPE;
use reqwest::redirect::Policy;
use serde::Deserialize;
use serde_json::json;
use thiserror::Error;
use tokio::fs;
use tokio::sync::Mutex as AsyncMutex;

use super::{CredentialError, CredentialProvider, Credentials, SecretValue};
use crate::catalog::CatalogProvider;
use crate::types::{Error, ErrorKind};

/// The provider whose credentials federation supplies.
const PROVIDER: &str = "anthropic";
/// When a caller starts a refresh: this long before the access token expires.
const REFRESH_BEFORE: Duration = Duration::from_secs(120);
/// When callers stop sending the cached token: this long before it expires,
/// so that a request does not reach Anthropic with an expired token.
const STOP_USING_BEFORE: Duration = Duration::from_secs(30);
/// The shortest wait after a failed refresh before the next one.
const RETRY_AFTER: Duration = Duration::from_secs(5);
/// The limit on each token exchange.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(10);

/// Supplies the identity provider's JWT for each token exchange.
///
/// Anthropic accepts a JWT that carries a `jti` claim only once, so return a
/// token that has not been exchanged before: fetch a new one from the
/// identity provider on every call, or reread a file the platform rotates.
/// Never log the token.
#[async_trait]
pub trait IdentityTokenSource: Send + Sync {
    /// A JWT for the next exchange.
    ///
    /// # Errors
    ///
    /// Any failure to get one, without the token in it. The exchange fails
    /// with it as the source.
    async fn identity_token(&self) -> Result<SecretValue, Box<dyn StdError + Send + Sync>>;
}

/// An identity token read from a file on every exchange, such as a
/// Kubernetes projected service-account token, which the platform rotates in
/// place. Anthropic's SDKs read the same file from
/// `ANTHROPIC_IDENTITY_TOKEN_FILE`.
#[derive(Clone, Debug)]
pub struct IdentityTokenFile {
    path: PathBuf,
}

impl IdentityTokenFile {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

#[async_trait]
impl IdentityTokenSource for IdentityTokenFile {
    async fn identity_token(&self) -> Result<SecretValue, Box<dyn StdError + Send + Sync>> {
        let text = fs::read_to_string(&self.path).await?;
        let token = text.trim();
        if token.is_empty() {
            return Err(format!("the identity token file {} is empty", self.path.display()).into());
        }
        Ok(SecretValue::new(token))
    }
}

/// Anthropic credentials from workload identity federation.
///
/// It answers only for the `anthropic` provider, with a bearer access token,
/// and reports every other provider as not configured, so it chains in front
/// of another store with
/// [`ChainedCredentials`](super::ChainedCredentials). The token exchange goes
/// to the `anthropic` provider's catalog `base_url`.
///
/// ```no_run
/// use lithos_llm::credentials::{AnthropicFederation, IdentityTokenFile};
///
/// # fn main() -> Result<(), lithos_llm::Error> {
/// let credentials = AnthropicFederation::new(
///     IdentityTokenFile::new("/var/run/secrets/anthropic.com/token"),
///     "fdrl_...",
///     "00000000-0000-0000-0000-000000000000",
/// )?
/// .with_service_account_id("svac_...")
/// .with_workspace_id("wrkspc_...");
/// # Ok(())
/// # }
/// ```
pub struct AnthropicFederation {
    source:             Box<dyn IdentityTokenSource>,
    rule_id:            String,
    organization_id:    String,
    service_account_id: Option<String>,
    workspace_id:       Option<String>,
    http:               reqwest::Client,
    current:            Mutex<Option<AccessToken>>,
    /// Held by the one caller that refreshes. Holds the last failed refresh
    /// until a refresh succeeds.
    refresh:            AsyncMutex<Option<FailedRefresh>>,
}

impl fmt::Debug for AnthropicFederation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicFederation")
            .field("rule_id", &self.rule_id)
            .field("organization_id", &self.organization_id)
            .field("service_account_id", &self.service_account_id)
            .field("workspace_id", &self.workspace_id)
            .finish_non_exhaustive()
    }
}

impl AnthropicFederation {
    /// Federates through the rule `rule_id` (`fdrl_...`) in the organization
    /// `organization_id`, with JWTs from `source`. Exchanges nothing until a
    /// caller asks for credentials.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Configuration`] when the HTTP client for the exchange
    /// cannot be built, such as when TLS cannot be initialized.
    pub fn new(
        source: impl IdentityTokenSource + 'static,
        rule_id: impl Into<String>,
        organization_id: impl Into<String>,
    ) -> Result<Self, Error> {
        // The exchange body carries the JWT, so it never follows a redirect.
        let http = reqwest::Client::builder()
            .user_agent(concat!("lithos-llm/", env!("CARGO_PKG_VERSION")))
            .redirect(Policy::none())
            .timeout(EXCHANGE_TIMEOUT)
            .build()
            .map_err(|source| {
                Error::new(
                    ErrorKind::Configuration,
                    "the HTTP client for the Anthropic token exchange could not be built",
                )
                .with_source(source)
            })?;
        Ok(Self {
            source: Box::new(source),
            rule_id: rule_id.into(),
            organization_id: organization_id.into(),
            service_account_id: None,
            workspace_id: None,
            http,
            current: Mutex::default(),
            refresh: AsyncMutex::default(),
        })
    }

    /// The service account (`svac_...`) the access token acts as.
    #[must_use]
    pub fn with_service_account_id(mut self, id: impl Into<String>) -> Self {
        self.service_account_id = Some(id.into());
        self
    }

    /// The workspace (`wrkspc_...`) to scope the access token to, which a
    /// rule enabled for more than one workspace requires.
    #[must_use]
    pub fn with_workspace_id(mut self, id: impl Into<String>) -> Self {
        self.workspace_id = Some(id.into());
        self
    }

    fn cached(&self) -> Option<AccessToken> {
        self.current
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The current access token, refreshed first when it is close to expiry.
    async fn token(&self, base_url: &str) -> Result<SecretValue, Arc<FederationError>> {
        let now = Instant::now();
        let cached = self.cached();
        if let Some(token) = cached.as_ref().filter(|token| token.is_fresh(now)) {
            return Ok(token.secret.clone());
        }
        let usable = cached.filter(|token| token.is_usable(now));
        let mut last_failure = match &usable {
            Some(token) => match self.refresh.try_lock() {
                Ok(guard) => guard,
                // Another caller is refreshing; this one need not wait.
                Err(_) => return Ok(token.secret.clone()),
            },
            None => self.refresh.lock().await,
        };
        // The caller that held the lock may have refreshed it.
        if let Some(token) = self.cached().filter(|token| token.is_fresh(Instant::now())) {
            return Ok(token.secret);
        }
        if let Some(failure) = last_failure
            .as_ref()
            .filter(|failure| failure.at.elapsed() < RETRY_AFTER)
        {
            return usable
                .map(|token| token.secret)
                .ok_or_else(|| failure.error.clone());
        }

        match self.exchange(base_url).await {
            Ok(token) => {
                tracing::info!(
                    federation_rule_id = self.rule_id,
                    expires_in_secs = token.remaining_secs(Instant::now()),
                    "anthropic access token exchanged"
                );
                *last_failure = None;
                let secret = token.secret.clone();
                *self.current.lock().unwrap_or_else(PoisonError::into_inner) = Some(token);
                Ok(secret)
            }
            Err(error) => {
                let error = Arc::new(error);
                let source: &(dyn StdError + 'static) = error.as_ref();
                if let Some(token) = &usable {
                    tracing::warn!(
                        federation_rule_id = self.rule_id,
                        error = source,
                        token_remaining_secs = token.remaining_secs(Instant::now()),
                        "anthropic access token refresh failed; using the current token"
                    );
                } else {
                    tracing::warn!(
                        federation_rule_id = self.rule_id,
                        error = source,
                        "anthropic access token refresh failed; no usable token"
                    );
                }
                *last_failure = Some(FailedRefresh {
                    at:    Instant::now(),
                    error: error.clone(),
                });
                usable.map(|token| token.secret).ok_or(error)
            }
        }
    }

    /// Gets a new identity token and exchanges it for an access token.
    async fn exchange(&self, base_url: &str) -> Result<AccessToken, FederationError> {
        let assertion = self
            .source
            .identity_token()
            .await
            .map_err(FederationError::IdentityToken)?;
        let mut body = json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": assertion.expose_secret(),
            "federation_rule_id": self.rule_id,
            "organization_id": self.organization_id,
        });
        if let Some(id) = &self.service_account_id {
            body["service_account_id"] = json!(id);
        }
        if let Some(id) = &self.workspace_id {
            body["workspace_id"] = json!(id);
        }
        // Measured from before the request, so the token is taken to expire
        // no later than it does.
        let requested = Instant::now();
        let response = self
            .http
            .post(format!("{}/v1/oauth/token", base_url.trim_end_matches('/')))
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .send()
            .await
            .map_err(|error| FederationError::Unreachable(error.without_url()))?;
        let status = response.status();
        let request_id = response
            .headers()
            .get("request-id")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = response
            .bytes()
            .await
            .map_err(|error| FederationError::Unreachable(error.without_url()))?;
        if !status.is_success() {
            let error: ErrorBody = serde_json::from_slice(&bytes).unwrap_or_default();
            return Err(FederationError::Rejected {
                status,
                error_type: error.error.error_type,
                message: error.error.message,
                request_id: request_id.unwrap_or_default(),
            });
        }
        let token: TokenResponse = serde_json::from_slice(&bytes).map_err(FederationError::Body)?;
        Ok(AccessToken {
            secret:     SecretValue::new(token.access_token),
            expires_at: requested + Duration::from_secs(token.expires_in),
        })
    }
}

#[async_trait]
impl CredentialProvider for AnthropicFederation {
    async fn credentials(
        &self,
        provider: &CatalogProvider,
    ) -> Result<Credentials, CredentialError> {
        if provider.id().as_str() != PROVIDER {
            return Err(CredentialError::NotConfigured {
                provider: provider.id().clone(),
            });
        }
        let token =
            self.token(provider.base_url())
                .await
                .map_err(|source| CredentialError::Unusable {
                    provider: provider.id().clone(),
                    reason:   "workload identity federation has no access token".to_owned(),
                    source:   Some(Box::new(source)),
                })?;
        Ok(Credentials::bearer(token))
    }

    /// Answers without an exchange, so a listing does not cause one.
    async fn is_configured(&self, provider: &CatalogProvider) -> bool {
        provider.id().as_str() == PROVIDER
    }
}

#[derive(Clone)]
struct AccessToken {
    secret:     SecretValue,
    expires_at: Instant,
}

impl AccessToken {
    /// Whether the token needs no refresh yet.
    fn is_fresh(&self, now: Instant) -> bool {
        self.expires_at > now + REFRESH_BEFORE
    }

    /// Whether requests may still send the token.
    fn is_usable(&self, now: Instant) -> bool {
        self.expires_at > now + STOP_USING_BEFORE
    }

    fn remaining_secs(&self, now: Instant) -> u64 {
        self.expires_at.saturating_duration_since(now).as_secs()
    }
}

struct FailedRefresh {
    at:    Instant,
    error: Arc<FederationError>,
}

/// Why there is no Anthropic access token. Never carries a token.
#[derive(Debug, Error)]
enum FederationError {
    #[error("the identity token source failed")]
    IdentityToken(#[source] Box<dyn StdError + Send + Sync>),
    #[error("Anthropic's token endpoint could not be reached")]
    Unreachable(#[source] reqwest::Error),
    #[error(
        "Anthropic refused the token exchange with {status} {error_type}: {message} (request id \
         {request_id:?}); its Console's authentication history says why"
    )]
    Rejected {
        status:     StatusCode,
        error_type: String,
        message:    String,
        request_id: String,
    },
    #[error("Anthropic's token endpoint answered with an unexpected body")]
    Body(#[source] serde_json::Error),
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    expires_in:   u64,
}

#[derive(Default, Deserialize)]
struct ErrorBody {
    #[serde(default)]
    error: ErrorDetail,
}

#[derive(Default, Deserialize)]
struct ErrorDetail {
    #[serde(rename = "type", default)]
    error_type: String,
    #[serde(default)]
    message:    String,
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::{env, fs, process};

    use async_trait::async_trait;
    use httpmock::{Mock, MockServer};
    use serde_json::json;

    use super::{AnthropicFederation, IdentityTokenFile, IdentityTokenSource};
    use crate::catalog::Catalog;
    use crate::credentials::{CredentialError, CredentialProvider, SecretValue};

    /// Issues `jwt-1`, `jwt-2`, ... and fails while `failing` is set.
    #[derive(Clone, Default)]
    struct Issuer {
        issued:  Arc<AtomicUsize>,
        failing: Arc<AtomicBool>,
    }

    impl Issuer {
        fn issued(&self) -> usize {
            self.issued.load(Ordering::SeqCst)
        }

        fn fail(&self) {
            self.failing.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl IdentityTokenSource for Issuer {
        async fn identity_token(&self) -> Result<SecretValue, Box<dyn StdError + Send + Sync>> {
            if self.failing.load(Ordering::SeqCst) {
                return Err("the identity provider is down".into());
            }
            let number = self.issued.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(SecretValue::new(format!("jwt-{number}")))
        }
    }

    /// The built-in catalog with Anthropic at the mock server.
    fn catalog(server: &MockServer) -> Result<Catalog, Box<dyn StdError>> {
        Ok(Catalog::builder()
            .with_builtin()
            .overlay_toml(&format!(
                "schema_version = 1\n[providers.anthropic]\nbase_url = \"{}\"\n",
                server.base_url()
            ))?
            .build()?)
    }

    /// A token endpoint that answers every exchange with `sk-ant-oat01-test`,
    /// valid for `expires_in` seconds.
    async fn token_endpoint(server: &MockServer, expires_in: u64) -> Mock<'_> {
        server
            .mock_async(|when, then| {
                when.method("POST").path("/v1/oauth/token");
                then.status(200).json_body(
                    json!({ "access_token": "sk-ant-oat01-test", "expires_in": expires_in }),
                );
            })
            .await
    }

    #[tokio::test]
    async fn exchanges_a_jwt_for_a_cached_bearer_token() -> Result<(), Box<dyn StdError>> {
        let server = MockServer::start_async().await;
        let exchange = server
            .mock_async(|when, then| {
                when.method("POST")
                    .path("/v1/oauth/token")
                    .header("content-type", "application/json")
                    .json_body(json!({
                        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                        "assertion": "jwt-1",
                        "federation_rule_id": "fdrl_rule",
                        "organization_id": "org-uuid",
                        "service_account_id": "svac_account",
                        "workspace_id": "wrkspc_workspace",
                    }));
                then.status(200)
                    .json_body(json!({ "access_token": "sk-ant-oat01-test", "expires_in": 3600 }));
            })
            .await;
        let catalog = catalog(&server)?;
        let anthropic = catalog.provider("anthropic")?;
        let issuer = Issuer::default();
        let federation = AnthropicFederation::new(issuer.clone(), "fdrl_rule", "org-uuid")?
            .with_service_account_id("svac_account")
            .with_workspace_id("wrkspc_workspace");

        for _ in 0..3 {
            let credentials = federation.credentials(anthropic).await?;
            let headers = credentials.http_headers(anthropic)?;
            assert_eq!(headers["authorization"], "Bearer sk-ant-oat01-test");
            assert!(headers.get("x-api-key").is_none());
            assert!(!format!("{credentials:?}").contains("sk-ant"));
        }
        // A fresh token is reused, not exchanged again.
        assert_eq!(exchange.calls_async().await, 1);
        assert_eq!(issuer.issued(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_token_near_expiry_is_kept_while_its_refresh_fails() -> Result<(), Box<dyn StdError>>
    {
        let server = MockServer::start_async().await;
        // Inside the two minutes before expiry, but not the last thirty
        // seconds: every caller tries a refresh, and may still send it.
        let exchange = token_endpoint(&server, 100).await;
        let catalog = catalog(&server)?;
        let anthropic = catalog.provider("anthropic")?;
        let issuer = Issuer::default();
        let federation = AnthropicFederation::new(issuer.clone(), "fdrl_rule", "org-uuid")?;

        federation.credentials(anthropic).await?;
        federation.credentials(anthropic).await?;
        // The second call refreshed, with a new JWT.
        assert_eq!(exchange.calls_async().await, 2);
        assert_eq!(issuer.issued(), 2);

        exchange.delete_async().await;
        let rejecting = server
            .mock_async(|when, then| {
                when.method("POST").path("/v1/oauth/token");
                then.status(401).json_body(json!({
                    "type": "error",
                    "error": { "type": "authentication_error", "message": "jti_reused" }
                }));
            })
            .await;
        for _ in 0..3 {
            let headers = federation
                .credentials(anthropic)
                .await?
                .http_headers(anthropic)?;
            assert_eq!(headers["authorization"], "Bearer sk-ant-oat01-test");
        }
        // One failed refresh, not one per call: the next waits out the
        // retry interval.
        assert_eq!(rejecting.calls_async().await, 1);
        assert_eq!(issuer.issued(), 3);
        Ok(())
    }

    #[tokio::test]
    async fn a_token_about_to_expire_is_not_sent_when_its_refresh_fails()
    -> Result<(), Box<dyn StdError>> {
        let server = MockServer::start_async().await;
        // Inside the last thirty seconds, so no caller may send it.
        let exchange = token_endpoint(&server, 20).await;
        let catalog = catalog(&server)?;
        let anthropic = catalog.provider("anthropic")?;
        let issuer = Issuer::default();
        let federation = AnthropicFederation::new(issuer.clone(), "fdrl_rule", "org-uuid")?;

        federation.credentials(anthropic).await?;
        issuer.fail();
        for _ in 0..2 {
            let error = federation
                .credentials(anthropic)
                .await
                .expect_err("an expiring token with no refresh is unusable");
            assert!(
                matches!(error, CredentialError::Unusable { .. }),
                "{error:?}"
            );
            let source = StdError::source(&error).ok_or("the error names its cause")?;
            assert_eq!(source.to_string(), "the identity token source failed");
        }
        assert_eq!(exchange.calls_async().await, 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_rejected_exchange_reports_anthropics_error_without_the_jwt()
    -> Result<(), Box<dyn StdError>> {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method("POST").path("/v1/oauth/token");
                then.status(400)
                    .header("request-id", "req_123")
                    .json_body(json!({
                        "type": "error",
                        "error": { "type": "invalid_grant", "message": "the rule does not match" }
                    }));
            })
            .await;
        let catalog = catalog(&server)?;
        let anthropic = catalog.provider("anthropic")?;
        let federation = AnthropicFederation::new(Issuer::default(), "fdrl_rule", "org-uuid")?;

        let error = federation
            .credentials(anthropic)
            .await
            .expect_err("a rejected exchange gives no token");
        let source = StdError::source(&error).ok_or("the error names its cause")?;
        let message = source.to_string();
        assert!(
            message.contains("400 Bad Request invalid_grant: the rule does not match"),
            "{message}"
        );
        assert!(message.contains("req_123"), "{message}");
        assert!(!format!("{message} {error:?}").contains("jwt-1"));
        Ok(())
    }

    #[tokio::test]
    async fn answers_only_for_anthropic_and_checks_presence_without_an_exchange()
    -> Result<(), Box<dyn StdError>> {
        let server = MockServer::start_async().await;
        let exchange = token_endpoint(&server, 3600).await;
        let catalog = catalog(&server)?;
        let federation = AnthropicFederation::new(Issuer::default(), "fdrl_rule", "org-uuid")?;

        assert!(
            federation
                .is_configured(catalog.provider("anthropic")?)
                .await
        );
        let openai = catalog.provider("openai")?;
        assert!(!federation.is_configured(openai).await);
        let error = federation
            .credentials(openai)
            .await
            .expect_err("federation serves only Anthropic");
        assert!(error.is_not_configured());
        assert_eq!(exchange.calls_async().await, 0);
        Ok(())
    }

    #[tokio::test]
    async fn the_token_file_is_reread_for_every_token()
    -> Result<(), Box<dyn StdError + Send + Sync>> {
        let directory = env::temp_dir().join(format!("lithos-federation-{}", process::id()));
        fs::create_dir_all(&directory)?;
        let path = directory.join("token");
        let file = IdentityTokenFile::new(&path);

        fs::write(&path, "jwt-1\n")?;
        assert_eq!(file.identity_token().await?.expose_secret(), "jwt-1");
        fs::write(&path, "jwt-2")?;
        assert_eq!(file.identity_token().await?.expose_secret(), "jwt-2");
        fs::write(&path, " \n")?;
        assert!(file.identity_token().await.is_err());

        fs::remove_dir_all(&directory)?;
        Ok(())
    }
}
