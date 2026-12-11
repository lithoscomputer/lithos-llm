//! Request header assembly and response header reading.
//!
//! Every header source for one request is merged here in one precedence:
//! codec headers, then the provider's catalog default headers, then the
//! credential headers, so credentials win every collision. The credential
//! headers themselves are computed as data by [`credential_headers`], one
//! exit per authentication scheme, so the rule is unit-testable without a
//! [`HeaderMap`].

use std::collections::BTreeMap;
use std::time::Duration;

use reqwest::header::{DATE, HeaderMap, HeaderName, HeaderValue};

use super::classify::{parse_http_date, parse_rate_limit_reset};
use crate::catalog::{AuthScheme, ProviderId};
use crate::credentials::{CredentialHeader, Credentials, HttpAuthentication, SecretValue};
use crate::types::{Error, ErrorKind, RateLimits};

/// Normalizes the OpenAI and Anthropic rate-limit header families.
///
/// Request resets and token resets stay separate, and both keep the provider's
/// own formatting. OpenAI sends Go durations such as `6m0s`; Anthropic sends
/// RFC 3339 instants. Callers that need a duration parse the string themselves.
pub(super) fn rate_limits(headers: &HeaderMap) -> Option<RateLimits> {
    let limits = RateLimits {
        request_limit:     header_u64(headers, &[
            "x-ratelimit-limit-requests",
            "anthropic-ratelimit-requests-limit",
        ]),
        request_remaining: header_u64(headers, &[
            "x-ratelimit-remaining-requests",
            "anthropic-ratelimit-requests-remaining",
        ]),
        request_reset:     header_string(headers, &[
            "x-ratelimit-reset-requests",
            "anthropic-ratelimit-requests-reset",
        ]),
        token_limit:       header_u64(headers, &[
            "x-ratelimit-limit-tokens",
            "anthropic-ratelimit-tokens-limit",
        ]),
        token_remaining:   header_u64(headers, &[
            "x-ratelimit-remaining-tokens",
            "anthropic-ratelimit-tokens-remaining",
        ]),
        token_reset:       header_string(headers, &[
            "x-ratelimit-reset-tokens",
            "anthropic-ratelimit-tokens-reset",
        ]),
    };
    (limits != RateLimits::default()).then_some(limits)
}

/// The wait until a spent allowance resets, read from the rate-limit headers:
/// the latest reset among the allowances the response reports as spent
/// (`remaining` of 0). A response that reports no spent allowance advises no
/// wait, because its resets say nothing about the limit that was hit.
///
/// An absolute reset is measured against the provider's clock, read from the
/// response's `Date` header, so a skewed local clock does not stretch or
/// shrink the wait. `local_now` is this machine's time since the Unix epoch.
///
/// This is the advised wait for a 429 that sends no `Retry-After`, such as
/// Venice's per-minute request and token limits.
pub(super) fn rate_limit_reset_wait(headers: &HeaderMap, local_now: Duration) -> Option<Duration> {
    let limits = rate_limits(headers)?;
    let now = provider_now(headers, local_now);
    [
        (limits.request_remaining, limits.request_reset),
        (limits.token_remaining, limits.token_reset),
    ]
    .iter()
    .filter(|(remaining, _)| *remaining == Some(0))
    .filter_map(|(_, reset)| parse_rate_limit_reset(reset.as_deref()?, now))
    .max()
}

/// The provider's time since the Unix epoch when it sent the response.
///
/// `Date` has whole seconds, so the provider's clock was somewhere in that
/// second: the local clock is kept when it falls inside it, and otherwise
/// replaced by the nearer end. Without a readable `Date`, the local clock
/// stands.
fn provider_now(headers: &HeaderMap, local_now: Duration) -> Duration {
    let Some(date) = headers
        .get(DATE)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_http_date)
        .and_then(|seconds| u64::try_from(seconds).ok())
        .map(Duration::from_secs)
    else {
        return local_now;
    };
    local_now.clamp(date, date + Duration::from_secs(1))
}

fn header_u64(headers: &HeaderMap, names: &[&str]) -> Option<u64> {
    names.iter().find_map(|name| {
        headers
            .get(*name)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse().ok())
    })
}

fn header_string(headers: &HeaderMap, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| {
        headers
            .get(*name)
            .and_then(|value| value.to_str().ok())
            .map(ToOwned::to_owned)
    })
}

/// Merges every header source for one request into `headers`, later sources
/// winning.
///
/// `headers` may already hold the client's default headers and the JSON
/// content type, which every source here replaces. The order is codec
/// headers, then provider default headers from the catalog, then credential
/// headers. Credentials therefore win every collision.
/// `credentials` is `None` for a request the caller authenticates afterwards,
/// as the SigV4 signer does.
pub(super) fn merge_headers(
    headers: &mut HeaderMap,
    provider: &ProviderId,
    scheme: &AuthScheme,
    codec_headers: &[(String, String)],
    default_headers: &BTreeMap<String, String>,
    credentials: Option<&Credentials>,
) -> Result<(), Error> {
    for (name, value) in codec_headers {
        insert_header(headers, provider, name, value)?;
    }
    headers.extend(default_header_map(provider, default_headers)?);
    if let Some(credentials) = credentials {
        headers.extend(credential_header_map(provider, scheme, credentials)?);
    }
    Ok(())
}

/// The provider's catalog default headers as a [`HeaderMap`] of ordinary,
/// non-sensitive values.
///
/// # Errors
///
/// [`ErrorKind::Configuration`] when a header name or value is not valid HTTP.
pub(crate) fn default_header_map(
    provider: &ProviderId,
    default_headers: &BTreeMap<String, String>,
) -> Result<HeaderMap, Error> {
    let mut headers = HeaderMap::new();
    for (name, value) in default_headers {
        insert_header(&mut headers, provider, name, value)?;
    }
    Ok(headers)
}

/// The credential headers as a [`HeaderMap`] of sensitive values, a later
/// header with the same name replacing an earlier one.
///
/// # Errors
///
/// The errors of [`credential_headers`], and [`ErrorKind::Configuration`]
/// when a header name or value is not valid HTTP.
pub(crate) fn credential_header_map(
    provider: &ProviderId,
    scheme: &AuthScheme,
    credentials: &Credentials,
) -> Result<HeaderMap, Error> {
    let mut headers = HeaderMap::new();
    for header in credential_headers(provider, scheme, credentials)? {
        insert_secret_header(&mut headers, provider, &header)?;
    }
    Ok(headers)
}

/// The credential headers the provider's scheme accepts, in send order.
///
/// The primary authentication header comes first, then any extra headers the
/// credentials carry. Every header here is a secret and is inserted as one.
///
/// # Errors
///
/// [`ErrorKind::Authentication`] when the credentials do not match the
/// scheme, and [`ErrorKind::Configuration`] for AWS default-chain credentials,
/// which the SigV4 signer applies rather than a header.
fn credential_headers(
    provider: &ProviderId,
    scheme: &AuthScheme,
    credentials: &Credentials,
) -> Result<Vec<CredentialHeader>, Error> {
    let mut headers = Vec::new();
    let http = match (scheme, credentials) {
        (AuthScheme::None, Credentials::Http(http))
            if matches!(http.auth, HttpAuthentication::None) =>
        {
            http
        }
        (AuthScheme::Bearer { header, prefix }, Credentials::Http(http)) => {
            let HttpAuthentication::Bearer(secret) = &http.auth else {
                return Err(scheme_mismatch(provider));
            };
            headers.push(CredentialHeader::new(
                header,
                SecretValue::new(format!("{prefix}{}", secret.expose_secret())),
            ));
            http
        }
        (
            AuthScheme::Header {
                name,
                accepts_bearer,
            },
            Credentials::Http(http),
        ) => {
            match &http.auth {
                HttpAuthentication::Header(header) if name.eq_ignore_ascii_case(&header.name) => {
                    headers.push(header.clone());
                }
                HttpAuthentication::Bearer(secret) if *accepts_bearer => {
                    headers.push(CredentialHeader::new(
                        "authorization",
                        SecretValue::new(format!("Bearer {}", secret.expose_secret())),
                    ));
                }
                _ => return Err(scheme_mismatch(provider)),
            }
            http
        }
        (AuthScheme::Headers, Credentials::Http(http)) => {
            match &http.auth {
                HttpAuthentication::None => {}
                // The scheme names no primary header, so a bearer secret uses
                // the conventional `authorization` header.
                HttpAuthentication::Bearer(secret) => headers.push(CredentialHeader::new(
                    "authorization",
                    SecretValue::new(format!("Bearer {}", secret.expose_secret())),
                )),
                HttpAuthentication::Header(header) => headers.push(header.clone()),
            }
            http
        }
        (
            AuthScheme::BedrockBearer | AuthScheme::Aws { .. },
            Credentials::BedrockBearer(secret),
        ) => {
            headers.push(CredentialHeader::new(
                "authorization",
                SecretValue::new(format!("Bearer {}", secret.expose_secret())),
            ));
            return Ok(headers);
        }
        (AuthScheme::Aws { .. }, Credentials::AwsDefaultChain { .. }) => {
            return Err(Error::new(
                ErrorKind::Configuration,
                "AWS default-chain signing is not available in the HTTP Bedrock adapter",
            )
            .with_provider(provider.clone()));
        }
        _ => return Err(scheme_mismatch(provider)),
    };
    headers.extend(http.extra_headers.iter().cloned());
    Ok(headers)
}

fn insert_secret_header(
    headers: &mut HeaderMap,
    provider: &ProviderId,
    header: &CredentialHeader,
) -> Result<(), Error> {
    insert_secret(
        headers,
        provider,
        &header.name,
        header.value.expose_secret(),
    )
}

/// Inserts one non-secret header, replacing any earlier value.
fn insert_header(
    headers: &mut HeaderMap,
    provider: &ProviderId,
    name: &str,
    value: &str,
) -> Result<(), Error> {
    let (name, value) = header_parts(provider, name, value)?;
    headers.insert(name, value);
    Ok(())
}

/// Inserts one secret header, marking it as sensitive so HTTP/2 never places
/// it in a shared compression table.
fn insert_secret(
    headers: &mut HeaderMap,
    provider: &ProviderId,
    name: &str,
    secret: &str,
) -> Result<(), Error> {
    let (name, mut value) = header_parts(provider, name, secret)?;
    value.set_sensitive(true);
    headers.insert(name, value);
    Ok(())
}

fn header_parts(
    provider: &ProviderId,
    name: &str,
    value: &str,
) -> Result<(HeaderName, HeaderValue), Error> {
    let name = HeaderName::from_bytes(name.as_bytes()).map_err(|source| {
        Error::new(
            ErrorKind::Configuration,
            format!("provider {provider} has an invalid HTTP header name"),
        )
        .with_provider(provider.clone())
        .with_source(source)
    })?;
    let value = HeaderValue::from_str(value).map_err(|source| {
        Error::new(
            ErrorKind::Configuration,
            format!("provider {provider} has an invalid HTTP header value"),
        )
        .with_provider(provider.clone())
        .with_source(source)
    })?;
    Ok((name, value))
}

fn scheme_mismatch(provider: &ProviderId) -> Error {
    Error::new(
        ErrorKind::Authentication,
        format!("credentials for provider {provider} do not match its authentication scheme"),
    )
    .with_provider(provider.clone())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::Duration;

    use reqwest::header::{HeaderMap, HeaderValue};

    use super::{
        credential_headers, default_header_map, merge_headers, rate_limit_reset_wait, rate_limits,
    };
    use crate::catalog::{AuthScheme, ProviderId};
    use crate::credentials::{
        CredentialHeader, Credentials, HttpAuthentication, HttpCredentials, SecretValue,
    };
    use crate::types::{Error, ErrorKind};

    fn headers_for(
        scheme: &AuthScheme,
        codec: &[(&str, &str)],
        defaults: &[(&str, &str)],
        credentials: &Credentials,
    ) -> Result<HeaderMap, Error> {
        let codec: Vec<(String, String)> = codec
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        let defaults: BTreeMap<String, String> = defaults
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        let mut headers = HeaderMap::new();
        merge_headers(
            &mut headers,
            &ProviderId::new("openai"),
            scheme,
            &codec,
            &defaults,
            Some(credentials),
        )?;
        Ok(headers)
    }

    fn value(headers: &HeaderMap, name: &str) -> Option<String> {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(ToOwned::to_owned)
    }

    #[test]
    fn applies_bearer_authentication_with_extra_headers() {
        let scheme = AuthScheme::Bearer {
            header: "authorization".to_owned(),
            prefix: "Bearer ".to_owned(),
        };
        let credentials = Credentials::Http(
            HttpCredentials::new(HttpAuthentication::Bearer(SecretValue::new("key")))
                .with_header(CredentialHeader::new(
                    "openai-organization",
                    SecretValue::new("org-1"),
                ))
                .with_header(CredentialHeader::new(
                    "openai-project",
                    SecretValue::new("proj-1"),
                )),
        );

        let headers = headers_for(&scheme, &[], &[], &credentials).expect("headers should merge");

        assert_eq!(
            value(&headers, "authorization").as_deref(),
            Some("Bearer key")
        );
        assert_eq!(
            value(&headers, "openai-organization").as_deref(),
            Some("org-1")
        );
        assert_eq!(value(&headers, "openai-project").as_deref(), Some("proj-1"));
    }

    #[test]
    fn applies_several_credential_headers_without_authentication() {
        let credentials = Credentials::headers([
            CredentialHeader::new("modal-key", SecretValue::new("key")),
            CredentialHeader::new("modal-secret", SecretValue::new("secret")),
        ]);

        let headers =
            headers_for(&AuthScheme::None, &[], &[], &credentials).expect("headers should merge");

        assert_eq!(value(&headers, "modal-key").as_deref(), Some("key"));
        assert_eq!(value(&headers, "modal-secret").as_deref(), Some("secret"));
    }

    #[test]
    fn credential_headers_win_over_codec_and_provider_headers() {
        let credentials = Credentials::headers([CredentialHeader::new(
            "x-shared",
            SecretValue::new("from-credentials"),
        )]);

        let headers = headers_for(
            &AuthScheme::None,
            &[("x-shared", "from-codec"), ("x-codec", "from-codec")],
            &[("x-shared", "from-defaults"), ("x-codec", "from-defaults")],
            &credentials,
        )
        .expect("headers should merge");

        assert_eq!(
            value(&headers, "x-shared").as_deref(),
            Some("from-credentials")
        );
        assert_eq!(value(&headers, "x-codec").as_deref(), Some("from-defaults"));
    }

    #[test]
    fn default_header_map_reports_an_invalid_header_as_configuration() {
        let provider = ProviderId::new("openai");
        for (name, value) in [("x api key", "value"), ("x-trace", "one\ntwo")] {
            let defaults = BTreeMap::from([(name.to_owned(), value.to_owned())]);

            let error = default_header_map(&provider, &defaults)
                .expect_err("an invalid header should be rejected");

            assert_eq!(error.kind(), ErrorKind::Configuration);
            assert_eq!(error.provider(), Some(&provider));
        }
    }

    #[test]
    fn reports_a_scheme_mismatch() {
        let scheme = AuthScheme::Header {
            name:           "x-api-key".to_owned(),
            accepts_bearer: false,
        };
        let credentials = Credentials::header(CredentialHeader::new(
            "x-other-key",
            SecretValue::new("key"),
        ));

        let error =
            headers_for(&scheme, &[], &[], &credentials).expect_err("the scheme should not match");

        assert_eq!(error.kind(), ErrorKind::Authentication);
    }

    #[test]
    fn normalizes_successful_rate_limit_headers() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-ratelimit-limit-requests",
            HeaderValue::from_static("100"),
        );
        headers.insert(
            "anthropic-ratelimit-tokens-remaining",
            HeaderValue::from_static("9000"),
        );

        let limits = rate_limits(&headers).expect("rate limits should be present");

        assert_eq!(limits.request_limit, Some(100));
        assert_eq!(limits.token_remaining, Some(9000));
        assert_eq!(limits.request_remaining, None);
    }

    #[test]
    fn keeps_request_and_token_resets_separate() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-ratelimit-reset-requests",
            HeaderValue::from_static("6m0s"),
        );
        headers.insert("x-ratelimit-reset-tokens", HeaderValue::from_static("1.5s"));

        let limits = rate_limits(&headers).expect("rate limits should be present");

        assert_eq!(limits.request_reset.as_deref(), Some("6m0s"));
        assert_eq!(limits.token_reset.as_deref(), Some("1.5s"));
    }

    #[test]
    fn waits_for_the_latest_reset_of_a_spent_allowance() {
        let now = Duration::from_secs(1_796_655_600);
        let headers = |pairs: &[(&'static str, &'static str)]| {
            let mut headers = HeaderMap::new();
            for (name, value) in pairs {
                headers.insert(*name, HeaderValue::from_static(value));
            }
            headers
        };

        // Venice: both allowances spent, resets in epoch milliseconds.
        let venice = headers(&[
            ("x-ratelimit-remaining-requests", "0"),
            ("x-ratelimit-reset-requests", "1796655620000"),
            ("x-ratelimit-remaining-tokens", "0"),
            ("x-ratelimit-reset-tokens", "1796655640000"),
        ]);
        assert_eq!(
            rate_limit_reset_wait(&venice, now),
            Some(Duration::from_secs(40))
        );

        // Only the token allowance is spent: the request allowance's later
        // reset does not hold the retry back.
        let tokens = headers(&[
            ("x-ratelimit-remaining-requests", "4999"),
            ("x-ratelimit-reset-requests", "6m0s"),
            ("x-ratelimit-remaining-tokens", "0"),
            ("x-ratelimit-reset-tokens", "20s"),
        ]);
        assert_eq!(
            rate_limit_reset_wait(&tokens, now),
            Some(Duration::from_secs(20))
        );

        // No allowance reported as spent: the resets say nothing about the
        // limit that was hit.
        let unreported = headers(&[
            ("x-ratelimit-remaining-requests", "4999"),
            ("x-ratelimit-reset-requests", "6m0s"),
            ("x-ratelimit-reset-tokens", "20s"),
        ]);
        assert_eq!(rate_limit_reset_wait(&unreported, now), None);

        assert_eq!(rate_limit_reset_wait(&HeaderMap::new(), now), None);
    }

    #[test]
    fn measures_an_absolute_reset_against_the_providers_clock() {
        // The provider's clock reads 2100-01-01T00:00:00Z, and the reset is
        // 40 seconds after that.
        let spent = |date: Option<&'static str>| {
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-ratelimit-remaining-tokens",
                HeaderValue::from_static("0"),
            );
            headers.insert(
                "x-ratelimit-reset-tokens",
                HeaderValue::from_static("4102444840000"),
            );
            if let Some(date) = date {
                headers.insert("date", HeaderValue::from_static(date));
            }
            headers
        };
        let dated = spent(Some("Fri, 01 Jan 2100 00:00:00 GMT"));
        let provider = Duration::from_secs(4_102_444_800);

        // A local clock five minutes behind or ahead does not change the wait.
        let behind = Duration::from_secs(4_102_444_500);
        let ahead = Duration::from_secs(4_102_445_100);
        for local in [behind, ahead] {
            let wait = rate_limit_reset_wait(&dated, local).expect("the reset is ahead");
            assert!(
                wait >= Duration::from_secs(39) && wait <= Duration::from_secs(40),
                "{wait:?}"
            );
        }

        // A local clock inside the `Date` second keeps its precision.
        assert_eq!(
            rate_limit_reset_wait(&dated, provider + Duration::from_millis(250)),
            Some(Duration::from_millis(39_750))
        );

        // Without `Date`, the local clock is all there is.
        assert_eq!(
            rate_limit_reset_wait(&spent(None), behind),
            Some(Duration::from_secs(340))
        );
    }

    #[test]
    fn credential_headers_put_the_primary_header_first_then_the_extras() {
        let scheme = AuthScheme::Bearer {
            header: "authorization".to_owned(),
            prefix: "Bearer ".to_owned(),
        };
        let credentials = Credentials::Http(
            HttpCredentials::new(HttpAuthentication::Bearer(SecretValue::new("key"))).with_header(
                CredentialHeader::new("openai-project", SecretValue::new("proj-1")),
            ),
        );

        let headers = credential_headers(&ProviderId::new("openai"), &scheme, &credentials)
            .expect("bearer credentials match a bearer scheme");

        let names: Vec<&str> = headers.iter().map(|header| header.name.as_str()).collect();
        assert_eq!(names, ["authorization", "openai-project"]);
        assert_eq!(headers[0].value.expose_secret(), "Bearer key");
    }

    #[test]
    fn a_bedrock_key_is_one_bearer_header_under_either_bedrock_scheme() {
        let credentials = Credentials::BedrockBearer(SecretValue::new("abc"));
        for scheme in [AuthScheme::BedrockBearer, AuthScheme::Aws { region: None }] {
            let headers = credential_headers(&ProviderId::new("bedrock"), &scheme, &credentials)
                .expect("a Bedrock key matches both Bedrock schemes");
            assert_eq!(headers.len(), 1);
            assert_eq!(headers[0].name, "authorization");
            assert_eq!(headers[0].value.expose_secret(), "Bearer abc");
        }
    }
}
