//! V0 — preflight.
//!
//! Everything here is free or near-free. The local tests are not ignored; only
//! the live catalog checks spend network calls.

use std::env;

use lithos_llm::types::{CostSource, ErrorKind};

use crate::particle;
use crate::support::{self, TestResult};

#[tokio::test]
async fn an_oversized_output_cap_is_rejected_locally() -> TestResult {
    let client = particle::client_with_key("preflight-key");
    let request = particle::request("particle-1")
        .user("Hello")
        .max_output_tokens(2_000_000)
        .build()?;
    let error = client
        .complete(request)
        .await
        .expect_err("an output cap above the model limit must be refused");
    assert_eq!(error.kind(), ErrorKind::InvalidRequest);
    assert_eq!(error.provider_code(), Some("max_output_tokens"));
    Ok(())
}

#[test]
fn an_unknown_model_is_a_selection_error() -> TestResult {
    let client = particle::client_with_key("preflight-key");
    let request = lithos_llm::Request::builder()
        .model("no-such-model-anywhere")
        .user("Hello")
        .build()?;
    assert!(
        client.resolve_route(&request).is_err(),
        "an unknown bare model id must not resolve"
    );
    Ok(())
}

/// The built-in Particle row works end to end: `Client::from_env` resolves
/// the conventional `PARTICLE_API_KEY` mapping, Particle-1 resolves, and
/// catalog pricing produces a cost.
#[tokio::test]
#[ignore = "live Particle call; run with `mise run test:e2e`"]
async fn the_builtin_catalog_reaches_particle() -> TestResult {
    if let Some(skip) = support::live_only("the unproxied built-in base URL") {
        return skip;
    }
    if env::var(particle::KEY_VARIABLE).is_err() {
        return support::skip("PARTICLE_API_KEY is unset");
    }
    let client = lithos_llm::Client::from_env()?.client;
    let request = lithos_llm::Request::builder()
        .model("particle/particle-1")
        .user("In one short sentence, say hello.")
        .max_output_tokens(8192)
        .build()?;
    let response = client.complete(request).await?;
    assert!(!response.text().trim().is_empty());
    let cost = response.cost.ok_or("the response carries no cost")?;
    assert_eq!(cost.source, CostSource::Catalog);
    assert!(cost.usd_micros > 0);
    Ok(())
}

/// Every configured wire id must be available from Particle before the E2E
/// suite attempts completions.
#[tokio::test]
#[ignore = "live Particle call; run with `mise run test:e2e`"]
async fn the_live_listing_contains_every_configured_wire_id() -> TestResult {
    if let Some(skip) = support::live_only("the model listing endpoint") {
        return skip;
    }
    let Ok(key) = env::var(particle::KEY_VARIABLE) else {
        return support::skip("PARTICLE_API_KEY is unset");
    };
    let listing: serde_json::Value = reqwest::Client::new()
        .get("https://api.particle.ai/v1/models")
        .bearer_auth(key)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let live: Vec<&str> = listing["data"]
        .as_array()
        .ok_or("the model listing carries no data array")?
        .iter()
        .filter_map(|model| model["id"].as_str())
        .collect();
    let catalog = particle::catalog();
    let provider = catalog.provider(particle::PROVIDER)?;
    for model in provider.models() {
        let api_model = model.api_model();
        if live.contains(&api_model) {
            continue;
        }
        // Particle lists Kimi and GLM only while their services are healthy,
        // and answers 503 `model_unavailable` for them meanwhile.
        if matches!(model.id().as_str(), "kimi-k3.1-pro" | "glm-5.3-flash") {
            support::observe(&format!("{api_model} is not listed right now"));
            continue;
        }
        panic!(
            "catalog model {} is gone from the live listing (wire id {api_model})",
            model.id()
        );
    }
    Ok(())
}
