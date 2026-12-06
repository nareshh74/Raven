//! Verifies short-lived OAuth state and relays callbacks to the originating slot.

use crate::{proxy, reply, Body, State};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use hmac::{Hmac, Mac};
use hyper::body::Incoming;
use hyper::{header, Method, Request, Response, StatusCode};
use serde::Deserialize;
use sha2::Sha256;
use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

const STATE_TTL: u64 = 300;
const CLAIM_CAP: usize = 4096;

pub(crate) type Claims = Mutex<HashMap<String, u64>>;

/// Atomically claim a verified `(slot, state)` once. Entries expire with the signed
/// state; expired entries are purged first, live ones are never evicted.
fn claim(map: &Claims, key: String, expires: u64, now: u64, cap: usize) -> Result<(), StatusCode> {
    let mut m = map.lock().unwrap_or_else(|e| e.into_inner());
    if m.contains_key(&key) && m[&key] > now {
        return Err(StatusCode::CONFLICT);
    }
    if m.len() >= cap {
        m.retain(|_, exp| *exp > now);
        if m.len() >= cap {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
    }
    m.insert(key, expires);
    Ok(())
}

#[derive(Clone, Deserialize)]
pub(crate) struct CallbackRoute {
    #[serde(alias = "slot_id")]
    pub slot: String,
    #[serde(alias = "lane_id")]
    lane: Option<String>,
    #[serde(alias = "hmac_secret")]
    secret: String,
    #[serde(
        alias = "upstream",
        alias = "callback_port",
        alias = "slot_oauth_port",
        deserialize_with = "callback_addr"
    )]
    pub callback_addr: SocketAddr,
}

#[derive(Deserialize)]
struct StatePayload {
    iat: u64,
    lane: String,
    state: String,
}

fn callback_addr<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<SocketAddr, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Address {
        Addr(SocketAddr),
        Port(u16),
    }
    Ok(match Address::deserialize(decoder)? {
        Address::Addr(addr) => addr,
        Address::Port(port) => (Ipv4Addr::LOCALHOST, port).into(),
    })
}

impl CallbackRoute {
    pub(crate) fn valid(&self) -> bool {
        !self.slot.is_empty()
            && self.slot.len() <= 128
            && self
                .slot
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
            && self.callback_addr.ip().is_loopback()
            && self.callback_addr.port() != 0
            && !self.secret.is_empty()
    }
}

pub(crate) async fn handle(state: &State, request: Request<Incoming>) -> Response<Body> {
    if request.uri().path() != "/oauth/callback" {
        return reply(StatusCode::NOT_FOUND, "unknown callback endpoint");
    }
    if request.method() != Method::GET {
        return reply(StatusCode::METHOD_NOT_ALLOWED, "expected GET");
    }
    let response = match callback_target(state, request.uri().query().unwrap_or_default()) {
        Ok(addr) => proxy::forward(state, request, addr, None).await,
        Err((status, body)) => reply(status, body),
    };
    let mut response = response;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response.headers_mut().insert(
        header::REFERRER_POLICY,
        header::HeaderValue::from_static("no-referrer"),
    );
    response
}

fn callback_target(state: &State, query: &str) -> Result<SocketAddr, (StatusCode, &'static str)> {
    callback_inner(state, query).map_err(|s| match s {
        StatusCode::CONFLICT => (s, "OAuth state already used"),
        StatusCode::SERVICE_UNAVAILABLE => (s, "OAuth claim table full"),
        _ => (s, "invalid OAuth state"),
    })
}

fn callback_inner(state: &State, query: &str) -> Result<SocketAddr, StatusCode> {
    let mut states = form_urlencoded::parse(query.as_bytes()).filter(|(key, _)| key == "state");
    let (_, token) = states.next().ok_or(StatusCode::BAD_REQUEST)?;
    if states.next().is_some() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let (signed, tag) = token.rsplit_once('.').ok_or(StatusCode::BAD_REQUEST)?;
    let (slot, nonce) = signed.split_once('.').ok_or(StatusCode::BAD_REQUEST)?;
    let routes = state.oauth.load();
    let route = routes.get(slot).ok_or(StatusCode::FORBIDDEN)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .as_secs();
    let iat = verify(
        &route.secret,
        route.lane.as_deref(),
        signed,
        nonce,
        tag,
        now,
    )?;
    claim(&state.oauth_claims, signed.to_string(), iat.saturating_add(STATE_TTL), now, CLAIM_CAP)?;
    Ok(route.callback_addr)
}

fn verify(
    secret: &str,
    lane: Option<&str>,
    signed: &str,
    nonce: &str,
    tag: &str,
    now: u64,
) -> Result<u64, StatusCode> {
    if !tag
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let mut signature = [0; 32];
    hex::decode_to_slice(tag, &mut signature).map_err(|_| StatusCode::BAD_REQUEST)?;
    let mut mac =
        Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key size");
    mac.update(signed.as_bytes());
    mac.verify_slice(&signature)
        .map_err(|_| StatusCode::FORBIDDEN)?;
    let decoded = URL_SAFE_NO_PAD
        .decode(nonce)
        .map_err(|_| StatusCode::BAD_REQUEST)?;
    let payload: StatePayload =
        serde_json::from_slice(&decoded).map_err(|_| StatusCode::BAD_REQUEST)?;
    if payload.state.is_empty() || payload.lane.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    if lane.is_some_and(|lane| lane != payload.lane)
        || !now.checked_sub(payload.iat).is_some_and(|age| age < STATE_TTL)
    {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(payload.iat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_expires_at_300_seconds_and_rejects_future_timestamp() {
        let secret = "test secret";
        let nonce = URL_SAFE_NO_PAD.encode(br#"{"state":"original","lane":"prod","iat":123}"#);
        let signed = format!("slot.{nonce}");
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(signed.as_bytes());
        let tag = hex::encode(mac.finalize().into_bytes());
        assert_eq!(
            verify(secret, Some("prod"), &signed, &nonce, &tag, 422),
            Ok(123)
        );
        assert_eq!(
            verify(secret, None, &signed, &nonce, &tag, 423),
            Err(StatusCode::FORBIDDEN)
        );
        assert_eq!(
            verify(secret, None, &signed, &nonce, &tag, 122),
            Err(StatusCode::FORBIDDEN)
        );
        assert_eq!(
            verify(secret, None, &signed, &nonce, "", 123),
            Err(StatusCode::BAD_REQUEST)
        );
    }

    #[test]
    fn claim_is_one_shot_bounded_and_never_evicts_live() {
        let m = Claims::default();
        assert_eq!(claim(&m, "a".into(), 400, 100, 2), Ok(()));
        assert_eq!(claim(&m, "a".into(), 400, 101, 2), Err(StatusCode::CONFLICT));
        assert_eq!(claim(&m, "b".into(), 400, 101, 2), Ok(()));
        assert_eq!(claim(&m, "c".into(), 400, 102, 2), Err(StatusCode::SERVICE_UNAVAILABLE));
        assert!(m.lock().unwrap().contains_key("a"));
        assert_eq!(claim(&m, "c".into(), 900, 401, 2), Ok(()));
        assert_eq!(claim(&m, "a".into(), 900, 402, 2), Ok(()));
    }
}
