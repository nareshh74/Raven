//! Authenticated loopback admin API and serialized route mutations.

use crate::oauth::CallbackRoute;
use crate::routes::{valid_lane, LaneState, Route};
use crate::{full, reply, serve, Body, State, Surface};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;
use hyper::{header, Method, Request, Response, StatusCode};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, time::timeout};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
struct UpdateRoute {
    state: Option<LaneState>,
    hold: Option<bool>,
    #[serde(default, alias = "upstream_addr")]
    upstream: Option<SocketAddr>,
    #[serde(default, alias = "port", alias = "upstream_port")]
    slot_port: Option<u16>,
    #[serde(default, deserialize_with = "present_port")]
    dedicated_port: Option<Option<u16>>,
}

fn present_port<'de, D: Deserializer<'de>>(decoder: D) -> Result<Option<Option<u16>>, D::Error> {
    Option::deserialize(decoder).map(Some)
}

pub(crate) async fn handle(state: &Arc<State>, request: Request<Incoming>) -> Response<Body> {
    let supplied = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if !supplied.is_some_and(|token| authorized(token, &state.config.admin_token)) {
        let mut response = reply(StatusCode::UNAUTHORIZED, "bearer token required");
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            header::HeaderValue::from_static("Bearer"),
        );
        return response;
    }

    match (request.method(), request.uri().path()) {
        (&Method::GET, "/health") => return json(&serde_json::json!({"ok":true,"status":"ok"})),
        (&Method::GET, "/routes") => return json(&*state.routes.load_full()),
        (&Method::PUT, "/oauth/routes") => {
            let update = match decode::<CallbackRoute>(request.into_body()).await {
                Ok(update) if update.valid() => update,
                _ => return reply(StatusCode::BAD_REQUEST, "invalid OAuth route"),
            };
            let _guard = state.update.lock().await;
            if is_proxy_target(state, update.callback_addr) {
                return reply(StatusCode::BAD_REQUEST, "callback cannot target the proxy");
            }
            let mut routes = (*state.oauth.load_full()).clone();
            routes.insert(update.slot.clone(), update);
            state.oauth.store(Arc::new(routes));
            return reply(StatusCode::NO_CONTENT, "");
        }
        _ => (),
    }

    let Some(path) = request.uri().path().strip_prefix("/routes/lane/") else {
        return reply(StatusCode::NOT_FOUND, "unknown admin endpoint");
    };
    if let Some(lane) = path
        .strip_suffix("/disconnect-streams")
        .filter(|lane| valid_lane(lane))
    {
        if request.method() != Method::POST {
            return reply(StatusCode::METHOD_NOT_ALLOWED, "expected POST");
        }
        let _guard = state.update.lock().await;
        return match state.routes.load().get(lane) {
            Some(route) if route.state == LaneState::Active => {
                route.retire_old_streams();
                reply(StatusCode::NO_CONTENT, "")
            }
            Some(_) => reply(
                StatusCode::CONFLICT,
                "flip to active before disconnecting streams",
            ),
            None => reply(StatusCode::NOT_FOUND, "unknown lane"),
        };
    }
    if !valid_lane(path) {
        return reply(StatusCode::BAD_REQUEST, "invalid lane id");
    }
    let lane = path.to_owned();
    match *request.method() {
        Method::PUT => match decode(request.into_body()).await {
            Ok(update) => put(state, lane, update).await,
            Err(status) => reply(status, "invalid route update"),
        },
        Method::DELETE => {
            let _guard = state.update.lock().await;
            let mut routes = (*state.routes.load_full()).clone();
            let Some(route) = routes.remove(&lane) else {
                return reply(StatusCode::NOT_FOUND, "unknown lane");
            };
            state.routes.store(Arc::new(routes));
            state.changed.send_replace(());
            if let Some(listener) = route.listener {
                listener.cancel();
            }
            route.runtime.retired.send_replace(route.generation);
            reply(StatusCode::NO_CONTENT, "")
        }
        _ => reply(StatusCode::METHOD_NOT_ALLOWED, "expected PUT or DELETE"),
    }
}

async fn put(state: &Arc<State>, lane: String, update: UpdateRoute) -> Response<Body> {
    let _guard = state.update.lock().await;
    let mut routes = (*state.routes.load_full()).clone();
    let old = routes.get(&lane);
    let lane_state = match (update.state, update.hold) {
        (Some(lane_state), None) => lane_state,
        (None, Some(true)) => LaneState::CutoverHold,
        (None, Some(false)) => LaneState::Active,
        _ => return reply(StatusCode::BAD_REQUEST, "specify state or hold"),
    };
    if update.upstream.is_some() && update.slot_port.is_some() {
        return reply(
            StatusCode::BAD_REQUEST,
            "specify upstream or slot port, not both",
        );
    }
    let upstream = update.upstream.or_else(|| {
        update
            .slot_port
            .map(|port| (Ipv4Addr::LOCALHOST, port).into())
    });
    if upstream.is_some_and(|addr| !addr.ip().is_loopback() || addr.port() == 0) {
        return reply(
            StatusCode::BAD_REQUEST,
            "upstream must be a non-proxy loopback address",
        );
    }
    let upstream = upstream.or_else(|| old.and_then(|route| route.upstream));
    if lane_state == LaneState::Active && upstream.is_none() {
        return reply(StatusCode::BAD_REQUEST, "active lane requires an upstream");
    }
    let mut route = old.cloned().unwrap_or_else(|| Route {
        state: LaneState::Unavailable,
        upstream: None,
        dedicated_port: None,
        listener: None,
        runtime: Arc::default(),
        generation: 1,
        last_active: None,
        wake: None,
    });
    let mut started = None;
    let mut stopped = None;
    if let Some(port) = update.dedicated_port {
        if port != route.dedicated_port || port == Some(0) {
            if let Some(port) = port {
                let Ok(listener) = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await else {
                    return reply(StatusCode::CONFLICT, "could not bind dedicated port");
                };
                let Ok(address) = listener.local_addr() else {
                    return reply(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "could not read dedicated address",
                    );
                };
                let stop = CancellationToken::new();
                started = Some((listener, stop.clone()));
                stopped = route.listener.replace(stop);
                route.dedicated_port = Some(address.port());
            } else {
                stopped = route.listener.take();
                route.dedicated_port = None;
            }
        }
    }
    // Final listener set: bound + other lanes' dedicated ports + this lane's final port.
    let targets_proxy = |addr: SocketAddr| {
        state.bound.contains(&addr)
            || (addr.ip() == Ipv4Addr::LOCALHOST
                && (route.dedicated_port == Some(addr.port())
                    || routes
                        .iter()
                        .any(|(id, r)| *id != lane && r.dedicated_port == Some(addr.port()))))
    };
    if upstream.is_some_and(targets_proxy) {
        return reply(StatusCode::BAD_REQUEST, "upstream resolves to the proxy");
    }
    if let Some(port) = route.dedicated_port.filter(|_| started.is_some()) {
        let hits = |addr: SocketAddr| addr.ip() == Ipv4Addr::LOCALHOST && addr.port() == port;
        if routes
            .iter()
            .any(|(id, r)| *id != lane && r.upstream.is_some_and(hits))
            || state.oauth.load().values().any(|o| hits(o.callback_addr))
        {
            return reply(
                StatusCode::BAD_REQUEST,
                "dedicated port is targeted by another lane or OAuth callback",
            );
        }
    }
    if lane_state == LaneState::Active {
        if route.last_active.is_some() && route.last_active != upstream {
            route.generation += 1;
        }
        route.last_active = upstream;
    }
    route.wake = if lane_state == LaneState::Sleeping {
        Some(route.wake.unwrap_or_default())
    } else {
        None
    };
    route.state = lane_state;
    route.upstream = upstream;
    let result = json(&route);
    let runtime = route.runtime.clone();
    routes.insert(lane.clone(), route);
    state.routes.store(Arc::new(routes));
    state.changed.send_replace(());
    if let Some(stop) = stopped {
        stop.cancel();
    }
    if let Some((listener, stop)) = started {
        tokio::spawn(serve(
            state.clone(),
            listener,
            Surface::Dedicated(lane, runtime, stop.clone()),
            stop,
        ));
    }
    result
}

pub(crate) fn is_proxy_target(state: &State, addr: SocketAddr) -> bool {
    state.bound.contains(&addr)
        || state.routes.load().values().any(|route| {
            addr.ip() == Ipv4Addr::LOCALHOST && route.dedicated_port == Some(addr.port())
        })
}

fn authorized(supplied: &str, expected: &str) -> bool {
    bool::from(Sha256::digest(supplied).ct_eq(&Sha256::digest(expected)))
}

async fn decode<T: DeserializeOwned>(body: Incoming) -> Result<T, StatusCode> {
    let data = timeout(
        Duration::from_secs(5),
        Limited::new(body, 16 * 1024).collect(),
    )
    .await
    .map_err(|_| StatusCode::REQUEST_TIMEOUT)?
    .map_err(|_| StatusCode::BAD_REQUEST)?;
    serde_json::from_slice(&data.to_bytes()).map_err(|_| StatusCode::BAD_REQUEST)
}

fn json(value: &impl Serialize) -> Response<Body> {
    let mut response = Response::new(full(
        serde_json::to_vec(value).expect("serializable proxy state"),
    ));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    response
}
