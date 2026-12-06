//! Host-preserving HTTP forwarding and restart-aware SSE streaming.

use crate::routes::{admit, dedicated_host_ok, host_lane, LaneRuntime, Route};
use crate::{log_io, reply, ws, Body, BoxError, State};
use futures_util::stream;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::Incoming;
use hyper::{header, HeaderMap, Method, Request, Response, StatusCode};
use std::{net::SocketAddr, sync::Arc};

pub(crate) async fn ingress(
    state: Arc<State>,
    dedicated: Option<(String, Arc<LaneRuntime>)>,
    request: Request<Incoming>,
) -> Response<Body> {
    let (lane, runtime) = match dedicated {
        Some((lane, runtime)) => {
            if !dedicated_host_ok(request.headers(), &lane) {
                return reply(StatusCode::NOT_FOUND, "unknown Host");
            }
            (lane, Some(runtime))
        }
        None => match host_lane(request.headers()) {
            Some(lane) => (lane, None),
            None => return reply(StatusCode::NOT_FOUND, "unknown Host"),
        },
    };
    let route = match admit(&state, &lane, runtime.as_ref()).await {
        Ok(route) => route,
        Err(status) => return reply(status, "lane unavailable"),
    };
    forward(
        &state,
        request,
        route.upstream.expect("active route has upstream"),
        Some(route),
    )
    .await
}

pub(crate) async fn forward(
    state: &State,
    mut request: Request<Incoming>,
    upstream: SocketAddr,
    route: Option<Route>,
) -> Response<Body> {
    if crate::admin::is_proxy_target(state, upstream) {
        return reply(StatusCode::BAD_GATEWAY, "upstream resolves to the proxy");
    }
    let websocket = route.is_some()
        && request.method() == Method::GET
        && request
            .headers()
            .get(header::UPGRADE)
            .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"websocket"))
        && has_connection_token(request.headers(), "upgrade");
    if request.method() == Method::CONNECT
        || (request.headers().contains_key(header::UPGRADE) && !websocket)
    {
        return reply(StatusCode::BAD_REQUEST, "unsupported upgrade");
    }
    let client_upgrade = websocket.then(|| hyper::upgrade::on(&mut request));
    let Some(path) = request
        .uri()
        .path_and_query()
        .filter(|path| path.path().starts_with('/'))
    else {
        return reply(StatusCode::BAD_REQUEST, "missing request path");
    };
    let Ok(uri) = format!("http://{upstream}{}", path.as_str()).parse() else {
        return reply(StatusCode::BAD_REQUEST, "invalid request path");
    };
    *request.uri_mut() = uri;
    strip_hop_headers(request.headers_mut());
    if websocket {
        request.headers_mut().insert(
            header::CONNECTION,
            header::HeaderValue::from_static("upgrade"),
        );
        request.headers_mut().insert(
            header::UPGRADE,
            header::HeaderValue::from_static("websocket"),
        );
        request
            .headers_mut()
            .remove(header::SEC_WEBSOCKET_EXTENSIONS);
    }
    let request = request.map(|body| body.map_err(BoxError::from).boxed_unsync());
    let mut response = match state.client.request(request).await {
        Ok(response) => response,
        Err(error) => {
            log_io("upstream HTTP", &error);
            return reply(StatusCode::BAD_GATEWAY, "upstream unavailable");
        }
    };
    if response.status() == StatusCode::SWITCHING_PROTOCOLS {
        let (Some(client), Some(route)) = (client_upgrade, route) else {
            return reply(StatusCode::BAD_GATEWAY, "unexpected upstream upgrade");
        };
        if response
            .headers()
            .contains_key(header::SEC_WEBSOCKET_EXTENSIONS)
            || !response
                .headers()
                .get(header::UPGRADE)
                .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"websocket"))
            || !has_connection_token(response.headers(), "upgrade")
        {
            return reply(
                StatusCode::BAD_GATEWAY,
                "invalid upstream WebSocket upgrade",
            );
        }
        let server = hyper::upgrade::on(&mut response);
        strip_hop_headers(response.headers_mut());
        response.headers_mut().insert(
            header::CONNECTION,
            header::HeaderValue::from_static("upgrade"),
        );
        response.headers_mut().insert(
            header::UPGRADE,
            header::HeaderValue::from_static("websocket"),
        );
        tokio::spawn(ws::relay(client, server, route, state.shutdown.clone()));
        return response.map(|_| crate::full(""));
    }
    strip_hop_headers(response.headers_mut());
    let sse = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"));
    if let Some(route) = route.filter(|_| sse) {
        response.headers_mut().remove(header::CONTENT_LENGTH);
        let shutdown = state.shutdown.clone();
        return response.map(|body| {
            let retired = async move { tokio::select! { _ = route.retired() => (), _ = shutdown.cancelled() => () } };
            StreamBody::new(stream::unfold((body, Box::pin(retired)), |(mut body, mut retired)| async move {
                tokio::select! {
                    biased;
                    _ = &mut retired => None,
                    frame = body.frame() => frame.map(|frame| (frame.map_err(|error| { log_io("upstream SSE", &error); BoxError::from(error) }), (body, retired))),
                }
            })).boxed_unsync()
        });
    }
    response.map(|body| {
        body.map_err(|error| {
            log_io("upstream response", &error);
            BoxError::from(error)
        })
        .boxed_unsync()
    })
}

fn has_connection_token(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|value| value.trim().eq_ignore_ascii_case(token))
}

fn strip_hop_headers(headers: &mut HeaderMap) {
    let nominated: Vec<_> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| name.trim().parse::<header::HeaderName>().ok())
        .collect();
    for name in nominated {
        if name != header::HOST {
            headers.remove(name);
        }
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
}
