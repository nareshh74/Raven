//! Wire-level checks against real loopback HTTP and WebSocket listeners.

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use futures_util::{SinkExt, StreamExt};
use hmac::{Hmac, Mac};
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::{TokioExecutor, TokioIo};
use raven_proxy::{Config, Proxy};
use serde_json::{json, Value};
use sha2::Sha256;
use std::convert::Infallible;
use std::future::Future;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};
use tokio_tungstenite::tungstenite::{
    handshake::server::create_response, protocol::frame::coding::CloseCode, protocol::Role, Message,
};
use tokio_tungstenite::{client_async, WebSocketStream};

type TestClient = Client<HttpConnector, Full<Bytes>>;
const TOKEN: &str = "test-bearer";
const DEADLINE: Duration = Duration::from_secs(8);

async fn slot<B, F, Fut>(handler: F) -> (SocketAddr, JoinHandle<()>)
where
    F: Fn(Request<Incoming>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = Result<Response<B>, Infallible>> + Send + 'static,
    B: Body<Data = Bytes> + Send + 'static,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let handler = handler.clone();
            tokio::spawn(async move {
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service_fn(handler))
                    .with_upgrades()
                    .await;
            });
        }
    });
    (address, task)
}

async fn echo_slot(name: &'static str) -> (SocketAddr, JoinHandle<()>) {
    slot(move |request: Request<Incoming>| async move {
        let body = request.into_body().collect().await.unwrap().to_bytes();
        Ok(Response::new(Full::new(Bytes::from(format!(
            "{name}{}",
            String::from_utf8_lossy(&body)
        )))))
    })
    .await
}

fn client() -> TestClient {
    Client::builder(TokioExecutor::new()).build_http()
}

fn config() -> Config {
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    Config::new(bind, bind, bind, TOKEN.into())
}

async fn call(
    client: &TestClient,
    address: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: String,
) -> Response<Incoming> {
    let mut request = Request::builder()
        .method(method)
        .uri(format!("http://{address}{path}"));
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    timeout(
        DEADLINE,
        client.request(request.body(Full::new(body.into())).unwrap()),
    )
    .await
    .unwrap()
    .unwrap()
}

async fn admin(
    client: &TestClient,
    proxy: &Proxy,
    method: &str,
    path: &str,
    body: Value,
) -> Response<Incoming> {
    call(
        client,
        proxy.admin_addr,
        method,
        path,
        &[("authorization", &format!("Bearer {TOKEN}"))],
        body.to_string(),
    )
    .await
}

async fn put(client: &TestClient, proxy: &Proxy, lane: &str, body: Value) -> Response<Incoming> {
    let response = admin(client, proxy, "PUT", &format!("/routes/lane/{lane}"), body).await;
    assert_eq!(response.status(), StatusCode::OK);
    response
}

async fn text(response: Response<Incoming>) -> String {
    let data = timeout(DEADLINE, response.into_body().collect())
        .await
        .unwrap()
        .unwrap()
        .to_bytes();
    String::from_utf8(data.to_vec()).unwrap()
}

#[tokio::test]
async fn preserves_inbound_host_and_routes_localhost_names() {
    let (blue, _) = slot(|request: Request<Incoming>| async move {
        let host = request.headers()["host"].to_str().unwrap();
        let allowed = request.headers()["origin"].to_str().unwrap() == format!("http://{host}");
        Ok(Response::builder()
            .status(if allowed { 200 } else { 403 })
            .body(Full::new(Bytes::from(format!("blue:{host}"))))
            .unwrap())
    })
    .await;
    let (green, _) = echo_slot("green").await;
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active", "upstream":green}),
    )
    .await;
    put(
        &client,
        &proxy,
        "review",
        json!({"state":"active", "upstream":blue}),
    )
    .await;
    let host = format!("ReView.LocalHost:{}", proxy.ingress_addr.port());
    let response = call(
        &client,
        proxy.ingress_addr,
        "GET",
        "/",
        &[
            ("host", &host),
            ("origin", &format!("http://{host}")),
            ("connection", "host"),
        ],
        String::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(text(response).await, format!("blue:{host}"));
    assert_eq!(
        text(call(&client, proxy.ingress_addr, "GET", "/", &[], String::new()).await).await,
        "green"
    );
    assert_eq!(
        call(
            &client,
            proxy.ingress_addr,
            "GET",
            "/",
            &[("host", "unknown.localhost")],
            String::new()
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn atomic_cutover_buffers_concurrent_requests_without_refusals() {
    let (blue, blue_task) = echo_slot("blue:").await;
    let (green, _) = echo_slot("green:").await;
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    put(
        &client,
        &proxy,
        "prod",
        json!({"hold":false,"upstream":blue}),
    )
    .await;
    assert_eq!(
        text(call(&client, proxy.ingress_addr, "GET", "/", &[], String::new()).await).await,
        "blue:"
    );
    put(&client, &proxy, "prod", json!({"hold":true})).await;
    blue_task.abort();
    let address = proxy.ingress_addr;
    let requests: Vec<_> = (0..16)
        .map(|index| {
            let client = client.clone();
            tokio::spawn(async move {
                let response =
                    call(&client, address, "POST", "/submit", &[], index.to_string()).await;
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(text(response).await, format!("green:{index}"));
            })
        })
        .collect();
    sleep(Duration::from_millis(100)).await;
    assert!(requests.iter().all(|request| !request.is_finished()));
    assert_eq!(
        admin(
            &client,
            &proxy,
            "POST",
            "/routes/lane/prod/disconnect-streams",
            json!({})
        )
        .await
        .status(),
        StatusCode::CONFLICT
    );
    put(
        &client,
        &proxy,
        "prod",
        json!({"upstream":green,"hold":false}),
    )
    .await;
    for request in requests {
        request.await.unwrap();
    }
}

#[tokio::test]
async fn cutover_queue_rejects_overflow_and_times_out() {
    let mut settings = config();
    settings.queue_capacity = 1;
    settings.cutover_hold = Duration::from_secs(1);
    let proxy = Proxy::bind(settings).await.unwrap();
    let client = client();
    put(&client, &proxy, "prod", json!({"state":"cutover-hold"})).await;
    let requests = vec![
        call(&client, proxy.ingress_addr, "GET", "/", &[], String::new()),
        call(&client, proxy.ingress_addr, "GET", "/", &[], String::new()),
    ];
    let mut requests = futures_util::stream::FuturesUnordered::from_iter(requests);
    assert_eq!(
        timeout(Duration::from_millis(750), requests.next())
            .await
            .unwrap()
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(timeout(Duration::from_millis(50), requests.next())
        .await
        .is_err());
    assert_eq!(
        timeout(DEADLINE, requests.next())
            .await
            .unwrap()
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn sleeping_requests_share_one_authenticated_wake_and_replay_body() {
    let wakes = Arc::new(AtomicUsize::new(0));
    let (sent, mut notified) = tokio::sync::mpsc::unbounded_channel();
    let (control, _) = slot({
        let wakes = wakes.clone();
        move |request: Request<Incoming>| {
            let (wakes, sent) = (wakes.clone(), sent.clone());
            async move {
                assert_eq!(request.method(), "POST");
                assert_eq!(request.uri().path(), "/v1/lanes/demo/wake");
                assert_eq!(request.headers()["authorization"], "Bearer control-token");
                wakes.fetch_add(1, Ordering::SeqCst);
                sent.send(()).unwrap();
                Ok(Response::new(Full::new(Bytes::new())))
            }
        }
    })
    .await;
    let mut settings = config();
    settings.wake_addr = control;
    settings.wake_token = Some("control-token".into());
    let proxy = Proxy::bind(settings).await.unwrap();
    let client = client();
    let (upstream, _) = echo_slot("up:").await;
    put(&client, &proxy, "demo", json!({"state":"sleeping"})).await;
    let address = proxy.ingress_addr;
    let requests: Vec<_> = (0..8)
        .map(|index| {
            let client = client.clone();
            tokio::spawn(async move {
                let response = call(
                    &client,
                    address,
                    "POST",
                    "/wake-with-body",
                    &[("host", "demo.localhost")],
                    index.to_string(),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(text(response).await, format!("up:{index}"));
            })
        })
        .collect();
    assert_eq!(timeout(DEADLINE, notified.recv()).await.unwrap(), Some(()));
    assert!(timeout(Duration::from_millis(75), notified.recv())
        .await
        .is_err());
    put(
        &client,
        &proxy,
        "demo",
        json!({"state":"active", "upstream":upstream}),
    )
    .await;
    for request in requests {
        request.await.unwrap();
    }
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn sleeping_request_expires_when_injected_wake_does_not_promote() {
    let mut settings = config();
    settings.wake_budget = Duration::from_millis(100);
    let wake_count = Arc::new(AtomicUsize::new(0));
    settings.wake_hook = Some(Arc::new({
        let wake_count = wake_count.clone();
        move |lane| {
            assert_eq!(lane, "prod");
            wake_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(std::future::pending())
        }
    }));
    let proxy = Proxy::bind(settings).await.unwrap();
    let client = client();
    put(&client, &proxy, "prod", json!({"state":"sleeping"})).await;
    assert_eq!(
        call(
            &client,
            proxy.ingress_addr,
            "POST",
            "/",
            &[],
            "payload".into()
        )
        .await
        .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(wake_count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn admin_auth_and_dedicated_listener_lifecycle() {
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    let (upstream, _) = echo_slot("dedicated").await;
    assert_eq!(
        call(
            &client,
            proxy.admin_addr,
            "GET",
            "/health",
            &[],
            String::new()
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        admin(&client, &proxy, "GET", "/health", Value::Null)
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        admin(
            &client,
            &proxy,
            "PUT",
            "/routes/lane/test",
            json!({"state":"active","upstream":"192.0.2.1:42"})
        )
        .await
        .status(),
        StatusCode::BAD_REQUEST
    );
    let response = put(
        &client,
        &proxy,
        "test",
        json!({"state":"active","upstream":upstream,"dedicated_port":0}),
    )
    .await;
    let record: Value = serde_json::from_str(&text(response).await).unwrap();
    let port = record["dedicated_port"].as_u64().unwrap() as u16;
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    assert_eq!(
        text(call(&client, address, "GET", "/", &[], String::new()).await).await,
        "dedicated"
    );
    let other = call(&client, address, "GET", "/", &[("host", "other.localhost")], String::new()).await;
    assert_eq!(other.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        call(&client, address, "GET", "/", &[("host", "test.localhost")], String::new()).await.status(),
        StatusCode::OK
    );
    let selfish = admin(
        &client,
        &proxy,
        "PUT",
        "/routes/lane/test",
        json!({"state":"active","upstream":format!("127.0.0.1:{port}")}),
    )
    .await;
    assert_eq!(selfish.status(), StatusCode::BAD_REQUEST);
    let conflict = admin(
        &client,
        &proxy,
        "PUT",
        "/routes/lane/test",
        json!({"state":"unavailable", "dedicated_port":proxy.ingress_addr.port()}),
    )
    .await;
    assert_eq!(conflict.status(), StatusCode::CONFLICT);
    let response = admin(&client, &proxy, "GET", "/routes", Value::Null).await;
    assert_eq!(
        serde_json::from_str::<Value>(&text(response).await).unwrap()["test"],
        record
    );
    put(
        &client,
        &proxy,
        "test",
        json!({"state":"active", "dedicated_port":null}),
    )
    .await;
    timeout(DEADLINE, async {
        while TcpStream::connect(address).await.is_ok() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        admin(&client, &proxy, "DELETE", "/routes/lane/test", Value::Null)
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        call(
            &client,
            proxy.ingress_addr,
            "GET",
            "/",
            &[("host", "test.localhost")],
            String::new()
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
}

async fn websocket_slot(name: &'static str) -> SocketAddr {
    slot(move |mut request: Request<Incoming>| async move {
        let host = request.headers()["host"].to_str().unwrap();
        if request.headers()["origin"] != format!("http://{host}") {
            return Ok(Response::builder()
                .status(403)
                .body(Full::new(Bytes::new()))
                .unwrap());
        }
        let mut handshake = Request::new(());
        *handshake.headers_mut() = request.headers().clone();
        let response = create_response(&handshake)
            .unwrap()
            .map(|_| Full::new(Bytes::new()));
        let upgrade = hyper::upgrade::on(&mut request);
        tokio::spawn(async move {
            let io = TokioIo::new(upgrade.await.unwrap());
            let mut stream = WebSocketStream::from_raw_socket(io, Role::Server, None).await;
            while let Some(Ok(message)) = stream.next().await {
                match message {
                    Message::Text(payload) => stream
                        .send(Message::Text(format!("{name}:{payload}").into()))
                        .await
                        .unwrap(),
                    Message::Close(_) => {
                        let _ = stream.flush().await;
                        break;
                    }
                    _ => (),
                }
            }
        });
        Ok(response)
    })
    .await
    .0
}

async fn websocket(address: SocketAddr) -> WebSocketStream<TcpStream> {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let io = TcpStream::connect(address).await.unwrap();
    let host = format!("prod.localhost:{}", address.port());
    let mut request = format!("ws://{host}/ws").into_client_request().unwrap();
    request
        .headers_mut()
        .insert("origin", format!("http://{host}").parse().unwrap());
    timeout(DEADLINE, client_async(request, io))
        .await
        .unwrap()
        .unwrap()
        .0
}

async fn next_message(stream: &mut WebSocketStream<TcpStream>) -> Message {
    timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
}

#[tokio::test]
async fn websocket_receives_1012_and_buffered_upgrade_connects_to_green() {
    let (blue, green) = (websocket_slot("blue").await, websocket_slot("green").await);
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active", "upstream":blue}),
    )
    .await;
    let mut old = websocket(proxy.ingress_addr).await;
    old.send(Message::Text("request".into())).await.unwrap();
    assert_eq!(
        next_message(&mut old).await,
        Message::Text("blue:request".into())
    );
    put(&client, &proxy, "prod", json!({"state":"cutover-hold"})).await;
    let pending = tokio::spawn(websocket(proxy.ingress_addr));
    sleep(Duration::from_millis(100)).await;
    assert!(!pending.is_finished());
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active", "upstream":green}),
    )
    .await;
    let mut new = pending.await.unwrap();
    assert!(timeout(Duration::from_millis(50), old.next())
        .await
        .is_err());
    assert_eq!(
        admin(
            &client,
            &proxy,
            "POST",
            "/routes/lane/prod/disconnect-streams",
            json!({})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    let Message::Close(Some(frame)) = next_message(&mut old).await else {
        panic!("expected close frame");
    };
    assert_eq!(frame.code, CloseCode::Restart);
    assert_eq!(frame.reason, "Service Restart");
    new.send(Message::Text("request".into())).await.unwrap();
    assert_eq!(
        next_message(&mut new).await,
        Message::Text("green:request".into())
    );
}

async fn sse_slot(name: &'static str) -> SocketAddr {
    slot(move |_| async move {
        let stream = futures_util::stream::iter([Ok::<_, Infallible>(Frame::data(
            Bytes::from_static(name.as_bytes()),
        ))])
        .chain(futures_util::stream::pending());
        Ok(Response::builder()
            .header("content-type", "text/event-stream; charset=utf-8")
            .body(StreamBody::new(stream))
            .unwrap())
    })
    .await
    .0
}

#[tokio::test]
async fn sse_ends_cleanly_only_on_retired_slot_after_flip() {
    let (blue, green) = (
        sse_slot("data: blue\n\n").await,
        sse_slot("data: green\n\n").await,
    );
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active", "upstream":blue}),
    )
    .await;
    let mut old = call(
        &client,
        proxy.ingress_addr,
        "GET",
        "/events",
        &[],
        String::new(),
    )
    .await
    .into_body();
    assert_eq!(
        timeout(DEADLINE, old.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap(),
        "data: blue\n\n"
    );
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active", "upstream":green}),
    )
    .await;
    let mut new = call(
        &client,
        proxy.ingress_addr,
        "GET",
        "/events",
        &[],
        String::new(),
    )
    .await
    .into_body();
    assert_eq!(
        timeout(DEADLINE, new.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap(),
        "data: green\n\n"
    );
    assert!(timeout(Duration::from_millis(75), old.frame())
        .await
        .is_err());
    assert_eq!(
        admin(
            &client,
            &proxy,
            "POST",
            "/routes/lane/prod/disconnect-streams",
            json!({})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    assert!(timeout(DEADLINE, old.frame()).await.unwrap().is_none());
    assert!(timeout(Duration::from_millis(75), new.frame())
        .await
        .is_err());
}

fn signed_state(slot: &str, lane: &str, secret: &str, issued: u64) -> String {
    let nonce = URL_SAFE_NO_PAD
        .encode(json!({"state":"test-sdk-state","lane":lane,"iat":issued}).to_string());
    let signed = format!("{slot}.{nonce}");
    let mut hmac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
    hmac.update(signed.as_bytes());
    format!("{signed}.{}", hex::encode(hmac.finalize().into_bytes()))
}

#[tokio::test]
async fn oauth_listener_routes_signed_state_and_rejects_invalid_callbacks() {
    const SECRET: &str = "test-secret-with-at-least-32-bytes";
    let (origin, _) = slot(|request: Request<Incoming>| async move {
        Ok(Response::new(Full::new(Bytes::from(
            request.uri().to_string(),
        ))))
    })
    .await;
    let (unrelated, _) = echo_slot("wrong OAuth slot").await;
    let mut settings = config();
    settings.oauth_addr.set_port(18860);
    let proxy = Proxy::bind(settings).await.unwrap();
    let client = client();
    put(
        &client,
        &proxy,
        "prod",
        json!({"state":"active","upstream":unrelated}),
    )
    .await;
    assert_eq!(
        admin(
            &client,
            &proxy,
            "PUT",
            "/oauth/routes",
            json!({"slot":"blue","lane":"prod","secret":SECRET,"callback_addr":origin})
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let token = signed_state("blue", "prod", SECRET, now);
    let callback = format!("/oauth/callback?code=something%2Bencoded&state={token}");
    let response = call(
        &client,
        proxy.oauth_addr,
        "GET",
        &callback,
        &[],
        String::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["cache-control"], "no-store");
    assert_eq!(text(response).await, callback);
    let replay = call(&client, proxy.oauth_addr, "GET", &callback, &[], String::new()).await;
    assert_eq!(replay.status(), StatusCode::CONFLICT);
    let tampered = signed_state("blue", "prod", "different-signing-key", now);
    let expired = signed_state("blue", "prod", SECRET, now - 301);
    let unknown = signed_state("green", "prod", SECRET, now);
    let wrong_lane = signed_state("blue", "review", SECRET, now);
    for invalid in [tampered, expired, unknown, wrong_lane] {
        assert_eq!(
            call(
                &client,
                proxy.oauth_addr,
                "GET",
                &format!("/oauth/callback?state={invalid}"),
                &[],
                String::new()
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );
    }
    for query in [
        "state=malformed".to_owned(),
        format!("state={token}&state={token}"),
    ] {
        assert_eq!(
            call(
                &client,
                proxy.oauth_addr,
                "GET",
                &format!("/oauth/callback?{query}"),
                &[],
                String::new()
            )
            .await
            .status(),
            StatusCode::BAD_REQUEST
        );
    }
}

#[tokio::test]
async fn inherited_upstream_cannot_target_another_lanes_dedicated_port() {
    let proxy = Proxy::bind(config()).await.unwrap();
    let client = client();
    let probe = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let (up, _) = echo_slot("x").await;
    put(&client, &proxy, "b", json!({"state":"active","upstream":up})).await;
    // Lane A saves an upstream that is not (yet) a proxy listener.
    let target = format!("127.0.0.1:{port}");
    put(&client, &proxy, "a", json!({"state":"unavailable","upstream":target})).await;
    // Lane B binds that port: rejected, since lane A's upstream targets it.
    let bind = admin(&client, &proxy, "PUT", "/routes/lane/b", json!({"state":"active","dedicated_port":port})).await;
    assert_eq!(bind.status(), StatusCode::BAD_REQUEST);
    // Reverse order: B owns the port first, then A inherits an upstream pointing at it.
    let (up2, _) = echo_slot("y").await;
    put(&client, &proxy, "a", json!({"state":"active","upstream":up2})).await;
    put(&client, &proxy, "b", json!({"state":"active","dedicated_port":port})).await;
    put(&client, &proxy, "c", json!({"state":"unavailable","upstream":up2})).await;
    let loop_put = admin(&client, &proxy, "PUT", "/routes/lane/d", json!({"state":"active","upstream":target})).await;
    assert_eq!(loop_put.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn failed_wake_releases_coalescing_after_backoff_and_retries() {
    let mut settings = config();
    settings.wake_budget = Duration::from_millis(1200);
    let wake_count = Arc::new(AtomicUsize::new(0));
    settings.wake_hook = Some(Arc::new({
        let wake_count = wake_count.clone();
        move |_| {
            wake_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { false })
        }
    }));
    let proxy = Proxy::bind(settings).await.unwrap();
    let client = client();
    put(&client, &proxy, "prod", json!({"state":"sleeping"})).await;
    let first = call(&client, proxy.ingress_addr, "POST", "/", &[], "x".into()).await;
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(wake_count.load(Ordering::SeqCst), 1);
    // ~500ms backoff has elapsed (request waited the 1.2s budget): next request retries.
    let second = call(&client, proxy.ingress_addr, "POST", "/", &[], "x".into()).await;
    assert_eq!(second.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(wake_count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn oauth_claims_are_per_proxy_instance() {
    const SECRET: &str = "test-secret-with-at-least-32-bytes";
    let (origin, _) = echo_slot("o").await;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let token = signed_state("blue", "prod", SECRET, now);
    let callback = format!("/oauth/callback?state={token}");
    let client = client();
    let mut statuses = Vec::new();
    for _ in 0..2 {
        let proxy = Proxy::bind(config()).await.unwrap();
        let route = admin(&client, &proxy, "PUT", "/oauth/routes", json!({"slot":"blue","lane":"prod","secret":SECRET,"callback_addr":origin})).await;
        assert_eq!(route.status(), StatusCode::NO_CONTENT);
        for _ in 0..2 {
            let r = call(&client, proxy.oauth_addr, "GET", &callback, &[], String::new()).await;
            statuses.push(r.status());
        }
    }
    assert_eq!(statuses, [StatusCode::OK, StatusCode::CONFLICT, StatusCode::OK, StatusCode::CONFLICT]);
}
