# Raven Proxy

`raven-proxy` owns canonical loopback ingress (`127.0.0.1:18792`), a private
admin listener (`127.0.0.1:18796`), and the OAuth callback listener
(`127.0.0.1:18860`). Set `RAVEN_PROXY_ADMIN_TOKEN` before starting it. Share
`RAVEN_PROXY_PORT` and `RAVEN_PROXY_ADMIN` with `raven-ctl` when configuring the
pair; set `RAVEN_PROXY_PORT=18792` explicitly for controllers using another default.
The proxy starts with no routes. Send the bearer token on every admin request.

## Admin API

| Request | Contract |
| --- | --- |
| `GET /health` | Returns `{ "ok": true, "status": "ok" }`. |
| `GET /routes` | Returns lane records keyed by lane ID, without secrets. |
| `PUT /routes/lane/{lane_id}` | Sets `state` (`active`, `cutover-hold`, `sleeping`, `unavailable`) and optional `upstream` (`"127.0.0.1:12345"`). Omit `upstream` to keep the last configured address. For `raven-ctl`, `hold: true` means `cutover-hold` and `hold: false` means `active`. |
| `DELETE /routes/lane/{lane_id}` | Removes ingress, releases the dedicated listener, and retires its streams. |
| `POST /routes/lane/{lane_id}/disconnect-streams` | After flipping to a new upstream, retires older stream generations: WebSocket `1012`, SSE end of body. Streams already connected to the new upstream stay open. |
| `PUT /oauth/routes` | Upserts `{ "slot": "prod-blue", "lane": "prod", "secret": "<shared secret>", "callback_addr": "127.0.0.1:12346" }`. `lane` is optional; when present, it must match the signed payload. |

Send `dedicated_port: 0` on a lane update to allocate a loopback listener, a
nonzero port to request a particular listener, or `null` to unbind it. The
response includes the assigned port. A failed bind leaves the old route intact.
Canonical ingress maps `localhost` and loopback IPs to `prod`; a `<lane>.localhost`
Host selects that lane. Upstreams receive the original `Host` and `Origin`.

`--cutover-hold-ms` accepts 1000 to 5000. `--queue-capacity` bounds the total
number of waiting requests. The proxy streams request bodies after admission and
does not retry requests already sent upstream. A sleeping lane sends a coalesced
`POST /v1/lanes/{lane_id}/wake` to `--wake-addr` (default `127.0.0.1:18795`).
Use `RAVEN_CTL_TOKEN` or `--wake-token-file` to authenticate that call. Clients
receive HTTP 503 if admission times out or the queue is full.

## OAuth Callback

Register each slot's private callback listener with its `RAVEN_SLOT_ID` and
`RAVEN_OAUTH_STATE_SECRET` before starting authorization. Use a high-entropy secret.
The Python signer produces `<slot>.<nonce>.<hmac>`: `nonce` is unpadded base64url
for UTF-8 JSON with `state`, `lane`, and Unix-seconds `iat`; `hmac` is lowercase
hex HMAC-SHA256 over `<slot>.<nonce>`. The proxy verifies the tag and a 300-second
TTL, then relays the original callback query to the registered slot independently
of the current lane target. The originating slot consumes SDK state once.
