# Runbook: requests are answered 401 or 403

**Severity**: P1 if customers see it; P2 otherwise.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

(The file keeps the name it has always had. The embedded server does not have
tokens that expire: it compares with the lists in its configuration.)

`AuthConfig` has two lists, `bearer_tokens` (`Authorization: Bearer ...`) and
`api_keys` (`X-API-Key: ...`). A request that brings none of them is a **401**. No
JWT is read, no key is fetched and nothing runs out by itself: if a token stopped
working, the list changed or the client did. If your identity provider has tokens
that expire, whoever checks them is the proxy in front, and the 401 is its own.

## 1. Symptoms

* `401 Unauthorized` on routes that worked. `/health` still answers: it is exempt.
* `403 Forbidden` is something else: a WebSocket from an origin that is not in the
  CORS list. The body says which.
* The audit log (`AuditLog`) has `AuthFailure` entries.
* `ai_server_requests_by_status{status="4xx"}` goes up.

## 2. Likely causes

A deployment with another list; a token with a line break or a space at the end; a
header that a proxy removed; the wrong header (an API key sent as `Bearer`).

## 3. Diagnose

Do not paste a customer's token anywhere that keeps it.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' http://<host>:<port>/health

# From a file, so it is not in the history nor in the list of processes.
printf 'header = "Authorization: Bearer %s"\n' "$(cat token.txt)" \
  | curl -sS -K - -o /dev/null -w '%{http_code}\n' http://<host>:<port>/config

# The same against the server itself, without the proxy in front.
```

If it is 200 without the proxy, the proxy is what refuses it.

## 4. Mitigate

* Put the old token back in the list beside the new one. The list is read when the
  server starts: restart it.
* If the proxy removes the header, let it through.

## 5. Resolve

* Change a token with an overlap: add the new one, move the clients, and take the
  old one out last.
* Alert on a sudden step of the 4xx, and not on there being any.

## 6. Postmortem

Who was refused and for how long, which change did it, and how it was noticed.
