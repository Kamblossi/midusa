# Midusa Production VPS Deployment Guide (Docker + Caddy + Cloudflare)

All credentials shown below are placeholders. Never commit real server IPs, API keys, passwords, or private bcrypt hashes into the repository.

---

## 1. Host Directory Layout

On your VPS (e.g., `/opt/midusa`), keep persistent workspaces and read-only standards corpora outside the container image:

```bash
sudo mkdir -p /opt/midusa/workspaces /opt/midusa/docs
```

Place your Eurocode corpus PDFs (`Eurocodes/`), `IFC4X3_ADD2.exp`, and `uniclass-all-2026-10/` inside `/opt/midusa/docs/`.

---

## 2. Build & Run Docker Container

Build from the repository root (`.dockerignore` automatically excludes `.venv`, `.git`, `.env`, `workspaces`, `*.key`, `docs/Eurocodes`, and `docs/IFC4.3.2.0`):

```bash
docker build -t midusa:latest .
```

Run bound strictly to localhost (`127.0.0.1:8765`) behind your reverse proxy, with persistent workspaces and read-only `docs`:

```bash
docker run -d \
  --name midusa-workbench \
  --restart unless-stopped \
  -p 127.0.0.1:8765:8765 \
  -v /opt/midusa/workspaces:/app/workspaces \
  -v /opt/midusa/docs:/app/docs:ro \
  midusa:latest
```

Verify container health locally:

```bash
curl -s http://127.0.0.1:8765/api/codes/corpus-status
```

---

## 3. Caddy Reverse Proxy (`/etc/caddy/Caddyfile`)

Generate a bcrypt hash on the server first (`caddy hash-password`), and replace the placeholder hash and domain below:

```caddyfile
cad.example.com {
    basic_auth * {
        engineer $2a$14$REPLACE_WITH_CADDY_HASH_PASSWORD_OUTPUT
    }

    reverse_proxy 127.0.0.1:8765 {
        transport http {
            read_timeout 300s
            write_timeout 300s
        }
    }
}
```

> [!NOTE]
> `read_timeout 300s` and `write_timeout 300s` prevent premature `504 Gateway Timeout` responses during multi-attempt LLM structural synthesis, OpenSeesPy 3D solving, and Eurocode corpus indexing.

Reload Caddy:

```bash
sudo systemctl reload caddy
```

---

## 4. Cloudflare DNS & TLS (`Full (strict)`)

1. Point your DNS `A` record (`cad.example.com`) to the VPS IPv4 address with **Proxied** enabled.
2. In **SSL/TLS -> Overview**, set encryption mode to **Full (strict)**.
3. Caddy automatically provisions Let's Encrypt certificates or can present a Cloudflare Origin Certificate for TLS between Cloudflare and your VPS.

---

## 5. BYOK Key Hygiene

- **Browser Session Only:** Enter your LLM API key (`OpenAI`, `Qwen`, `Gemini`, or `OpenAI-Compatible`) in the **LLM & Eurocodes** popover (`#llm-api-key`). Keys stay strictly in browser session memory and are sent transiently in HTTPS `POST` bodies.
- **Zero Persistence:** The server does not write user BYOK keys to `design_basis.json`, workspace artifacts, server logs, or environment files.
- **Strict Failure Mode (`allow_fallback=False`):** Open-ended synthesis (`POST /api/design/synthesize-and-run`) returns structured HTTP `422` JSON (`fallback_used: false`) on missing credentials or critic gate failures rather than silently substituting an unrelated structure.
