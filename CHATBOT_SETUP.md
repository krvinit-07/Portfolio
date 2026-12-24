# Portfolio RAG Chatbot — Setup & Security Checklist

This portfolio uses a **zero-dependency Hybrid RAG chatbot** hosted via a Vercel Serverless Function (`/api/chat`).

## 1. Architecture
- `index.html` + `app.js` — Portfolio UI + externalized, XSS-safe floating chat drawer (`Ask about Vinit`) with strict `Content-Security-Policy: script-src 'self'` (no `'unsafe-inline'`).
  - Uses `/api/chat` on Vercel (`portfolio-ho3l.vercel.app`) and localhost.
  - Uses `https://portfolio-ho3l.vercel.app/api/chat` when viewed on GitHub Pages (`krvinit-07.github.io`), protected by a strict CORS allowlist.
- `data/knowledge.json` — Public, context-prefixed portfolio & GitHub project chunks.
- `data/embeddings.json` — Optional precomputed normalized `gemini-embedding-001` vectors (`768` dims).
- `lib/rag.js` — Hybrid retrieval (BM25 + synonym expansion + cosine similarity via RRF), XML delimiter escaping, prompt-injection detector, verified URL allowlist sanitizer, and secret scrubber.
- `api/chat.js` — Hardened Vercel serverless endpoint with optional Upstash Redis global rate limiting, global hourly circuit breaker, single-turn response cache, and SHA-256 salted IP hashing.
- `scripts/build-embeddings.mjs` — Offline indexing script.
- `scripts/eval-rag.mjs` — Retrieval accuracy & live LLM verification suite.

## 2. Enable Live Replies on Vercel (5 minutes)
1. Create a Gemini API key in Google AI Studio.
2. Push this repo to `main` so Vercel deploys `/api/chat`, `app.js`, and `vercel.json`.
3. In **Vercel → Project Settings → Environment Variables**, add:
   - `GEMINI_API_KEY` = your real key *(keep secret, NEVER commit to Git)*
   - *(Optional)* `GEMINI_MODEL` = `gemini-flash-latest`
   - *(Optional)* `ALLOWED_ORIGINS` = `https://portfolio-ho3l.vercel.app,https://krvinit-07.github.io`
   - *(Recommended for global rate limiting across cold starts)* `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`
4. Redeploy on Vercel.

## 3. Generate Dense Vector Embeddings (Full Hybrid RAG)
The chatbot works immediately with BM25 + synonym expansion. To enable **dense cosine similarity + BM25 Hybrid RRF**, run locally once (and whenever you edit `data/knowledge.json`):

```powershell
$env:GEMINI_API_KEY="your-key-here"
npm.cmd run build:embeddings
```

Commit and push `data/embeddings.json` (contains public numeric vectors only — **no API key**).

## 4. Verify Security & Answer Accuracy
```powershell
npm.cmd test       # Unit, CSP, XSS, CORS, cache, rate-limit, link-sanitization & mock Gemini tests
npm.cmd run eval   # 18-query Recall@1/Recall@3/MRR + 5 injection probes (+ live Gemini checks when GEMINI_API_KEY is set)
```

## 5. Defense-in-Depth Security Summary
- **Strict CSP (`script-src 'self'`):** Frontend JS moved to `app.js`; enforced in both `vercel.json` HTTP headers and `index.html` `<meta>` tag (for GitHub Pages too).
- **HTTP Hardening:** `HSTS`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `frame-ancestors 'none'`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, `Cache-Control: no-store` on `/api/*`.
- **Zero exposed secrets:** API key only in server env vars, sent via `x-goog-api-key` header (never query string).
- **Rate limiting + cost cap:** Optional Upstash Redis global limiter; bounded in-memory fallback (`10/min`, `60/hr` per salted SHA-256 hashed IP) + `250/hr` global circuit breaker + 10-minute duplicate single-turn cache + `maxOutputTokens: 450`.
- **Prompt injection & output safety:** XML delimiter escaping, deterministic pre-LLM injection blocker, Gemini safety thresholds, secret-pattern scrubber (Google/GitHub/OpenAI/Bearer/JWT), and verified URL allowlist stripping any hallucinated/phishing link.
- **XSS-safe UI:** Zero `innerHTML` on user/model output; strict URL protocol check (`https:`, `http:`, `mailto:`); `rel="noopener noreferrer"` on all external links.
- **Contact form hardening:** Added invisible `_honey` honeypot field on FormSubmit. *(Optional: also flip `_captcha` from `"false"` to `"true"` in `index.html` for extra spam protection.)*
