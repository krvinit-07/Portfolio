import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
  DEFAULT_EMBEDDING_DIMS,
  DEFAULT_EMBEDDING_MODEL,
  INJECTION_REFUSAL_MESSAGE,
  buildAllowedUrlSet,
  buildBm25Index,
  buildGeminiRequest,
  cleanTruncatedOutput,
  detectHistoryInjection,
  detectPromptInjection,
  extractSources,
  normalizeVector,
  retrieveChunks,
  sanitizeOutputLinks,
  scrubSecrets,
  validateChatPayload
} from "../lib/rag.js";

// ---------- configuration ----------
const MAX_BODY_BYTES = 16 * 1024;
const UPSTREAM_TIMEOUT_MS = 10_000;
const RATE_WINDOW_SHORT_MS = 60 * 1000;
const RATE_LIMIT_SHORT = 10;
const RATE_WINDOW_LONG_MS = 60 * 60 * 1000;
const RATE_LIMIT_LONG = 60;
const GLOBAL_LIMIT_HOUR = 250; // Circuit breaker against distributed bot floods.
const MAX_TRACKED_IPS = 2000;
const CACHE_TTL_MS = 10 * 60 * 1000;
const CACHE_MAX_ENTRIES = 100;

// Ephemeral per-process salt so raw IP addresses are never stored in memory.
const IP_HASH_SALT = crypto.randomBytes(16).toString("hex");

const DEFAULT_ALLOWED_ORIGINS = [
  "https://kr-vinit.vercel.app",
  "https://krvinit-07.github.io"
];

function getAllowedOrigins() {
  const fromEnv = (process.env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return new Set([...DEFAULT_ALLOWED_ORIGINS, ...fromEnv]);
}

function isOriginAllowed(origin, req) {
  if (!origin) return true;
  if (getAllowedOrigins().has(origin)) return true;

  const isProd =
    process.env.VERCEL_ENV === "production" || process.env.NODE_ENV === "production";

  // Allow exact same-origin requests on any domain assigned to this Vercel deployment.
  // Restrict to https:// in production.
  const host = String(req?.headers?.host || "").toLowerCase();
  if (host) {
    const originLower = origin.toLowerCase();
    if (originLower === `https://${host}`) return true;
    if (!isProd && originLower === `http://${host}`) return true;
  }

  if (!isProd) {
    return /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
  }
  return false;
}

// ---------- lazy-loaded knowledge base ----------
let cachedKb = null;

function loadKnowledgeBase() {
  if (cachedKb) return cachedKb;

  const knowledgePath = path.join(process.cwd(), "data", "knowledge.json");
  const raw = JSON.parse(fs.readFileSync(knowledgePath, "utf8"));
  const chunks = Array.isArray(raw.chunks) ? raw.chunks : [];
  const bm25Index = buildBm25Index(chunks);
  const allowedUrls = buildAllowedUrlSet(chunks);

  let embeddingsStore = null;
  const embPath = path.join(process.cwd(), "data", "embeddings.json");
  if (fs.existsSync(embPath)) {
    try {
      embeddingsStore = JSON.parse(fs.readFileSync(embPath, "utf8"));
    } catch {
      embeddingsStore = null;
    }
  }

  cachedKb = { chunks, bm25Index, embeddingsStore, allowedUrls };
  return cachedKb;
}

// ---------- rate limiting (Upstash Redis if configured, else bounded in-memory) ----------
const rateBuckets = new Map();
let globalTimestamps = [];

function getRedisConfig() {
  const url = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL;
  const token = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN;
  if (!url || !token) return null;
  return { url, token };
}

function getHashedClientKey(req) {
  // Prefer platform-set headers before generic x-forwarded-for.
  const candidate =
    req.headers["x-vercel-forwarded-for"] ||
    req.headers["x-real-ip"] ||
    req.headers["x-forwarded-for"] ||
    req.socket?.remoteAddress ||
    "unknown";

  const rawIp = Array.isArray(candidate)
    ? String(candidate[0])
    : String(candidate).split(",")[0].trim();

  // Derive a domain-separated HMAC subkey from the Redis token when Upstash is enabled
  // so the raw credential isn't reused across purposes, while staying consistent across containers.
  const redisCfg = getRedisConfig();
  const salt = redisCfg
    ? crypto.createHmac("sha256", redisCfg.token).update("portfolio-rag-ip-hash-v1").digest()
    : IP_HASH_SALT;
  return crypto.createHmac("sha256", salt).update(rawIp).digest("hex").slice(0, 24);
}

async function checkUpstashRateLimit(clientKey) {
  const redisCfg = getRedisConfig();
  if (!redisCfg) return null;
  const { url, token } = redisCfg;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2500);
  try {
    const minKey = `rl:m:${clientKey}`;
    const hrKey = `rl:h:${clientKey}`;
    const globalKey = "rl:g:h";

    const res = await fetch(`${url.replace(/\/+$/, "")}/pipeline`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify([
        ["INCR", minKey],
        ["EXPIRE", minKey, 60, "NX"],
        ["INCR", hrKey],
        ["EXPIRE", hrKey, 3600, "NX"],
        ["INCR", globalKey],
        ["EXPIRE", globalKey, 3600, "NX"]
      ]),
      signal: controller.signal
    });
    if (!res.ok) return null;
    const data = await res.json();
    const minCount = Number(data?.[0]?.result || 0);
    const hrCount = Number(data?.[2]?.result || 0);
    const globalCount = Number(data?.[4]?.result || 0);

    if (minCount > RATE_LIMIT_SHORT) return { allowed: false, retryAfter: 60 };
    if (hrCount > RATE_LIMIT_LONG) return { allowed: false, retryAfter: 300 };
    if (globalCount > GLOBAL_LIMIT_HOUR) return { allowed: false, retryAfter: 600 };
    return { allowed: true, retryAfter: 0 };
  } catch {
    return null; // Fall back to local limiter if Redis is temporarily unreachable.
  } finally {
    clearTimeout(timer);
  }
}

async function checkRateLimit(clientKey) {
  const redisResult = await checkUpstashRateLimit(clientKey);
  if (redisResult) return redisResult;

  const now = Date.now();
  globalTimestamps = globalTimestamps.filter((t) => now - t < RATE_WINDOW_LONG_MS);
  if (globalTimestamps.length >= GLOBAL_LIMIT_HOUR) {
    return { allowed: false, retryAfter: 300 };
  }

  if (rateBuckets.size > MAX_TRACKED_IPS) {
    for (const [k, timestamps] of rateBuckets.entries()) {
      const kept = timestamps.filter((t) => now - t < RATE_WINDOW_LONG_MS);
      if (kept.length === 0) rateBuckets.delete(k);
      else rateBuckets.set(k, kept);
    }
    if (rateBuckets.size > MAX_TRACKED_IPS) {
      const oldestKey = rateBuckets.keys().next().value;
      if (oldestKey !== undefined) rateBuckets.delete(oldestKey);
    }
  }

  const timestamps = (rateBuckets.get(clientKey) || []).filter(
    (t) => now - t < RATE_WINDOW_LONG_MS
  );
  const recentShort = timestamps.filter((t) => now - t < RATE_WINDOW_SHORT_MS);

  if (recentShort.length >= RATE_LIMIT_SHORT) {
    const retryAfter = Math.ceil((RATE_WINDOW_SHORT_MS - (now - recentShort[0])) / 1000);
    return { allowed: false, retryAfter: Math.max(1, retryAfter) };
  }
  if (timestamps.length >= RATE_LIMIT_LONG) {
    const retryAfter = Math.ceil((RATE_WINDOW_LONG_MS - (now - timestamps[0])) / 1000);
    return { allowed: false, retryAfter: Math.max(1, retryAfter) };
  }

  timestamps.push(now);
  globalTimestamps.push(now);
  rateBuckets.set(clientKey, timestamps);
  return { allowed: true, retryAfter: 0 };
}

// ---------- bounded single-turn response cache (cuts duplicate-spam cost) ----------
const responseCache = new Map();

function getCachedReply(normalizedKey) {
  const entry = responseCache.get(normalizedKey);
  if (!entry) return null;
  if (Date.now() - entry.ts > CACHE_TTL_MS) {
    responseCache.delete(normalizedKey);
    return null;
  }
  return entry.payload;
}

function setCachedReply(normalizedKey, payload) {
  if (responseCache.size >= CACHE_MAX_ENTRIES) {
    const oldest = responseCache.keys().next().value;
    if (oldest !== undefined) responseCache.delete(oldest);
  }
  responseCache.set(normalizedKey, { ts: Date.now(), payload });
}

// ---------- safe JSON body reader ----------
async function readJsonBody(req) {
  if (req.body && typeof req.body === "object") {
    const size = Buffer.byteLength(JSON.stringify(req.body), "utf8");
    if (size > MAX_BODY_BYTES) throw new Error("PAYLOAD_TOO_LARGE");
    return req.body;
  }

  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    total += chunk.length;
    if (total > MAX_BODY_BYTES) throw new Error("PAYLOAD_TOO_LARGE");
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  return text ? JSON.parse(text) : {};
}

// ---------- Gemini API helpers (API key sent via header, NEVER query param) ----------
async function fetchQueryEmbedding(text, apiKey, model, dims) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const res = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:embedContent`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": apiKey
        },
        body: JSON.stringify({
          content: { parts: [{ text }] },
          taskType: "RETRIEVAL_QUERY",
          outputDimensionality: dims
        }),
        signal: controller.signal
      }
    );
    if (!res.ok) return null;
    const data = await res.json();
    const values = data?.embedding?.values;
    if (!Array.isArray(values) || values.length !== dims) return null;
    return normalizeVector(values);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function getCandidateModels() {
  const explicit = (process.env.GEMINI_MODEL || "").trim();
  const defaults = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest"];
  return [...new Set(explicit ? [explicit, ...defaults] : defaults)];
}

async function callGeminiOnce(payload, apiKey, model, allowedUrls) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);
  try {
    const res = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": apiKey
        },
        body: JSON.stringify(payload),
        signal: controller.signal
      }
    );

    if (!res.ok) {
      const err = new Error(`UPSTREAM_STATUS_${res.status}`);
      err.httpStatus = res.status;
      throw err;
    }

    const data = await res.json();
    const candidate = data?.candidates?.[0];
    if (candidate?.finishReason === "SAFETY") {
      return INJECTION_REFUSAL_MESSAGE;
    }

    const parts = candidate?.content?.parts;
    if (!Array.isArray(parts)) {
      throw new Error("EMPTY_RESPONSE");
    }
    const rawAnswer = parts
      .map((p) => (typeof p?.text === "string" ? p.text : ""))
      .join("")
      .trim();

    if (!rawAnswer) throw new Error("EMPTY_RESPONSE");
    const safeAnswer = sanitizeOutputLinks(scrubSecrets(rawAnswer), allowedUrls);
    return candidate?.finishReason === "MAX_TOKENS"
      ? cleanTruncatedOutput(safeAnswer)
      : safeAnswer;
  } finally {
    clearTimeout(timer);
  }
}

async function callGeminiChat(payload, apiKey, allowedUrls) {
  const models = getCandidateModels();
  let lastErr = new Error("EMPTY_RESPONSE");
  const startMs = Date.now();

  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    if (Date.now() - startMs > 20_000) break;
    try {
      return await callGeminiOnce(payload, apiKey, model, allowedUrls);
    } catch (err) {
      lastErr = err;
      const retryable =
        err?.name === "AbortError" ||
        err?.httpStatus === 503 ||
        err?.httpStatus === 500 ||
        err?.httpStatus === 429 ||
        err?.httpStatus === 404;
      if (!retryable || i === models.length - 1) throw err;
      // Short backoff before trying the next fallback model.
      await new Promise((r) => setTimeout(r, 600));
    }
  }
  throw lastErr;
}

// ---------- CORS & security headers ----------
function applySecurityHeaders(res, origin, req) {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");
  if (origin && isOriginAllowed(origin, req)) {
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
  }
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Access-Control-Max-Age", "600");
}

// ---------- handler ----------
export default async function handler(req, res) {
  const origin = req.headers.origin;
  applySecurityHeaders(res, origin, req);

  if (origin && !isOriginAllowed(origin, req)) {
    return res.status(403).json({ error: "Origin not allowed." });
  }

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  if (req.method !== "POST") {
    res.setHeader("Allow", "POST, OPTIONS");
    return res.status(405).json({ error: "Method not allowed." });
  }

  const contentType = req.headers["content-type"] || "";
  if (!contentType.toLowerCase().includes("application/json")) {
    return res.status(415).json({ error: "Content-Type must be application/json." });
  }

  const rate = await checkRateLimit(getHashedClientKey(req));
  if (!rate.allowed) {
    res.setHeader("Retry-After", String(rate.retryAfter));
    return res.status(429).json({
      error: "Too many questions right now. Please wait a moment and try again."
    });
  }

  let body;
  try {
    body = await readJsonBody(req);
  } catch (err) {
    if (err?.message === "PAYLOAD_TOO_LARGE") {
      return res.status(413).json({ error: "Request body is too large." });
    }
    return res.status(400).json({ error: "Malformed JSON body." });
  }

  const validated = validateChatPayload(body);
  if (!validated.ok) {
    return res.status(400).json({ error: validated.error });
  }

  // Block obvious prompt-injection / secret-extraction attempts (in message or client history) without calling the LLM.
  if (detectPromptInjection(validated.message) || detectHistoryInjection(validated.history)) {
    return res.status(200).json({
      answer: INJECTION_REFUSAL_MESSAGE,
      sources: [],
      retrievalMode: "guard-blocked"
    });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return res.status(503).json({
      error:
        "Chatbot backend is not configured yet. Add GEMINI_API_KEY in Vercel Environment Variables to enable live replies."
    });
  }

  // Serve cached response for repeated identical first-turn questions.
  const cacheKey = validated.history.length === 0 ? validated.message.toLowerCase().replace(/\s+/g, " ") : null;
  if (cacheKey) {
    const cached = getCachedReply(cacheKey);
    if (cached) {
      return res.status(200).json({ ...cached, cached: true });
    }
  }

  const embeddingModel = process.env.GEMINI_EMBEDDING_MODEL || DEFAULT_EMBEDDING_MODEL;
  const embeddingDims = Number(process.env.GEMINI_EMBEDDING_DIMS || DEFAULT_EMBEDDING_DIMS);

  try {
    const kb = loadKnowledgeBase();

    const hasCompatibleVectors =
      kb.embeddingsStore &&
      kb.embeddingsStore.embeddingModel === embeddingModel &&
      kb.embeddingsStore.embeddingDim === embeddingDims;

    const queryEmbedding = hasCompatibleVectors
      ? await fetchQueryEmbedding(validated.message, apiKey, embeddingModel, embeddingDims)
      : null;

    const { results, mode } = retrieveChunks({
      query: validated.message,
      chunks: kb.chunks,
      bm25Index: kb.bm25Index,
      queryEmbedding,
      embeddingsStore: kb.embeddingsStore,
      expectedModel: embeddingModel,
      expectedDims: embeddingDims,
      topK: 5
    });

    const geminiPayload = buildGeminiRequest({
      message: validated.message,
      history: validated.history,
      retrievedChunks: results
    });

    const answer = await callGeminiChat(geminiPayload, apiKey, kb.allowedUrls);
    const sources = extractSources(results);
    const payload = { answer, sources, retrievalMode: mode };

    if (cacheKey) setCachedReply(cacheKey, payload);
    return res.status(200).json(payload);
  } catch (err) {
    const code = err?.name === "AbortError" ? "TIMEOUT" : err?.message || "UNKNOWN";
    console.error("chat_handler_error", code.replace(/AIza[0-9A-Za-z\-_]+/g, "[redacted]"));
    return res.status(502).json({
      error: "Sorry, I couldn't reach the AI service right now. Please try again shortly."
    });
  }
}
