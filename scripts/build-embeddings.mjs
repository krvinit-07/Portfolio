/**
 * Offline indexing script for the portfolio RAG chatbot.
 * Reads data/knowledge.json, computes L2-normalized embeddings via Gemini
 * (`gemini-embedding-001`, 768 dims by default), and writes data/embeddings.json.
 *
 * Usage (PowerShell):
 *   $env:GEMINI_API_KEY="your-key-here"
 *   npm.cmd run build:embeddings
 *
 * Security: API key is read from environment only and sent in x-goog-api-key header.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
  DEFAULT_EMBEDDING_DIMS,
  DEFAULT_EMBEDDING_MODEL,
  normalizeVector
} from "../lib/rag.js";

const apiKey = process.env.GEMINI_API_KEY;
if (!apiKey) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  process.exit(1);
}

const model = process.env.GEMINI_EMBEDDING_MODEL || DEFAULT_EMBEDDING_MODEL;
const dims = Number(process.env.GEMINI_EMBEDDING_DIMS || DEFAULT_EMBEDDING_DIMS);

const knowledgePath = path.join(process.cwd(), "data", "knowledge.json");
const outPath = path.join(process.cwd(), "data", "embeddings.json");

const kb = JSON.parse(fs.readFileSync(knowledgePath, "utf8"));
const chunks = Array.isArray(kb.chunks) ? kb.chunks : [];

if (chunks.length === 0) {
  console.error("No chunks found in data/knowledge.json.");
  process.exit(1);
}

async function embedChunk(text) {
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
        taskType: "RETRIEVAL_DOCUMENT",
        outputDimensionality: dims
      })
    }
  );
  if (!res.ok) {
    throw new Error(`Embedding request failed with HTTP ${res.status}`);
  }
  const data = await res.json();
  const vec = data?.embedding?.values;
  if (!Array.isArray(vec) || vec.length !== dims) {
    throw new Error(`Unexpected embedding length (expected ${dims}).`);
  }
  // Round to 6 decimals to keep data/embeddings.json compact while preserving ranking fidelity.
  return normalizeVector(vec).map((n) => Math.round(n * 1e6) / 1e6);
}

const vectors = {};
const contentHashes = {};
for (let i = 0; i < chunks.length; i++) {
  const c = chunks[i];
  const combined = `${c.title}\n${Array.isArray(c.tags) ? c.tags.join(", ") : ""}\n${c.text}`;
  vectors[c.id] = await embedChunk(combined);
  contentHashes[c.id] = crypto.createHash("sha256").update(combined).digest("hex").slice(0, 16);
  console.log(`[${i + 1}/${chunks.length}] Embedded: ${c.id}`);
}

const output = {
  embeddingModel: model,
  embeddingDim: dims,
  generatedAt: new Date().toISOString(),
  chunkCount: chunks.length,
  contentHashes,
  vectors
};

fs.writeFileSync(outPath, JSON.stringify(output, null, 2) + "\n", "utf8");
console.log(`Saved ${chunks.length} normalized embeddings to ${outPath}`);
