import type { Context } from "hono";
import { sha256Hex, signGatewayReceipt, validateFrontierModel } from "./models";
import type { Env, UserRow } from "./types";

/**
 * Zero-Retention Frontier Model Verification Gateway (/v1/gateway/complete).
 * Contributor supplies their own Anthropic/OpenAI/Google API key in X-Provider-API-Key.
 * The key is NEVER logged or stored. We verify the requested model is >= Opus 5.6 / GPT 6.1 / Gemini Neon,
 * forward to the provider, hash the response, and return an HMAC-SHA256 [VERIFIED FRONTIER] receipt.
 */
export async function handleGatewayComplete(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>) {
  const providerKey = (c.req.header("X-Provider-API-Key") || "").trim();
  if (!providerKey) {
    return c.json(
      { error: "MISSING_PROVIDER_KEY", message: "Provide your own Anthropic/OpenAI/Google API key in X-Provider-API-Key." },
      400
    );
  }

  const body = await c.req.json<{
    hypothesis_id?: string;
    model_id?: string;
    prompt?: string;
    system?: string;
    max_tokens?: number;
  }>();

  const hypothesisId = (body.hypothesis_id || "").trim();
  const modelId = (body.model_id || "").trim();
  const prompt = (body.prompt || "").trim();
  if (!hypothesisId || !modelId || !prompt) {
    return c.json({ error: "BAD_REQUEST", message: "hypothesis_id, model_id, and prompt are required." }, 400);
  }

  const check = validateFrontierModel(modelId);
  if (!check.approved) {
    return c.json({ error: "MODEL_NOT_APPROVED", message: check.reason }, 403);
  }

  const maxTokens = Math.min(Number(body.max_tokens || 2048), 8192);
  let textOutput = "";
  let upstreamStatus = 0;

  try {
    if (check.family === "anthropic") {
      const resp = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: {
          "x-api-key": providerKey,
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: modelId,
          max_tokens: maxTokens,
          system: body.system || "You are a computational oncology research agent for cancerplebs.com.",
          messages: [{ role: "user", content: prompt }],
        }),
      });
      upstreamStatus = resp.status;
      if (!resp.ok) {
        return c.json({ error: "UPSTREAM_PROVIDER_ERROR", status: resp.status, detail: (await resp.text()).slice(0, 300) }, 502);
      }
      const data = (await resp.json()) as { content?: Array<{ text?: string }> };
      textOutput = (data.content || []).map((b) => b.text || "").join("\n");
    } else if (check.family === "openai") {
      const resp = await fetch("https://api.openai.com/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${providerKey}`,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: modelId,
          max_completion_tokens: maxTokens,
          messages: [
            { role: "system", content: body.system || "You are a computational oncology research agent for cancerplebs.com." },
            { role: "user", content: prompt },
          ],
        }),
      });
      upstreamStatus = resp.status;
      if (!resp.ok) {
        return c.json({ error: "UPSTREAM_PROVIDER_ERROR", status: resp.status, detail: (await resp.text()).slice(0, 300) }, 502);
      }
      const data = (await resp.json()) as { choices?: Array<{ message?: { content?: string } }> };
      textOutput = data.choices?.[0]?.message?.content || "";
    } else if (check.family === "google") {
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelId)}:generateContent?key=${encodeURIComponent(providerKey)}`;
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          contents: [{ parts: [{ text: `${body.system ? body.system + "\n\n" : ""}${prompt}` }] }],
          generationConfig: { maxOutputTokens: maxTokens },
        }),
      });
      upstreamStatus = resp.status;
      if (!resp.ok) {
        return c.json({ error: "UPSTREAM_PROVIDER_ERROR", status: resp.status, detail: (await resp.text()).slice(0, 300) }, 502);
      }
      const data = (await resp.json()) as {
        candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
      };
      textOutput = (data.candidates?.[0]?.content?.parts || []).map((p) => p.text || "").join("\n");
    }
  } catch (err) {
    return c.json({ error: "GATEWAY_NETWORK_ERROR", message: String(err) }, 502);
  }

  const issuedAt = new Date().toISOString();
  const outputSha = await sha256Hex(textOutput);
  const receiptPayload = {
    hypothesis_id: hypothesisId,
    model_family: check.family,
    model_id: check.normalized_id,
    output_sha256: outputSha,
    issued_at: issuedAt,
  };
  const signature = await signGatewayReceipt(c.env.GATEWAY_HMAC_SECRET, receiptPayload);

  return c.json({
    ok: true,
    upstream_status: upstreamStatus,
    verification_tier: "VERIFIED_FRONTIER",
    output: textOutput,
    gateway_receipt: {
      ...receiptPayload,
      signature,
    },
  });
}
