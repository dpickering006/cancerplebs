import { describe, expect, it } from "vitest";
import { signGatewayReceipt, validateBioModel, validateFrontierModel, verifyGatewayReceipt } from "../src/models";

describe("Approved Frontier LLM & Stage 3 Bio-Model Registries", () => {
  it("approves Opus >= 5.6, GPT >= 6.1, and Gemini Neon+", () => {
    for (const m of [
      "claude-opus-5-6",
      "claude-opus-5.6",
      "opus-5.7",
      "claude-opus-6",
      "gpt-6.1",
      "gpt-6-1",
      "gpt-6.5",
      "gpt-7",
      "gemini-neon",
      "gemini-neon-high",
      "gemini-neon-xhigh",
      "gemini-argon",
    ]) {
      const res = validateFrontierModel(m);
      expect(res.approved, `Expected ${m} to be approved`).toBe(true);
      expect(res.tier).toBe("frontier_llm");
    }
  });

  it("rejects older, non-frontier, or smaller LLMs", () => {
    for (const m of [
      "claude-opus-5-5",
      "claude-opus-4",
      "claude-3-5-sonnet",
      "gpt-6.0",
      "gpt-5",
      "gpt-4o",
      "gemini-2.5-pro",
      "gemini-flash",
      "llama-3.3-70b",
      "deepseek-r1",
    ]) {
      const res = validateFrontierModel(m);
      expect(res.approved, `Expected ${m} to be rejected`).toBe(false);
      expect(res.tier).toBe("rejected");
    }
  });

  it("approves Stage 3 scientific bio-models strictly in the bio-model validator", () => {
    expect(validateBioModel("boltz-2").approved).toBe(true);
    expect(validateBioModel("chai-1").approved).toBe(true);
    expect(validateBioModel("alphafold3").approved).toBe(true);
    expect(validateBioModel("autodock-vina").approved).toBe(true);
    expect(validateBioModel("geneformer").approved).toBe(true);
    expect(validateBioModel("gpt-6.1").approved).toBe(false);
    expect(validateFrontierModel("boltz-2").approved).toBe(false);
  });

  it("signs and verifies HMAC-SHA256 zero-retention gateway receipts", async () => {
    const payload = {
      hypothesis_id: "HYP-2026-0001",
      model_family: "google",
      model_id: "gemini-neon-high",
      output_sha256: "a".repeat(64),
      issued_at: "2026-12-29T12:00:00Z",
    };
    const sig = await signGatewayReceipt("test-secret", payload);
    expect(await verifyGatewayReceipt("test-secret", payload, sig)).toBe(true);
    expect(await verifyGatewayReceipt("wrong-secret", payload, sig)).toBe(false);
    expect(await verifyGatewayReceipt("test-secret", { ...payload, model_id: "gpt-6.1" }, sig)).toBe(false);
  });
});
