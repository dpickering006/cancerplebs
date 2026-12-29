import type { FrontierFamily, ModelValidationResult } from "./types";

export const APPROVED_FRONTIER_REGISTRY = {
  policy:
    "Only frontier-tier models (Anthropic Opus >= 5.6, OpenAI GPT >= 6.1, Google Gemini Neon and above) are approved for hypothesis reasoning, code generation, orthogonal replication, and cross-model adversarial auditing.",
  families: {
    anthropic: {
      display_name: "Anthropic Opus >= 5.6",
      min_requirement: "Opus 5.6+",
      examples: ["claude-opus-5-6", "claude-opus-5.6", "claude-opus-5-7", "claude-opus-6"],
      pattern: /^(claude-)?opus-(5[.-](6|7|8|9|[1-9][0-9]+)|([6-9]|[1-9][0-9]+)([.-][0-9]+)*)(-[a-z0-9.-]+)?$/i,
    },
    openai: {
      display_name: "OpenAI GPT >= 6.1",
      min_requirement: "GPT-6.1+",
      examples: ["gpt-6.1", "gpt-6-1", "gpt-6.2", "gpt-7"],
      pattern: /^gpt-(6[.-](1|2|3|4|5|6|7|8|9|[1-9][0-9]+)|([7-9]|[1-9][0-9]+)([.-][0-9]+)*)(-[a-z0-9.-]+)?$/i,
    },
    google: {
      display_name: "Google Gemini Neon+",
      min_requirement: "Gemini Neon+",
      examples: ["gemini-neon", "gemini-neon-high", "gemini-neon-xhigh", "gemini-argon"],
      pattern: /^gemini-(neon|argon|krypton|xenon)(-[a-z0-9.-]+)?$/i,
    },
  },
} as const;

export const APPROVED_BIO_MODELS = [
  { id: "boltz-1", category: "structural_complex", description: "Open biomolecular structure & protein-ligand complex prediction" },
  { id: "boltz-2", category: "structural_complex", description: "Protein-ligand complex & binding affinity prediction" },
  { id: "chai-1", category: "structural_complex", description: "Multi-modal molecular structure prediction" },
  { id: "alphafold3", category: "structural_complex", description: "AlphaFold 3 protein-ligand-DNA complex modeling" },
  { id: "autodock-vina", category: "molecular_docking", description: "Deterministic small-molecule docking & binding energy scoring" },
  { id: "gnina", category: "molecular_docking", description: "CNN-scored molecular docking" },
  { id: "geneformer", category: "virtual_cell", description: "Single-cell transformer in-silico knockout perturbation model" },
  { id: "lincs-l1000-cmap", category: "perturbation_signature", description: "Transcriptomic drug signature reversal scoring" },
] as const;

const BIO_MODEL_SET = new Set<string>(APPROVED_BIO_MODELS.map((m) => m.id));

export const SUBTYPE_MULTIPLIERS: Record<string, number> = {
  "rb1-tp53-nepc": 2.5,
  "spop-mutant": 2.0,
  "hrd-dna-repair": 1.5,
  "pan-prostate-dna": 1.5,
  "pten-deficient": 1.25,
  "ar-lineage": 1.0,
};

export const BASE_POINTS = {
  stage1_verified_frontier: 150,
  stage1_self_attested: 100,
  stage2_adversarial_falsification: 120,
  stage2_confirmation_audit: 60,
  stage3_dry_lab_run: 40,
  stage5_wet_lab_readout: 500,
} as const;

export function validateFrontierModel(rawModelId: string): ModelValidationResult {
  const normalized = (rawModelId || "").trim().toLowerCase().replace(/\s+/g, "-");
  if (!normalized) {
    return {
      approved: false,
      tier: "rejected",
      family: "unknown",
      normalized_id: "",
      reason: "model_id is required.",
    };
  }
  for (const [family, cfg] of Object.entries(APPROVED_FRONTIER_REGISTRY.families) as [
    FrontierFamily,
    (typeof APPROVED_FRONTIER_REGISTRY.families)[FrontierFamily],
  ][]) {
    if (cfg.pattern.test(normalized)) {
      return {
        approved: true,
        tier: "frontier_llm",
        family,
        normalized_id: normalized,
      };
    }
  }
  return {
    approved: false,
    tier: "rejected",
    family: "unapproved",
    normalized_id: normalized,
    reason: `Model '${rawModelId}' is not on the approved frontier allowlist (only Anthropic Opus >= 5.6, OpenAI GPT >= 6.1, or Google Gemini Neon+).`,
  };
}

export function validateBioModel(rawModelId: string): ModelValidationResult {
  const normalized = (rawModelId || "").trim().toLowerCase().replace(/\s+/g, "-");
  if (BIO_MODEL_SET.has(normalized)) {
    return {
      approved: true,
      tier: "bio_model",
      family: "bio_model",
      normalized_id: normalized,
    };
  }
  return {
    approved: false,
    tier: "rejected",
    family: "unapproved",
    normalized_id: normalized,
    reason: `Bio-model '${rawModelId}' is not in the Stage 3 scientific bio-model allowlist (${Array.from(BIO_MODEL_SET).join(", ")}).`,
  };
}

export async function sha256Hex(input: string): Promise<string> {
  const bytes = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function signGatewayReceipt(
  secret: string,
  payload: { hypothesis_id: string; model_family: string; model_id: string; output_sha256: string; issued_at: string }
): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const msg = `${payload.hypothesis_id}|${payload.model_family}|${payload.model_id}|${payload.output_sha256}|${payload.issued_at}`;
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(msg));
  return Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function verifyGatewayReceipt(
  secret: string,
  payload: { hypothesis_id: string; model_family: string; model_id: string; output_sha256: string; issued_at: string },
  signature: string
): Promise<boolean> {
  if (!secret || !signature) return false;
  const expected = await signGatewayReceipt(secret, payload);
  if (expected.length !== signature.length) return false;
  let diff = 0;
  for (let i = 0; i < expected.length; i++) {
    diff |= expected.charCodeAt(i) ^ signature.charCodeAt(i);
  }
  return diff === 0;
}
