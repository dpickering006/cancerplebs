export interface Env {
  DB: D1Database;
  ARTIFACTS: R2Bucket;
  CACHE: KVNamespace;
  GATEWAY_HMAC_SECRET: string;
  ADMIN_SEED_TOKEN: string;
  GITHUB_OAUTH_CLIENT_ID?: string;
  GITHUB_OAUTH_CLIENT_SECRET?: string;
  MIN_GITHUB_ACCOUNT_AGE_DAYS?: string;
  ALLOWED_ORIGINS?: string;
}

export interface UserRow {
  id: string;
  github_id: string | null;
  handle: string;
  display_name: string;
  avatar_url: string | null;
  github_created_at: string | null;
  orcid: string | null;
  ror_id: string | null;
  institution: string | null;
  is_verified_wetlab: number;
  is_admin: number;
  created_at: string;
  updated_at: string;
}

export type FrontierFamily = "anthropic" | "openai" | "google";

export interface ModelValidationResult {
  approved: boolean;
  tier: "frontier_llm" | "bio_model" | "rejected";
  family: string;
  normalized_id: string;
  reason?: string;
}
