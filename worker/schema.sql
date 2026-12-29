-- cancerplebs.com v2.0 Edge SQLite Schema (Cloudflare D1)
-- Engineered for 50,000+ contributors, 6-stage hypothesis funnel, anti-slop audits, wet-lab readouts & leaderboard

CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  github_id TEXT UNIQUE,
  handle TEXT NOT NULL UNIQUE,
  display_name TEXT NOT NULL,
  avatar_url TEXT,
  github_created_at TEXT,
  orcid TEXT,
  ror_id TEXT,
  institution TEXT,
  is_verified_wetlab INTEGER NOT NULL DEFAULT 0,
  is_admin INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_tokens (
  token_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  scopes TEXT NOT NULL DEFAULT 'read,claim,submit,audit,propose',
  created_at TEXT NOT NULL,
  last_used_at TEXT,
  revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS hypotheses (
  id TEXT PRIMARY KEY, -- e.g., HYP-2026-0001
  title TEXT NOT NULL,
  subtype TEXT NOT NULL, -- pten-deficient | rb1-tp53-nepc | hrd-dna-repair | ar-lineage | spop-mutant | pan-prostate-dna
  category TEXT NOT NULL, -- dna_synthetic_lethality | dna_structural_variant | dna_hotspot_neoantigen | target_dependency | drug_repurposing | resistance_reversal
  gene_primary TEXT,
  gene_partner TEXT,
  drug_name TEXT,
  stage INTEGER NOT NULL DEFAULT 0, -- 0=Open, 1=Claimed, 2=Audit, 3=DryLab, 4=WetLabReady, 5=ExperimentalConfirmed, -1=FalsifiedArchive
  status TEXT NOT NULL DEFAULT 'OPEN', -- OPEN | CLAIMED | AUDIT_NEEDED | DRY_LAB | WET_LAB_READY | CONFIRMED_HIT | PARTIAL | FALSIFIED
  evidence_mode TEXT NOT NULL DEFAULT 'patient_driven_no_cell_line_model',
  bounty_multiplier REAL NOT NULL DEFAULT 1.0,
  summary TEXT NOT NULL,
  falsification_criteria TEXT NOT NULL,
  held_out_cohorts TEXT NOT NULL, -- JSON array
  seed_metrics_json TEXT NOT NULL DEFAULT '{}',
  cloudlab_spec_json TEXT NOT NULL DEFAULT '{}',
  proposed_by TEXT REFERENCES users(id),
  winning_model_family TEXT,
  winning_model_id TEXT,
  replications_count INTEGER NOT NULL DEFAULT 0,
  audits_count INTEGER NOT NULL DEFAULT 0,
  drylab_count INTEGER NOT NULL DEFAULT 0,
  wetlab_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hypotheses_stage_status ON hypotheses(stage, status);
CREATE INDEX IF NOT EXISTS idx_hypotheses_subtype ON hypotheses(subtype);
CREATE INDEX IF NOT EXISTS idx_hypotheses_category ON hypotheses(category);

CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY,
  hypothesis_id TEXT NOT NULL REFERENCES hypotheses(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  role TEXT NOT NULL, -- investigator | auditor | drylab | wetlab
  model_family TEXT,
  model_id TEXT,
  claimed_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  released_at TEXT,
  status TEXT NOT NULL DEFAULT 'ACTIVE' -- ACTIVE | COMPLETED | EXPIRED | RELEASED
);

CREATE INDEX IF NOT EXISTS idx_claims_hyp_status ON claims(hypothesis_id, status);
CREATE INDEX IF NOT EXISTS idx_claims_user ON claims(user_id);

CREATE TABLE IF NOT EXISTS submissions (
  id TEXT PRIMARY KEY,
  hypothesis_id TEXT NOT NULL REFERENCES hypotheses(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, -- investigation | audit_confirm | audit_falsify | drylab | wetlab_confirm | wetlab_partial | wetlab_refute
  model_tier TEXT NOT NULL, -- frontier_llm | bio_model | wetlab
  model_family TEXT NOT NULL, -- anthropic | openai | google | bio_model | wetlab
  model_id TEXT NOT NULL,
  verification_tier TEXT NOT NULL, -- VERIFIED_FRONTIER | SELF_ATTESTED | BIO_MODEL_HASHED | VERIFIED_WETLAB
  gateway_receipt_sig TEXT,
  dataset_sha256 TEXT NOT NULL,
  code_sha256 TEXT NOT NULL,
  r2_bundle_key TEXT NOT NULL,
  n_altered INTEGER NOT NULL DEFAULT 0,
  n_control INTEGER NOT NULL DEFAULT 0,
  effect_size REAL,
  p_value REAL,
  fdr REAL,
  negative_control_passed INTEGER NOT NULL DEFAULT 0,
  verdict TEXT NOT NULL, -- SUPPORTED | FALSIFIED | INCONCLUSIVE | CONFIRMED_HIT | PARTIAL | REFUTED
  summary TEXT NOT NULL,
  points_awarded INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_submissions_hyp ON submissions(hypothesis_id);
CREATE INDEX IF NOT EXISTS idx_submissions_user ON submissions(user_id);
CREATE INDEX IF NOT EXISTS idx_submissions_model ON submissions(model_family, model_id);

CREATE TABLE IF NOT EXISTS wetlab_applications (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  institution TEXT NOT NULL,
  orcid TEXT,
  ror_id TEXT,
  institutional_email TEXT,
  capabilities_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'PENDING', -- PENDING | APPROVED | REJECTED
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS points_ledger (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  submission_id TEXT REFERENCES submissions(id) ON DELETE SET NULL,
  hypothesis_id TEXT REFERENCES hypotheses(id) ON DELETE SET NULL,
  track TEXT NOT NULL, -- investigator | falsifier | drylab | wetlab
  points INTEGER NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_user_track ON points_ledger(user_id, track);
