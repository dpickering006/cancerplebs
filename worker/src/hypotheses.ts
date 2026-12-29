import type { Context } from "hono";
import {
  BASE_POINTS,
  SUBTYPE_MULTIPLIERS,
  sha256Hex,
  validateBioModel,
  validateFrontierModel,
  verifyGatewayReceipt,
} from "./models";
import type { Env, UserRow } from "./types";

function nowIso(): string {
  return new Date().toISOString();
}

function addHoursIso(hours: number): string {
  return new Date(Date.now() + hours * 3600 * 1000).toISOString();
}

async function expireStaleClaims(db: D1Database): Promise<void> {
  const ts = nowIso();
  await db
    .prepare(
      `UPDATE claims SET status = 'EXPIRED', released_at = ?
       WHERE status = 'ACTIVE' AND expires_at < ?`
    )
    .bind(ts, ts)
    .run();
  // Return Stage 1 hypotheses with no active claims back to Stage 0 OPEN
  await db
    .prepare(
      `UPDATE hypotheses SET stage = 0, status = 'OPEN', updated_at = ?
       WHERE stage = 1 AND status = 'CLAIMED'
       AND id NOT IN (SELECT hypothesis_id FROM claims WHERE status = 'ACTIVE')`
    )
    .bind(ts)
    .run();
}

async function awardPoints(
  db: D1Database,
  cache: KVNamespace,
  args: { user_id: string; submission_id: string; hypothesis_id: string; track: string; points: number; reason: string }
): Promise<void> {
  const id = `pts_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  await db
    .prepare(
      `INSERT INTO points_ledger (id, user_id, submission_id, hypothesis_id, track, points, reason, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(id, args.user_id, args.submission_id, args.hypothesis_id, args.track, args.points, args.reason, nowIso())
    .run();
  await cache.delete("leaderboard:v2");
}

export async function listHypotheses(c: Context<{ Bindings: Env }>) {
  await expireStaleClaims(c.env.DB);
  const stage = c.req.query("stage");
  const status = c.req.query("status");
  const subtype = c.req.query("subtype");
  const category = c.req.query("category");
  const q = (c.req.query("q") || "").trim().toLowerCase();
  const limit = Math.min(Math.max(Number(c.req.query("limit") || "50"), 1), 200);
  const offset = Math.max(Number(c.req.query("offset") || "0"), 0);

  const clauses: string[] = ["1=1"];
  const binds: (string | number)[] = [];
  if (stage !== undefined && stage !== "") {
    clauses.push("stage = ?");
    binds.push(Number(stage));
  }
  if (status) {
    clauses.push("status = ?");
    binds.push(status.toUpperCase());
  }
  if (subtype) {
    clauses.push("subtype = ?");
    binds.push(subtype);
  }
  if (category) {
    clauses.push("category = ?");
    binds.push(category);
  }
  if (q) {
    clauses.push("(LOWER(title) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(COALESCE(gene_primary,'')) LIKE ? OR LOWER(COALESCE(drug_name,'')) LIKE ?)");
    const like = `%${q}%`;
    binds.push(like, like, like, like);
  }

  const sql = `SELECT * FROM hypotheses WHERE ${clauses.join(" AND ")} ORDER BY bounty_multiplier DESC, stage DESC, updated_at DESC LIMIT ? OFFSET ?`;
  const rows = await c.env.DB.prepare(sql).bind(...binds, limit, offset).all();
  const countRow = await c.env.DB.prepare(`SELECT COUNT(*) as total FROM hypotheses WHERE ${clauses.join(" AND ")}`)
    .bind(...binds)
    .first<{ total: number }>();

  return c.json({
    total: Number(countRow?.total || 0),
    limit,
    offset,
    hypotheses: (rows.results || []).map((r: Record<string, unknown>) => ({
      ...r,
      held_out_cohorts: JSON.parse(String(r.held_out_cohorts || "[]")),
      seed_metrics: JSON.parse(String(r.seed_metrics_json || "{}")),
    })),
  });
}

export async function getHypothesis(c: Context<{ Bindings: Env }>) {
  await expireStaleClaims(c.env.DB);
  const id = c.req.param("id");
  const hyp = await c.env.DB.prepare("SELECT * FROM hypotheses WHERE id = ?").bind(id).first<Record<string, unknown>>();
  if (!hyp) {
    return c.json({ error: "NOT_FOUND", message: `Hypothesis ${id} not found.` }, 404);
  }

  const claims = await c.env.DB.prepare(
    `SELECT c.*, u.handle FROM claims c JOIN users u ON u.id = c.user_id
     WHERE c.hypothesis_id = ? AND c.status = 'ACTIVE' ORDER BY c.claimed_at DESC`
  )
    .bind(id)
    .all();

  const subs = await c.env.DB.prepare(
    `SELECT s.*, u.handle, u.institution, u.is_verified_wetlab FROM submissions s
     JOIN users u ON u.id = s.user_id
     WHERE s.hypothesis_id = ? ORDER BY s.created_at DESC`
  )
    .bind(id)
    .all();

  return c.json({
    hypothesis: {
      ...hyp,
      held_out_cohorts: JSON.parse(String(hyp.held_out_cohorts || "[]")),
      seed_metrics: JSON.parse(String(hyp.seed_metrics_json || "{}")),
      cloudlab_spec: JSON.parse(String(hyp.cloudlab_spec_json || "{}")),
    },
    active_claims: claims.results || [],
    submissions: subs.results || [],
  });
}

export async function proposeHypothesis(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>) {
  const user = c.get("user");
  const body = await c.req.json<{
    title?: string;
    subtype?: string;
    category?: string;
    gene_primary?: string;
    gene_partner?: string;
    drug_name?: string;
    summary?: string;
    falsification_criteria?: string;
    held_out_cohorts?: string[];
    model_id?: string;
  }>();

  const modelCheck = validateFrontierModel(body.model_id || "");
  if (!modelCheck.approved) {
    return c.json({ error: "MODEL_NOT_APPROVED", message: modelCheck.reason }, 403);
  }
  if (!body.title || !body.subtype || !body.category || !body.summary || !body.falsification_criteria) {
    return c.json(
      { error: "BAD_REQUEST", message: "title, subtype, category, summary, and falsification_criteria are required." },
      400
    );
  }

  const countRow = await c.env.DB.prepare("SELECT COUNT(*) as n FROM hypotheses").first<{ n: number }>();
  const nextNum = Number(countRow?.n || 0) + 1;
  const year = new Date().getUTCFullYear();
  const id = `HYP-${year}-${String(nextNum).padStart(4, "0")}-${crypto.randomUUID().slice(0, 4).toUpperCase()}`;
  const mult = SUBTYPE_MULTIPLIERS[body.subtype] ?? 1.0;
  const ts = nowIso();

  await c.env.DB.prepare(
    `INSERT INTO hypotheses (
      id, title, subtype, category, gene_primary, gene_partner, drug_name,
      stage, status, evidence_mode, bounty_multiplier, summary, falsification_criteria,
      held_out_cohorts, proposed_by, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', 'crowd_proposed', ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(
      id,
      body.title.trim().slice(0, 200),
      body.subtype,
      body.category,
      body.gene_primary?.toUpperCase() || null,
      body.gene_partner?.toUpperCase() || null,
      body.drug_name?.toUpperCase() || null,
      mult,
      body.summary.trim().slice(0, 2000),
      body.falsification_criteria.trim().slice(0, 1000),
      JSON.stringify(body.held_out_cohorts || ["prostate_msk_2024", "prad_cpcg_2017"]),
      user.id,
      ts,
      ts
    )
    .run();

  return c.json({ ok: true, id, stage: 0, status: "OPEN", bounty_multiplier: mult }, 201);
}

export async function claimHypothesis(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>) {
  await expireStaleClaims(c.env.DB);
  const user = c.get("user");
  const hypId = c.req.param("id") || "";
  const body = await c.req.json<{ role?: string; model_id?: string }>();
  const role = (body.role || "investigator").toLowerCase();

  const hyp = await c.env.DB.prepare("SELECT * FROM hypotheses WHERE id = ?").bind(hypId).first<Record<string, unknown>>();
  if (!hyp) {
    return c.json({ error: "NOT_FOUND", message: `Hypothesis ${hypId} not found.` }, 404);
  }

  let modelFamily = "wetlab";
  let modelId = "wetlab";

  if (role === "investigator" || role === "auditor") {
    const check = validateFrontierModel(body.model_id || "");
    if (!check.approved) {
      return c.json({ error: "MODEL_NOT_APPROVED", message: check.reason }, 403);
    }
    modelFamily = check.family;
    modelId = check.normalized_id;
  } else if (role === "drylab") {
    const check = validateBioModel(body.model_id || "");
    if (!check.approved) {
      return c.json({ error: "BIO_MODEL_NOT_APPROVED", message: check.reason }, 403);
    }
    modelFamily = "bio_model";
    modelId = check.normalized_id;
  } else if (role === "wetlab") {
    if (!user.is_verified_wetlab) {
      return c.json(
        { error: "WETLAB_NOT_VERIFIED", message: "Apply via /v1/wetlab/apply with institutional ORCID/ROR credentials to claim wet-lab assays." },
        403
      );
    }
  } else {
    return c.json({ error: "INVALID_ROLE", message: "role must be investigator, auditor, drylab, or wetlab." }, 400);
  }

  // Prevent duplicate active claim for the same role on the same hypothesis
  const activeClaim = await c.env.DB.prepare(
    "SELECT * FROM claims WHERE hypothesis_id = ? AND role = ? AND status = 'ACTIVE'"
  )
    .bind(hypId, role)
    .first<Record<string, unknown>>();
  if (activeClaim && activeClaim.user_id !== user.id) {
    return c.json(
      {
        error: "ALREADY_CLAIMED",
        message: `Hypothesis ${hypId} already has an active ${role} lease until ${activeClaim.expires_at}.`,
      },
      409
    );
  }

  const claimId = `clm_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  const ts = nowIso();
  const expires = addHoursIso(24);

  await c.env.DB.prepare(
    `INSERT INTO claims (id, hypothesis_id, user_id, role, model_family, model_id, claimed_at, expires_at, status)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE')`
  )
    .bind(claimId, hypId, user.id, role, modelFamily, modelId, ts, expires)
    .run();

  if (role === "investigator" && Number(hyp.stage) === 0) {
    await c.env.DB.prepare("UPDATE hypotheses SET stage = 1, status = 'CLAIMED', updated_at = ? WHERE id = ?")
      .bind(ts, hypId)
      .run();
  }

  return c.json({ ok: true, claim_id: claimId, hypothesis_id: hypId, role, model_family: modelFamily, model_id: modelId, expires_at: expires }, 201);
}

export async function submitEvidence(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>) {
  const user = c.get("user");
  const hypId = c.req.param("id") || "";
  const hyp = await c.env.DB.prepare("SELECT * FROM hypotheses WHERE id = ?").bind(hypId).first<Record<string, unknown>>();
  if (!hyp) {
    return c.json({ error: "NOT_FOUND", message: `Hypothesis ${hypId} not found.` }, 404);
  }

  const body = await c.req.json<{
    kind?: string;
    model_id?: string;
    code?: string;
    dataset_sha256?: string;
    n_altered?: number;
    n_control?: number;
    effect_size?: number;
    p_value?: number;
    fdr?: number;
    negative_control_passed?: boolean;
    verdict?: string;
    summary?: string;
    raw_readout_csv?: string;
    gateway_receipt?: {
      hypothesis_id: string;
      model_family: string;
      model_id: string;
      output_sha256: string;
      issued_at: string;
      signature: string;
    };
  }>();

  const kind = (body.kind || "").toLowerCase();
  const validKinds = new Set([
    "investigation",
    "audit_confirm",
    "audit_falsify",
    "drylab",
    "wetlab_confirm",
    "wetlab_partial",
    "wetlab_refute",
  ]);
  if (!validKinds.has(kind)) {
    return c.json({ error: "INVALID_KIND", message: `kind must be one of: ${Array.from(validKinds).join(", ")}` }, 400);
  }

  // 1. Model / Role Enforcement
  let modelTier: "frontier_llm" | "bio_model" | "wetlab" = "frontier_llm";
  let modelFamily = "";
  let modelId = "";
  let verificationTier = "SELF_ATTESTED";

  if (kind === "investigation" || kind === "audit_confirm" || kind === "audit_falsify") {
    const check = validateFrontierModel(body.model_id || "");
    if (!check.approved) {
      return c.json({ error: "MODEL_NOT_APPROVED", message: check.reason }, 403);
    }
    modelTier = "frontier_llm";
    modelFamily = check.family;
    modelId = check.normalized_id;

    if (body.gateway_receipt) {
      const validSig = await verifyGatewayReceipt(
        c.env.GATEWAY_HMAC_SECRET,
        body.gateway_receipt,
        body.gateway_receipt.signature
      );
      if (
        validSig &&
        body.gateway_receipt.hypothesis_id === hypId &&
        body.gateway_receipt.model_id === modelId
      ) {
        verificationTier = "VERIFIED_FRONTIER";
      }
    }

    // Cross-model adversarial audit enforcement: must be a DIFFERENT user and DIFFERENT frontier family!
    if (kind === "audit_confirm" || kind === "audit_falsify") {
      const orig = await c.env.DB.prepare(
        "SELECT user_id, model_family FROM submissions WHERE hypothesis_id = ? AND kind = 'investigation' ORDER BY created_at DESC LIMIT 1"
      )
        .bind(hypId)
        .first<{ user_id: string; model_family: string }>();
      if (orig) {
        if (orig.user_id === user.id) {
          return c.json(
            { error: "SELF_AUDIT_FORBIDDEN", message: "Cross-model audit requires a different contributor than the Stage 1 investigator." },
            403
          );
        }
        if (orig.model_family === modelFamily) {
          return c.json(
            {
              error: "SAME_MODEL_FAMILY_AUDIT_FORBIDDEN",
              message: `Cross-model audit requires a different approved frontier family than Stage 1 ('${orig.model_family}').`,
            },
            403
          );
        }
      }
    }
  } else if (kind === "drylab") {
    const check = validateBioModel(body.model_id || "");
    if (!check.approved) {
      return c.json({ error: "BIO_MODEL_NOT_APPROVED", message: check.reason }, 403);
    }
    modelTier = "bio_model";
    modelFamily = "bio_model";
    modelId = check.normalized_id;
    verificationTier = "BIO_MODEL_HASHED";
  } else {
    // Wet-lab experimental readout
    if (!user.is_verified_wetlab) {
      return c.json(
        { error: "WETLAB_NOT_VERIFIED", message: "Only ORCID/ROR/CRO-verified wet labs can submit Stage 5 experimental readouts." },
        403
      );
    }
    if (!body.raw_readout_csv || body.raw_readout_csv.trim().length < 25) {
      return c.json(
        { error: "RAW_READOUT_REQUIRED", message: "Wet-lab submissions must attach raw structured plate/dose-response CSV data." },
        422
      );
    }
    modelTier = "wetlab";
    modelFamily = "wetlab";
    modelId = user.institution || "verified-wetlab";
    verificationTier = "VERIFIED_WETLAB";
  }

  // 2. Hard Anti-Slop Gate (Zero points for prose-only essays!)
  const code = (body.code || body.raw_readout_csv || "").trim();
  const datasetSha = (body.dataset_sha256 || "").trim();
  const nAlt = Number(body.n_altered ?? 0);
  const nCtrl = Number(body.n_control ?? 0);
  const effectSize = Number(body.effect_size);
  const pValue = Number(body.p_value);
  const summary = (body.summary || "").trim();

  if (
    modelTier === "frontier_llm" &&
    (code.length < 80 ||
      !/^[a-f0-9]{16,64}$/i.test(datasetSha) ||
      !Number.isFinite(effectSize) ||
      !Number.isFinite(pValue) ||
      pValue < 0 ||
      pValue > 1 ||
      nAlt < 1 ||
      nCtrl < 1 ||
      summary.length < 20)
  ) {
    return c.json(
      {
        error: "ANTI_SLOP_REJECTED",
        message:
          "Prose-only LLM submissions receive 0 points and are rejected. Must include runnable verification code (>=80 chars), pinned dataset_sha256 (16-64 hex), n_altered >= 1, n_control >= 1, finite effect_size, p_value in [0,1], and summary.",
      },
      422
    );
  }

  const subId = `sub_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  const codeSha = await sha256Hex(code);
  const r2Key = `bundles/${hypId}/${subId}.json`;
  const ts = nowIso();

  // 3. Persist immutable Evidence Bundle in Cloudflare R2
  await c.env.ARTIFACTS.put(
    r2Key,
    JSON.stringify({
      submission_id: subId,
      hypothesis_id: hypId,
      user_handle: user.handle,
      kind,
      model_tier: modelTier,
      model_family: modelFamily,
      model_id: modelId,
      verification_tier: verificationTier,
      dataset_sha256: datasetSha || codeSha,
      code_sha256: codeSha,
      n_altered: nAlt,
      n_control: nCtrl,
      effect_size: Number.isFinite(effectSize) ? effectSize : null,
      p_value: Number.isFinite(pValue) ? pValue : null,
      fdr: body.fdr ?? null,
      negative_control_passed: Boolean(body.negative_control_passed),
      summary,
      code,
      raw_readout_csv: body.raw_readout_csv || null,
      gateway_receipt: body.gateway_receipt || null,
      recorded_at: ts,
    }),
    { httpMetadata: { contentType: "application/json" } }
  );

  // 4. Compute Points & State Machine Transition
  const mult = Number(hyp.bounty_multiplier || 1.0);
  let points = 0;
  let track = "investigator";
  let verdict = (body.verdict || "SUPPORTED").toUpperCase();
  let newStage = Number(hyp.stage);
  let newStatus = String(hyp.status);

  if (kind === "investigation") {
    const base = verificationTier === "VERIFIED_FRONTIER" ? BASE_POINTS.stage1_verified_frontier : BASE_POINTS.stage1_self_attested;
    points = Math.round(base * mult);
    track = "investigator";
    verdict = "SUPPORTED";
    newStage = 2;
    newStatus = "AUDIT_NEEDED";
  } else if (kind === "audit_falsify") {
    points = Math.round(BASE_POINTS.stage2_adversarial_falsification * mult);
    track = "falsifier";
    verdict = "FALSIFIED";
    newStage = -1;
    newStatus = "FALSIFIED";
  } else if (kind === "audit_confirm") {
    points = Math.round(BASE_POINTS.stage2_confirmation_audit * mult);
    track = "falsifier";
    verdict = "SUPPORTED";
    newStage = 3;
    newStatus = "DRY_LAB";
  } else if (kind === "drylab") {
    points = Math.round(BASE_POINTS.stage3_dry_lab_run * mult);
    track = "drylab";
    verdict = "SUPPORTED";
    newStage = 4;
    newStatus = "WET_LAB_READY";
  } else if (kind === "wetlab_confirm" || kind === "wetlab_partial" || kind === "wetlab_refute") {
    points = Math.round(BASE_POINTS.stage5_wet_lab_readout * mult);
    track = "wetlab";
    if (kind === "wetlab_confirm") {
      verdict = "CONFIRMED_HIT";
      newStage = 5;
      newStatus = "CONFIRMED_HIT";
    } else if (kind === "wetlab_partial") {
      verdict = "PARTIAL";
      newStage = 5;
      newStatus = "PARTIAL";
    } else {
      verdict = "REFUTED";
      newStage = -1;
      newStatus = "FALSIFIED";
    }
  }

  await c.env.DB.prepare(
    `INSERT INTO submissions (
      id, hypothesis_id, user_id, kind, model_tier, model_family, model_id,
      verification_tier, gateway_receipt_sig, dataset_sha256, code_sha256, r2_bundle_key,
      n_altered, n_control, effect_size, p_value, fdr, negative_control_passed,
      verdict, summary, points_awarded, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(
      subId,
      hypId,
      user.id,
      kind,
      modelTier,
      modelFamily,
      modelId,
      verificationTier,
      body.gateway_receipt?.signature || null,
      datasetSha || codeSha,
      codeSha,
      r2Key,
      nAlt,
      nCtrl,
      Number.isFinite(effectSize) ? effectSize : null,
      Number.isFinite(pValue) ? pValue : null,
      body.fdr ?? null,
      body.negative_control_passed ? 1 : 0,
      verdict,
      summary.slice(0, 2000),
      points,
      ts
    )
    .run();

  // Complete contributor's active claim on this hypothesis
  await c.env.DB.prepare(
    "UPDATE claims SET status = 'COMPLETED', released_at = ? WHERE hypothesis_id = ? AND user_id = ? AND status = 'ACTIVE'"
  )
    .bind(ts, hypId, user.id)
    .run();

  // Update hypothesis counters & stage
  const incRep = kind === "investigation" ? 1 : 0;
  const incAud = kind === "audit_confirm" || kind === "audit_falsify" ? 1 : 0;
  const incDry = kind === "drylab" ? 1 : 0;
  const incWet = kind.startsWith("wetlab_") ? 1 : 0;

  await c.env.DB.prepare(
    `UPDATE hypotheses SET
      stage = ?,
      status = ?,
      winning_model_family = COALESCE(?, winning_model_family),
      winning_model_id = COALESCE(?, winning_model_id),
      replications_count = replications_count + ?,
      audits_count = audits_count + ?,
      drylab_count = drylab_count + ?,
      wetlab_count = wetlab_count + ?,
      updated_at = ?
     WHERE id = ?`
  )
    .bind(
      newStage,
      newStatus,
      kind === "investigation" ? modelFamily : null,
      kind === "investigation" ? modelId : null,
      incRep,
      incAud,
      incDry,
      incWet,
      ts,
      hypId
    )
    .run();

  await awardPoints(c.env.DB, c.env.CACHE, {
    user_id: user.id,
    submission_id: subId,
    hypothesis_id: hypId,
    track,
    points,
    reason: `${kind} (${verificationTier}) on ${hypId}`,
  });

  // Auto-spawn follow-up combination / resistance hypothesis when a wet-lab CONFIRMS a hit!
  let spawnedFollowupId: string | null = null;
  if (kind === "wetlab_confirm") {
    spawnedFollowupId = `${hypId}-COMBO`;
    await c.env.DB.prepare(
      `INSERT OR IGNORE INTO hypotheses (
        id, title, subtype, category, gene_primary, gene_partner, drug_name,
        stage, status, evidence_mode, bounty_multiplier, summary, falsification_criteria,
        held_out_cohorts, created_at, updated_at
      ) VALUES (?, ?, ?, 'resistance_reversal', ?, ?, ?, 0, 'OPEN', 'wetlab_spawned', ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        spawnedFollowupId,
        `Follow-up combination & resistance-escape screen for confirmed hit: ${hyp.title}`,
        hyp.subtype,
        hyp.gene_primary || null,
        hyp.gene_partner || null,
        hyp.drug_name || null,
        Math.min(3.0, mult + 0.5),
        `Auto-spawned from wet-lab confirmation ${subId} on ${hypId}. Identify rational drug combinations and resistance-escape pathways.`,
        "Falsified if combination shows Bliss antagonism (score < 0) or non-selective toxicity in RWPE-1.",
        hyp.held_out_cohorts || "[]",
        ts,
        ts
      )
      .run();
  }

  return c.json(
    {
      ok: true,
      submission_id: subId,
      r2_bundle_key: r2Key,
      verification_tier: verificationTier,
      verdict,
      new_stage: newStage,
      new_status: newStatus,
      points_awarded: points,
      spawned_followup_id: spawnedFollowupId,
    },
    201
  );
}
