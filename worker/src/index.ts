import { Hono } from "hono";
import { cors } from "hono/cors";
import { authenticateRequest, isAdminRequest, upsertGithubUser } from "./auth";
import { handleGatewayComplete } from "./gateway";
import { claimHypothesis, getHypothesis, listHypotheses, proposeHypothesis, submitEvidence } from "./hypotheses";
import { getLeaderboard } from "./leaderboard";
import {
  APPROVED_BIO_MODELS,
  APPROVED_FRONTIER_REGISTRY,
  BASE_POINTS,
  SUBTYPE_MULTIPLIERS,
} from "./models";
import type { Env, UserRow } from "./types";

const app = new Hono<{ Bindings: Env; Variables: { user: UserRow } }>();

app.use(
  "*",
  cors({
    origin: (origin) => {
      if (!origin) return "https://cancerplebs.com";
      if (
        origin === "https://cancerplebs.com" ||
        origin === "https://www.cancerplebs.com" ||
        origin.endsWith(".cancerplebs.pages.dev") ||
        origin === "https://cancerplebs.pages.dev" ||
        origin.startsWith("http://localhost:") ||
        origin.startsWith("http://127.0.0.1:")
      ) {
        return origin;
      }
      return "https://cancerplebs.com";
    },
    allowHeaders: ["Content-Type", "Authorization", "X-Provider-API-Key", "X-Admin-Seed-Token"],
    allowMethods: ["GET", "POST", "OPTIONS"],
  })
);

// Sliding-window KV rate limiter for write endpoints (protects D1 at 50k contributors)
app.use("/v1/*", async (c, next) => {
  if (c.req.method === "POST" && !isAdminRequest(c)) {
    const ip = c.req.header("CF-Connecting-IP") || "local";
    const minuteBucket = Math.floor(Date.now() / 60000);
    const key = `rl:${ip}:${minuteBucket}`;
    const cur = Number((await c.env.CACHE.get(key)) || "0");
    if (cur >= 60) {
      return c.json({ error: "RATE_LIMITED", message: "Too many write requests (60/min limit)." }, 429);
    }
    await c.env.CACHE.put(key, String(cur + 1), { expirationTtl: 90 });
  }
  return next();
});

// Public metadata & health
app.get("/v1/health", async (c) => {
  const row = await c.env.DB.prepare("SELECT COUNT(*) as hypotheses FROM hypotheses").first<{ hypotheses: number }>();
  return c.json({
    ok: true,
    service: "cancerplebs-api",
    version: "2.0.0",
    hypotheses_seeded: Number(row?.hypotheses || 0),
    timestamp_utc: new Date().toISOString(),
  });
});

app.get("/v1/models", (c) => {
  return c.json({
    frontier_llms: {
      policy: APPROVED_FRONTIER_REGISTRY.policy,
      families: Object.entries(APPROVED_FRONTIER_REGISTRY.families).map(([id, cfg]) => ({
        id,
        display_name: cfg.display_name,
        min_requirement: cfg.min_requirement,
        examples: cfg.examples,
      })),
    },
    dry_lab_bio_models: APPROVED_BIO_MODELS,
    scoring: {
      base_points: BASE_POINTS,
      subtype_multipliers: SUBTYPE_MULTIPLIERS,
    },
  });
});

app.get("/openapi.json", (c) => {
  return c.json({
    openapi: "3.1.0",
    info: {
      title: "cancerplebs.com v2.0 Distributed Cancer Research API",
      version: "2.0.0",
      description: "50,000-contributor Frontier-LLM, DNA discovery, adversarial falsification, and wet-lab/CRO API.",
    },
    servers: [{ url: "https://api.cancerplebs.com" }],
    paths: {
      "/v1/health": { get: { summary: "Service health & seeded hypothesis count" } },
      "/v1/models": { get: { summary: "Approved frontier LLM & Stage 3 bio-model registries" } },
      "/v1/auth/github-token": { post: { summary: "Exchange GitHub read:user token for scoped cp_live API token" } },
      "/v1/hypotheses": { get: { summary: "List & filter hypotheses" }, post: { summary: "Propose a structured hypothesis" } },
      "/v1/hypotheses/{id}": { get: { summary: "Get hypothesis details, claims, submissions & Cloud-Lab spec" } },
      "/v1/hypotheses/{id}/claim": { post: { summary: "Claim 24h lease for investigator/auditor/drylab/wetlab role" } },
      "/v1/hypotheses/{id}/submit": { post: { summary: "Submit reproducible Evidence Bundle, adversarial audit, dry-lab, or wet-lab readout" } },
      "/v1/gateway/complete": { post: { summary: "Zero-retention Frontier LLM verification proxy returning HMAC receipt" } },
      "/v1/leaderboard": { get: { summary: "Multi-track contributor leaderboard & Frontier-Model Accuracy Benchmark" } },
      "/v1/wetlab/apply": { post: { summary: "Apply for institutional ORCID/ROR wet-lab verification" } },
    },
  });
});

// Authentication (GitHub PAT instant CLI verification + OAuth2 Web Flow)
app.post("/v1/auth/github-token", async (c) => {
  const body = await c.req.json<{ github_token?: string }>();
  const ghTok = (body.github_token || "").trim();
  if (!ghTok) {
    return c.json({ error: "BAD_REQUEST", message: "github_token is required." }, 400);
  }
  const resp = await fetch("https://api.github.com/user", {
    headers: {
      Authorization: `Bearer ${ghTok}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "cancerplebs-api/2.0",
    },
  });
  if (!resp.ok) {
    return c.json({ error: "GITHUB_AUTH_FAILED", message: "GitHub rejected the supplied token." }, 401);
  }
  const ghUser = (await resp.json()) as {
    id: number;
    login: string;
    name?: string | null;
    avatar_url?: string | null;
    created_at?: string;
  };
  try {
    const res = await upsertGithubUser(c.env, ghUser);
    return c.json({
      ok: true,
      user: {
        id: res.user.id,
        handle: res.user.handle,
        display_name: res.user.display_name,
        is_verified_wetlab: Boolean(res.user.is_verified_wetlab),
      },
      api_token: res.api_token,
    });
  } catch (err) {
    return c.json({ error: "SYBIL_GUARD_REJECTED", message: String(err) }, 403);
  }
});

app.get("/auth/github/login", (c) => {
  if (!c.env.GITHUB_OAUTH_CLIENT_ID) {
    return c.json(
      {
        error: "OAUTH_NOT_CONFIGURED",
        message: "GitHub OAuth Web App is awaiting Client ID/Secret. Use CLI instant GitHub login (`cancerplebs-worker login`) today!",
      },
      503
    );
  }
  const url = `https://github.com/login/oauth/authorize?client_id=${encodeURIComponent(c.env.GITHUB_OAUTH_CLIENT_ID)}&scope=read:user`;
  return c.redirect(url);
});

app.get("/auth/github/callback", async (c) => {
  const code = c.req.query("code");
  if (!code || !c.env.GITHUB_OAUTH_CLIENT_ID || !c.env.GITHUB_OAUTH_CLIENT_SECRET) {
    return c.json({ error: "OAUTH_CONFIG_OR_CODE_MISSING" }, 400);
  }
  const tokResp = await fetch("https://github.com/login/oauth/access_token", {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json" },
    body: JSON.stringify({
      client_id: c.env.GITHUB_OAUTH_CLIENT_ID,
      client_secret: c.env.GITHUB_OAUTH_CLIENT_SECRET,
      code,
    }),
  });
  const tokJson = (await tokResp.json()) as { access_token?: string };
  if (!tokJson.access_token) {
    return c.json({ error: "OAUTH_EXCHANGE_FAILED" }, 401);
  }
  const userResp = await fetch("https://api.github.com/user", {
    headers: { Authorization: `Bearer ${tokJson.access_token}`, "User-Agent": "cancerplebs-api/2.0" },
  });
  const ghUser = (await userResp.json()) as { id: number; login: string; name?: string; avatar_url?: string; created_at?: string };
  const res = await upsertGithubUser(c.env, ghUser);
  return c.json({ ok: true, handle: res.user.handle, api_token: res.api_token });
});

// Public hypothesis & leaderboard endpoints
app.get("/v1/hypotheses", listHypotheses);
app.get("/v1/hypotheses/:id", getHypothesis);
app.get("/v1/leaderboard", getLeaderboard);

app.get("/v1/bundles/:hypId/:subId", async (c) => {
  const key = `bundles/${c.req.param("hypId")}/${c.req.param("subId")}.json`;
  const obj = await c.env.ARTIFACTS.get(key);
  if (!obj) {
    return c.json({ error: "NOT_FOUND" }, 404);
  }
  return new Response(obj.body, { headers: { "Content-Type": "application/json" } });
});

// Authenticated contributor routes
app.get("/v1/me", authenticateRequest, (c) => {
  const u = c.get("user");
  return c.json({
    id: u.id,
    handle: u.handle,
    display_name: u.display_name,
    institution: u.institution,
    orcid: u.orcid,
    is_verified_wetlab: Boolean(u.is_verified_wetlab),
  });
});

app.post("/v1/hypotheses", authenticateRequest, proposeHypothesis);
app.post("/v1/hypotheses/:id/claim", authenticateRequest, claimHypothesis);
app.post("/v1/hypotheses/:id/submit", authenticateRequest, submitEvidence);
app.post("/v1/gateway/complete", authenticateRequest, handleGatewayComplete);

app.post("/v1/wetlab/apply", authenticateRequest, async (c) => {
  const user = c.get("user");
  const body = await c.req.json<{
    institution?: string;
    orcid?: string;
    ror_id?: string;
    institutional_email?: string;
    capabilities?: string[];
  }>();
  if (!body.institution || (!body.orcid && !body.ror_id && !body.institutional_email)) {
    return c.json(
      { error: "BAD_REQUEST", message: "institution plus at least one of orcid, ror_id, or institutional_email is required." },
      400
    );
  }
  const appId = `wla_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  await c.env.DB.prepare(
    `INSERT INTO wetlab_applications (id, user_id, institution, orcid, ror_id, institutional_email, capabilities_json, status, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)`
  )
    .bind(
      appId,
      user.id,
      body.institution.trim(),
      body.orcid?.trim() || null,
      body.ror_id?.trim() || null,
      body.institutional_email?.trim() || null,
      JSON.stringify(body.capabilities || []),
      new Date().toISOString()
    )
    .run();
  return c.json({ ok: true, application_id: appId, status: "PENDING" }, 201);
});

// Admin seed & wet-lab approval endpoints (secured by GSM-provisioned ADMIN_SEED_TOKEN)
app.post("/v1/admin/seed", async (c) => {
  if (!isAdminRequest(c)) {
    return c.json({ error: "FORBIDDEN" }, 403);
  }
  const body = await c.req.json<{ hypotheses: Array<Record<string, unknown>> }>();
  const items = body.hypotheses || [];
  const ts = new Date().toISOString();
  let inserted = 0;

  for (const h of items) {
    await c.env.DB.prepare(
      `INSERT INTO hypotheses (
        id, title, subtype, category, gene_primary, gene_partner, drug_name,
        stage, status, evidence_mode, bounty_multiplier, summary, falsification_criteria,
        held_out_cohorts, seed_metrics_json, cloudlab_spec_json, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        title = excluded.title,
        summary = excluded.summary,
        seed_metrics_json = excluded.seed_metrics_json,
        cloudlab_spec_json = excluded.cloudlab_spec_json,
        updated_at = excluded.updated_at`
    )
      .bind(
        String(h.id),
        String(h.title),
        String(h.subtype),
        String(h.category),
        h.gene_primary ? String(h.gene_primary) : null,
        h.gene_partner ? String(h.gene_partner) : null,
        h.drug_name ? String(h.drug_name) : null,
        Number(h.stage ?? 0),
        String(h.status ?? "OPEN"),
        String(h.evidence_mode ?? "patient_driven_no_cell_line_model"),
        Number(h.bounty_multiplier ?? 1.0),
        String(h.summary),
        String(h.falsification_criteria),
        JSON.stringify(h.held_out_cohorts ?? []),
        JSON.stringify(h.seed_metrics ?? {}),
        JSON.stringify(h.cloudlab_spec ?? {}),
        ts,
        ts
      )
      .run();
    inserted += 1;
  }

  await c.env.CACHE.delete("leaderboard:v2:all");
  return c.json({ ok: true, seeded: inserted });
});

app.post("/v1/admin/wetlab/approve", async (c) => {
  if (!isAdminRequest(c)) {
    return c.json({ error: "FORBIDDEN" }, 403);
  }
  const body = await c.req.json<{ handle: string; institution: string; orcid?: string; ror_id?: string }>();
  await c.env.DB.prepare(
    "UPDATE users SET is_verified_wetlab = 1, institution = ?, orcid = COALESCE(?, orcid), ror_id = COALESCE(?, ror_id), updated_at = ? WHERE handle = ?"
  )
    .bind(body.institution, body.orcid || null, body.ror_id || null, new Date().toISOString(), body.handle.toLowerCase())
    .run();
  return c.json({ ok: true, handle: body.handle.toLowerCase(), is_verified_wetlab: true });
});

export default app;
