import type { Context } from "hono";
import type { Env } from "./types";

export async function getLeaderboard(c: Context<{ Bindings: Env }>) {
  const track = (c.req.query("track") || "all").toLowerCase();
  const cacheKey = `leaderboard:v2:${track}`;
  const cached = await c.env.CACHE.get(cacheKey);
  if (cached) {
    return c.json(JSON.parse(cached));
  }

  // 1. Contributor multi-track leaderboard
  const trackFilter = track === "all" ? "" : "WHERE p.track = ?";
  const sql = `
    SELECT
      u.handle,
      u.display_name,
      u.institution,
      u.orcid,
      u.is_verified_wetlab,
      COALESCE(SUM(p.points), 0) AS total_points,
      COALESCE(SUM(CASE WHEN p.track = 'investigator' THEN p.points ELSE 0 END), 0) AS investigator_points,
      COALESCE(SUM(CASE WHEN p.track = 'falsifier' THEN p.points ELSE 0 END), 0) AS falsifier_points,
      COALESCE(SUM(CASE WHEN p.track = 'drylab' THEN p.points ELSE 0 END), 0) AS drylab_points,
      COALESCE(SUM(CASE WHEN p.track = 'wetlab' THEN p.points ELSE 0 END), 0) AS wetlab_points,
      COUNT(DISTINCT p.submission_id) AS verified_submissions
    FROM users u
    JOIN points_ledger p ON p.user_id = u.id
    ${trackFilter}
    GROUP BY u.id
    ORDER BY total_points DESC, verified_submissions DESC
    LIMIT 100
  `;
  const stmt = track === "all" ? c.env.DB.prepare(sql) : c.env.DB.prepare(sql).bind(track);
  const contributors = (await stmt.all()).results || [];

  // 2. Frontier-Model Accuracy Benchmark (Opus 5.6+ vs GPT 6.1+ vs Gemini Neon+)
  const modelBench = (
    await c.env.DB.prepare(
      `SELECT
        s.model_family,
        COUNT(*) AS total_submissions,
        SUM(CASE WHEN s.verification_tier = 'VERIFIED_FRONTIER' THEN 1 ELSE 0 END) AS verified_gateway_runs,
        SUM(CASE WHEN s.kind = 'investigation' THEN 1 ELSE 0 END) AS investigations,
        SUM(CASE WHEN s.kind = 'investigation' AND h.status != 'FALSIFIED' THEN 1 ELSE 0 END) AS surviving_investigations,
        SUM(CASE WHEN s.kind = 'audit_falsify' THEN 1 ELSE 0 END) AS adversarial_catches,
        SUM(CASE WHEN s.kind = 'investigation' AND h.status = 'CONFIRMED_HIT' THEN 1 ELSE 0 END) AS wetlab_confirmations
      FROM submissions s
      JOIN hypotheses h ON h.id = s.hypothesis_id
      WHERE s.model_tier = 'frontier_llm'
      GROUP BY s.model_family
      ORDER BY total_submissions DESC`
    ).all()
  ).results || [];

  // 3. Global platform counters
  const stats = await c.env.DB.prepare(
    `SELECT
      (SELECT COUNT(*) FROM users) AS total_contributors,
      (SELECT COUNT(*) FROM users WHERE is_verified_wetlab = 1) AS verified_wetlabs,
      (SELECT COUNT(*) FROM hypotheses) AS total_hypotheses,
      (SELECT COUNT(*) FROM hypotheses WHERE stage = 0) AS open_hypotheses,
      (SELECT COUNT(*) FROM hypotheses WHERE stage = 2) AS audit_needed,
      (SELECT COUNT(*) FROM hypotheses WHERE stage = 4) AS wetlab_ready,
      (SELECT COUNT(*) FROM hypotheses WHERE status = 'CONFIRMED_HIT') AS wetlab_confirmed,
      (SELECT COUNT(*) FROM hypotheses WHERE status = 'FALSIFIED') AS falsified_negative_results,
      (SELECT COUNT(*) FROM submissions) AS total_submissions`
  ).first();

  const payload = {
    generated_at_utc: new Date().toISOString(),
    track,
    stats: stats || {},
    contributors,
    frontier_model_benchmark: modelBench,
  };

  await c.env.CACHE.put(cacheKey, JSON.stringify(payload), { expirationTtl: 60 });
  return c.json(payload);
}
