import type { Context, Next } from "hono";
import { sha256Hex } from "./models";
import type { Env, UserRow } from "./types";

function nowIso(): string {
  return new Date().toISOString();
}

function randomToken(prefix: string): string {
  const bytes = new Uint8Array(24);
  crypto.getRandomValues(bytes);
  const hex = Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  return `${prefix}_${hex}`;
}

export async function upsertGithubUser(
  env: Env,
  ghUser: { id: number | string; login: string; name?: string | null; avatar_url?: string | null; created_at?: string }
): Promise<{ user: UserRow; api_token: string }> {
  const minAgeDays = Number(env.MIN_GITHUB_ACCOUNT_AGE_DAYS ?? "7");
  if (ghUser.created_at && minAgeDays > 0) {
    const ageMs = Date.now() - Date.parse(ghUser.created_at);
    const ageDays = ageMs / (1000 * 60 * 60 * 24);
    if (Number.isFinite(ageDays) && ageDays < minAgeDays) {
      throw new Error(
        `Anti-Sybil guard: GitHub account must be at least ${minAgeDays} days old to claim hypotheses (current age: ${Math.floor(ageDays)}d).`
      );
    }
  }

  const ts = nowIso();
  const ghId = String(ghUser.id);
  const handle = ghUser.login.toLowerCase();
  const displayName = ghUser.name || ghUser.login;

  const existing = await env.DB.prepare("SELECT * FROM users WHERE github_id = ?")
    .bind(ghId)
    .first<UserRow>();

  let userId: string;
  if (existing) {
    userId = existing.id;
    await env.DB.prepare(
      "UPDATE users SET handle = ?, display_name = ?, avatar_url = ?, updated_at = ? WHERE id = ?"
    )
      .bind(handle, displayName, ghUser.avatar_url || null, ts, userId)
      .run();
  } else {
    userId = `usr_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
    await env.DB.prepare(
      `INSERT INTO users (id, github_id, handle, display_name, avatar_url, github_created_at, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(userId, ghId, handle, displayName, ghUser.avatar_url || null, ghUser.created_at || ts, ts, ts)
      .run();
  }

  const rawToken = randomToken("cp_live");
  const tokenHash = await sha256Hex(rawToken);
  await env.DB.prepare(
    `INSERT INTO api_tokens (token_hash, user_id, label, scopes, created_at)
     VALUES (?, ?, ?, 'read,claim,submit,audit,propose', ?)`
  )
    .bind(tokenHash, userId, `cli-${ts.slice(0, 10)}`, ts)
    .run();

  const user = (await env.DB.prepare("SELECT * FROM users WHERE id = ?").bind(userId).first<UserRow>())!;
  return { user, api_token: rawToken };
}

export async function authenticateRequest(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>, next: Next) {
  const auth = c.req.header("Authorization") || "";
  if (!auth.startsWith("Bearer ")) {
    return c.json({ error: "UNAUTHORIZED", message: "Missing Authorization: Bearer <cp_live_...> token." }, 401);
  }
  const token = auth.slice(7).trim();
  const hash = await sha256Hex(token);
  const row = await c.env.DB.prepare(
    `SELECT u.* FROM api_tokens t
     JOIN users u ON u.id = t.user_id
     WHERE t.token_hash = ? AND t.revoked_at IS NULL`
  )
    .bind(hash)
    .first<UserRow>();

  if (!row) {
    return c.json({ error: "UNAUTHORIZED", message: "Invalid or revoked cancerplebs API token." }, 401);
  }

  await c.env.DB.prepare("UPDATE api_tokens SET last_used_at = ? WHERE token_hash = ?")
    .bind(nowIso(), hash)
    .run();

  c.set("user", row);
  return next();
}

export function isAdminRequest(c: Context<{ Bindings: Env; Variables: { user: UserRow } }>): boolean {
  const supplied = c.req.header("X-Admin-Seed-Token") || "";
  const expected = c.env.ADMIN_SEED_TOKEN || "";
  return Boolean(expected && supplied && supplied === expected);
}
