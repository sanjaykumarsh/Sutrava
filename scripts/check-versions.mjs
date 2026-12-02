#!/usr/bin/env node
// Which pinned versions have a newer stable release? (the "keep versions current" rule in the specs' AGENTS.md)
//
//   node scripts/check-versions.mjs
//
// Reads admin/requirements.txt, guard/requirements.txt (and -gpu), admin/css/package.json, docker-compose.yml and the
// Dockerfiles, and asks PyPI, npm and Docker Hub for the newest FINAL release that is at least MIN_AGE_DAYS old
// (no rc/beta/alpha/dev/nightly/latest). Prints current -> available and whether it's a patch, minor or major step.
// It only reads; updating stays a tested change. Images pinned by digest (sha256) are reported, not compared.
import { readFileSync } from "node:fs";

const MIN_AGE_DAYS = 14;
const cutoff = Date.now() - MIN_AGE_DAYS * 86400e3;
const UNSTABLE = /(a|b|rc|alpha|beta|dev|pre|preview|nightly|canary|next|snapshot)\d*/i;

const parse = (v) => (v.match(/\d+/g) || []).map(Number);
const cmp = (a, b) => { const x = parse(a), y = parse(b); for (let i = 0; i < Math.max(x.length, y.length); i++) { const d = (x[i] || 0) - (y[i] || 0); if (d) return d; } return 0; };
const step = (from, to) => { const a = parse(from), b = parse(to); return a[0] !== b[0] ? "MAJOR" : a[1] !== b[1] ? "minor" : "patch"; };
const json = async (url) => { const r = await fetch(url, { headers: { "User-Agent": "rag-platform-version-check" } }); if (!r.ok) throw new Error(`${r.status} ${url}`); return r.json(); };

async function pypi(name) {
  const j = await json(`https://pypi.org/pypi/${name}/json`);
  return Object.entries(j.releases)
    .filter(([v, files]) => /^\d+(\.\d+)*$/.test(v) && files.length && files.every((f) => !f.yanked)
      && Math.min(...files.map((f) => Date.parse(f.upload_time_iso_8601))) < cutoff)
    .map(([v]) => v).sort(cmp).pop();
}

async function npm(name) {
  const j = await json(`https://registry.npmjs.org/${name.replace("/", "%2F")}`);
  return Object.entries(j.time)
    .filter(([v, t]) => /^\d+\.\d+\.\d+$/.test(v) && Date.parse(t) < cutoff && !(j.versions[v] || {}).deprecated)
    .map(([v]) => v).sort(cmp).pop();
}

async function docker(repo, tag) {
  // compare tags of the same shape: "0.8.1-pg17" -> numbers + "-pg17", "7.4-alpine" -> "7.4" + "-alpine"
  const m = tag.match(/^(\d+(?:\.\d+)*)(.*)$/);
  if (!m) return null;
  const [, , suffix] = m;
  const depth = m[1].split(".").length;
  const path = repo.includes("/") ? repo : `library/${repo}`;
  let url = `https://hub.docker.com/v2/repositories/${path}/tags?page_size=100&ordering=last_updated`, best = null;
  for (let page = 0; url && page < 10; page++) {
    const j = await json(url);
    for (const t of j.results) {
      const mm = t.name.match(/^(\d+(?:\.\d+)*)(.*)$/);
      if (!mm || mm[2] !== suffix || mm[1].split(".").length !== depth || UNSTABLE.test(t.name.replace(suffix, ""))) continue;
      // exact versions (1.2.3) must be at least MIN_AGE_DAYS old; floating tags (3.12-slim, 22-alpine) are re-pushed
      // every week with security fixes, so their push date says nothing about the version's age
      if (depth >= 3 && Date.parse(t.tag_last_pushed || t.last_updated) >= cutoff) continue;
      if (!best || cmp(t.name, best) > 0) best = t.name;
    }
    url = j.next;
  }
  return best;
}

// Updates that can't be installed yet (scripts/version-holds.json, change 0030): reported as held, with the reason
let holds = {};
try { holds = JSON.parse(readFileSync("scripts/version-holds.json", "utf8")); } catch {}

const rows = [];
const add = async (kind, name, current, fn) => {
  try {
    const latest = await fn();
    let status = !latest ? "unknown" : cmp(latest, current) > 0 ? step(current, latest) : "current";
    const hold = holds[name];
    if (hold && latest && cmp(latest, current) > 0 && cmp(latest, hold.below) >= 0 && (!hold.file || kind.includes(hold.file.split("/")[0])))
      status = `held: ${hold.reason}`;
    rows.push({ kind, name, current, latest: latest || "?", status });
  } catch (e) { rows.push({ kind, name, current, latest: "?", status: `error: ${e.message.slice(0, 60)}` }); }
};

const jobs = [];
for (const file of ["admin/requirements.txt", "guard/requirements.txt", "guard/requirements-gpu.txt"]) {   // gpu: change 0046
  for (const line of readFileSync(file, "utf8").split(/\r?\n/)) {
    const m = line.match(/^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==([^\s#]+)/);
    if (m) jobs.push(add(`pip (${file.split("/")[0]}${file.includes("-gpu") ? "-gpu" : ""})`, m[1], m[2], () => pypi(m[1])));
  }
}
const pkg = JSON.parse(readFileSync("admin/css/package.json", "utf8"));
for (const [name, v] of Object.entries(pkg.devDependencies || {})) jobs.push(add("npm", name, v, () => npm(name)));
const images = new Set();
for (const file of ["docker-compose.yml", "admin/Dockerfile", "guard/Dockerfile"]) {
  let text = ""; try { text = readFileSync(file, "utf8"); } catch { continue; }
  for (const m of text.matchAll(/(?:image:|^FROM)\s+([^\s]+)/gm)) images.add(m[1]);
}
for (const ref of images) {
  if (ref.startsWith("rag-platform/")) continue;
  if (ref.includes("@sha256:")) { rows.push({ kind: "image", name: ref.split("@")[0], current: "pinned by digest", latest: "-", status: "check manually" }); continue; }
  const [repo, tag = "latest"] = ref.split(":");
  jobs.push(add("image", repo, tag, () => docker(repo, tag)));
}
await Promise.all(jobs);

const order = { MAJOR: 0, minor: 1, patch: 2 };
rows.sort((a, b) => (order[a.status] ?? 9) - (order[b.status] ?? 9) || a.kind.localeCompare(b.kind) || a.name.localeCompare(b.name));
const w = (s, n) => String(s).padEnd(n);
console.log(`Newer stable releases (final, at least ${MIN_AGE_DAYS} days old):\n`);
console.log(w("kind", 16) + w("name", 34) + w("current", 22) + w("available", 22) + "step");
for (const r of rows) console.log(w(r.kind, 16) + w(r.name, 34) + w(r.current, 22) + w(r.latest, 22) + r.status);
const counts = rows.reduce((c, r) => ((c[r.status] = (c[r.status] || 0) + 1), c), {});
console.log("\n" + Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(", "));
