// Copies only the Lucide icons the console and the chat page use into one small SVG sprite (dist/icons.svg).
// Templates draw an icon with: <svg class="icon"><use href="/static/dist/icons.svg#name"/></svg>
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

export const ICONS = [
  "layout-dashboard", "library-big", "scissors", "eye", "search", "message-square-text", "cpu",
  "flask-conical", "shield-check", "list-checks", "zap", "archive", "scroll-text", "users",
  "key-round", "building", "menu", "chevron-down", "log-out", "lock-keyhole", "network",
  "book-open", "circle-check", "circle-alert", "sparkles", "plus", "send-horizontal", "x", "chart-column", "table", "clock",
  "circle-question-mark", "users-round",
];

// Read the one-file-per-icon copies, not sprite.svg: they keep the old names as aliases when Lucide renames an icon
// (1.73 renamed circle-alert to circle-exclamation-point in the sprite), so the templates' names keep working.
const symbols = ICONS.map((name) => {
  let svg;
  try {
    svg = readFileSync(`node_modules/lucide-static/icons/${name}.svg`, "utf8");
  } catch {
    throw new Error(`Lucide icon not found: ${name}`);
  }
  const body = svg.match(/<svg[^>]*>([\s\S]*?)<\/svg>/);
  if (!body) throw new Error(`Lucide icon not readable: ${name}`);
  return `<symbol id="${name}" viewBox="0 0 24 24">${body[1]}</symbol>`;
});
mkdirSync("dist", { recursive: true });
writeFileSync("dist/icons.svg",
  `<svg xmlns="http://www.w3.org/2000/svg" style="display:none">\n${symbols.join("\n")}\n</svg>\n`);
console.log(`icons.svg: ${symbols.length} icons`);
