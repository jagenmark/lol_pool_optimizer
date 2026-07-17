import { cp, mkdir, rename, rm } from "node:fs/promises";
import { extname, relative, sep } from "node:path";

const skippedServerRoots = new Set(["assets", "cache", "cloudflare-templates", "dynamodb-provider"]);
const serverExtensions = new Set([".js", ".mjs", ".cjs", ".json"]);

function includeServerModule(source) {
  const path = relative(".open-next", source);
  const root = path.split(sep)[0];
  if (skippedServerRoots.has(root)) return false;
  if (!extname(source)) return true;
  return serverExtensions.has(extname(source));
}

await rm("dist", { recursive: true, force: true });
await mkdir("dist/server", { recursive: true });
await cp(".open-next", "dist/server", { recursive: true, filter: includeServerModule });
await rename("dist/server/worker.js", "dist/server/index.js");
await cp(".open-next/assets", "dist/assets", { recursive: true });
await mkdir("dist/.openai", { recursive: true });
await cp(".openai/hosting.json", "dist/.openai/hosting.json");

console.log("OpenNext Sites artifact prepared in dist/");
