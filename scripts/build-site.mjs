import { cp, mkdir, rename, rm } from "node:fs/promises";

await rm("dist", { recursive: true, force: true });
await mkdir("dist/server", { recursive: true });
await cp(".open-next", "dist/server", { recursive: true });
await rename("dist/server/worker.js", "dist/server/index.js");
await cp(".open-next/assets", "dist/assets", { recursive: true });
await mkdir("dist/.openai", { recursive: true });
await cp(".openai/hosting.json", "dist/.openai/hosting.json");

console.log("OpenNext Sites artifact prepared in dist/");
