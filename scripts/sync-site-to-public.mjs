import { cp, rm } from "node:fs/promises";

const source = new URL("../site/", import.meta.url);
const target = new URL("../public/", import.meta.url);

await rm(target, { recursive: true, force: true });
await cp(source, target, { recursive: true });

console.log("Synced site/ to public/");
