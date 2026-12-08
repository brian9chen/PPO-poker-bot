#!/usr/bin/env node
// Generated with OpenAI Codex; see ATTRIBUTION.md.
import {copyFile, mkdir, rename, rm, writeFile} from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

export function backendOrigin(value) {
  let url;
  try { url = new URL(value); }
  catch { throw new Error("Set RAILWAY_BACKEND_URL to your Railway backend's HTTPS origin."); }
  if (url.protocol !== "https:" || url.username || url.password || url.search || url.hash || url.pathname !== "/") {
    throw new Error("RAILWAY_BACKEND_URL must be an HTTPS origin without credentials, a path, query, or fragment.");
  }
  return url.origin;
}

export async function buildFrontend({
  backendUrl = process.env.RAILWAY_BACKEND_URL,
  outputDir = path.join(root, ".vercel/output"),
  sourceDir = path.join(root, "src/web"),
} = {}) {
  const backend = backendOrigin(backendUrl);
  const staging = `${outputDir}.staging`;
  await rm(staging, {recursive: true, force: true});
  try {
    await mkdir(path.join(staging, "static/static"), {recursive: true});
    await copyFile(path.join(sourceDir, "index.html"), path.join(staging, "static/index.html"));
    for (const name of ["app.js", "client.mjs", "style.css"]) {
      await copyFile(path.join(sourceDir, name), path.join(staging, "static/static", name));
    }
    const proxy = (src, suffix) => ({src, dest: `${backend}${suffix}`, headers: {"Cache-Control": "no-store"}});
    const config = {
      version: 3,
      routes: [
        proxy("^/sessions$", "/sessions"),
        proxy("^/sessions/(.*)$", "/sessions/$1"),
        proxy("^/healthz$", "/healthz"),
        {handle: "filesystem"},
        {src: "^/$", dest: "/index.html"},
      ],
    };
    await writeFile(path.join(staging, "config.json"), JSON.stringify(config, null, 2) + "\n");
    await rm(outputDir, {recursive: true, force: true});
    await rename(staging, outputDir);
    return config;
  } catch (error) {
    await rm(staging, {recursive: true, force: true});
    throw error;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    await buildFrontend();
    console.log("Built static poker frontend and Railway API rewrites.");
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
