// Generated with OpenAI Codex; see ATTRIBUTION.md.
import test from "node:test";
import assert from "node:assert/strict";
import {once} from "node:events";
import {createServer} from "node:http";
import {mkdtemp, mkdir, readFile, readdir, rm, writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {backendOrigin, buildFrontend} from "../scripts/deployment/build_frontend.mjs";
import {GameClient} from "../src/web/client.mjs";

async function output(t) {
  const directory = await mkdtemp(path.join(os.tmpdir(), "poker-web-build-"));
  t.after(() => rm(directory, {recursive: true, force: true}));
  return path.join(directory, "output");
}

test("publishes only the webpage and its assets, with uncached API proxy routes", async t => {
  const directory = await output(t);
  const config = await buildFrontend({backendUrl: "https://backend.example/", outputDir: directory});
  assert.equal(config.version, 3);
  assert.deepEqual((await readdir(path.join(directory, "static"))).sort(), ["index.html", "static"]);
  assert.deepEqual((await readdir(path.join(directory, "static/static"))).sort(), ["app.js", "client.mjs", "style.css"]);
  assert.deepEqual((await readdir(directory)).sort(), ["config.json", "static"]);
  const html = await readFile(path.join(directory, "static/index.html"), "utf8");
  assert.match(html, /href="\/static\/style.css"/);
  assert.match(html, /src="\/static\/app.js"/);
  for (const route of config.routes.filter(route => route.dest?.startsWith("https:"))) {
    assert.equal(route.headers["Cache-Control"], "no-store");
    assert.equal(route.methods, undefined); // POST and DELETE must not become GET-only routes.
  }
});

test("requires a public HTTPS backend origin and never echoes credential values", () => {
  for (const value of [undefined, "", "not-a-url", "http://backend.example", "https://user:secret@backend.example", "https://backend.example/api", "https://backend.example/?secret=x", "https://backend.example/#secret"]) {
    assert.throws(() => backendOrigin(value), error => !error.message.includes("user:secret"));
  }
  assert.equal(backendOrigin("https://BACKEND.example:443/"), "https://backend.example");
});

test("rebuild changes the backend and removes stale deployment files", async t => {
  const directory = await output(t);
  await buildFrontend({backendUrl: "https://old.example", outputDir: directory});
  await writeFile(path.join(directory, "static/private.pt"), "must not publish");
  const config = await buildFrontend({backendUrl: "https://new.example", outputDir: directory});
  assert.equal(config.routes[0].dest, "https://new.example/sessions");
  assert.ok(!(await readdir(path.join(directory, "static"))).includes("private.pt"));
});

test("missing assets fail the build and leave the prior complete output intact", async t => {
  const directory = await output(t);
  await buildFrontend({backendUrl: "https://old.example", outputDir: directory});
  const source = path.join(path.dirname(directory), "incomplete");
  await mkdir(source);
  await writeFile(path.join(source, "index.html"), "incomplete");
  await assert.rejects(buildFrontend({backendUrl: "https://new.example", outputDir: directory, sourceDir: source}));
  const config = JSON.parse(await readFile(path.join(directory, "config.json"), "utf8"));
  assert.equal(config.routes[0].dest, "https://old.example/sessions");
});

test("generated rewrites carry session methods, bodies, status, and recovery reads over HTTP", async t => {
  const directory = await output(t);
  const config = await buildFrontend({backendUrl: "https://backend.example", outputDir: directory});
  let view = {session_id: "session-token", revision: 0, terminated: false, legal_actions: [{action_id: 1}]};
  const calls = [];
  const backend = createServer(async (req, res) => {
    let body = "";
    for await (const part of req) body += part;
    calls.push({method: req.method, url: req.url, body: body && JSON.parse(body)});
    res.setHeader("Content-Type", "application/json");
    res.setHeader("Cache-Control", "no-store");
    if (req.url === "/healthz") return res.end(JSON.stringify({status: "ready"}));
    if (req.method === "DELETE") { res.writeHead(204); return res.end(); }
    if (req.method === "POST" && req.url.endsWith("/actions")) view = {...view, revision: 1, terminated: true, legal_actions: []};
    if (req.method === "POST" && req.url.endsWith("/hands")) view = {...view, revision: 2, terminated: false, legal_actions: [{action_id: 1}]};
    res.statusCode = req.method === "POST" && req.url === "/sessions" ? 201 : 200;
    res.end(JSON.stringify(view));
  });
  backend.listen(0, "127.0.0.1");
  await once(backend, "listening");
  t.after(() => new Promise(resolve => { backend.close(resolve); backend.closeAllConnections(); }));
  const backendUrl = `http://127.0.0.1:${backend.address().port}`;
  // Emulate Vercel routing locally; the backend HTTP contract is also covered by pytest.
  const frontend = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, "http://frontend");
      const route = config.routes.find(item => item.src && item.dest?.startsWith("https:") && new RegExp(item.src).test(url.pathname));
      if (!route) { res.writeHead(404); return res.end(); }
      const rewritten = new URL(url.pathname.replace(new RegExp(route.src), route.dest));
      let body = "";
      for await (const part of req) body += part;
      const result = await fetch(backendUrl + rewritten.pathname + url.search, {
        method: req.method, headers: {"Content-Type": "application/json"}, ...(body ? {body} : {}),
      });
      res.writeHead(result.status, Object.fromEntries(result.headers));
      res.end(Buffer.from(await result.arrayBuffer()));
    } catch { res.writeHead(502); res.end(); }
  });
  frontend.listen(0, "127.0.0.1");
  await once(frontend, "listening");
  t.after(() => new Promise(resolve => { frontend.close(resolve); frontend.closeAllConnections(); }));
  const frontendUrl = `http://127.0.0.1:${frontend.address().port}`;
  const saved = new Map();
  const client = new GameClient({
    fetchImpl: (url, options) => fetch(frontendUrl + url, options),
    storage: {getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value)},
  });
  const created = await fetch(frontendUrl + "/sessions", {method: "POST"});
  assert.equal(created.status, 201);
  assert.equal(created.headers.get("cache-control"), "no-store");
  client.accept(await created.json());
  await client.act(1);
  assert.equal(client.view.revision, 1);
  await client.reconnect();
  await client.newHand();
  assert.equal(client.view.revision, 2);
  const deleted = await fetch(frontendUrl + "/sessions/session-token", {method: "DELETE"});
  assert.equal(deleted.status, 204);
  assert.deepEqual(await (await fetch(frontendUrl + "/healthz")).json(), {status: "ready"});
  assert.equal((await fetch(frontendUrl + "/sessions-extra")).status, 404);
  assert.deepEqual(calls.map(call => [call.method, call.url]), [
    ["POST", "/sessions"], ["POST", "/sessions/session-token/actions"],
    ["GET", "/sessions/session-token"], ["POST", "/sessions/session-token/hands"],
    ["DELETE", "/sessions/session-token"], ["GET", "/healthz"],
  ]);
  assert.deepEqual(calls[1].body, {expected_revision: 0, action_id: 1});
  assert.deepEqual(calls[3].body, {expected_revision: 1});
});
