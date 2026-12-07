// Generated with OpenAI Codex; see ATTRIBUTION.md.
import test from "node:test";
import assert from "node:assert/strict";
import {GameClient, SESSION_KEY} from "../src/web/client.mjs";

const view = (revision = 0, extra = {}) => ({session_id: "private-session", revision, terminated: false, legal_actions: [{action_id: 1}], ...extra});
const response = (value, status = 200) => new Response(JSON.stringify(value), {status, headers: {"Content-Type": "application/json"}});
const storage = () => {
  const values = new Map();
  return {getItem: key => values.get(key), setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};
};
const error = (status, code) => response({error: {code, message: code}}, status);

test("rate limits recover with one read, enforce cooldown, and never replay a bet", async () => {
  let now = 0;
  let limited = true;
  const calls = [];
  const client = new GameClient({storage: storage(), clock: () => now, fetchImpl: async (url, options) => {
    calls.push(options.method);
    if (options.method === "GET") return response(view());
    if (limited) return new Response(JSON.stringify({error: {code: "rate_limited", message: "wait"}}), {
      status: 429, headers: {"Content-Type": "application/json", "Retry-After": "3"},
    });
    return response(view(1));
  }});
  client.accept(view());
  await client.act(1);
  assert.deepEqual(calls, ["POST", "GET"]);
  assert.equal(client.needsRecovery, false);
  assert.match(client.notice, /wait 3 seconds/);
  await client.act(1);
  assert.deepEqual(calls, ["POST", "GET"]);
  now = 3000;
  limited = false;
  await client.act(1);
  assert.deepEqual(calls, ["POST", "GET", "POST"]);
  assert.equal(client.view.revision, 1);
});

test("new-game rate limits show retry guidance without creating another session", async () => {
  let calls = 0;
  const client = new GameClient({storage: storage(), clock: () => 0, fetchImpl: async () => {
    calls += 1;
    return new Response(JSON.stringify({error: {code: "rate_limited", message: "wait"}}), {
      status: 429, headers: {"Content-Type": "application/json", "Retry-After": "6"},
    });
  }});
  await client.start();
  await client.start();
  assert.equal(calls, 1);
  assert.equal(client.sessionId, null);
  assert.match(client.notice, /wait 6 seconds/);
});

test("refresh restores the stored session with a read, without creating a game", async () => {
  const saved = storage();
  saved.setItem(SESSION_KEY, "private-session");
  const calls = [];
  const client = new GameClient({storage: saved, fetchImpl: async (url, options) => {
    calls.push([url, options.method]);
    return response(view(3));
  }});
  await client.restore();
  assert.equal(client.view.revision, 3);
  assert.deepEqual(calls, [["/sessions/private-session", "GET"]]);
  assert.equal(client.needsRecovery, false);
});

test("create and actions use the latest server revision and reject unavailable actions", async () => {
  const calls = [];
  const client = new GameClient({storage: storage(), fetchImpl: async (url, options) => {
    calls.push([url, options.body && JSON.parse(options.body)]);
    return response(view(calls.length - 1));
  }});
  await client.start();
  await client.act(8);
  assert.equal(calls.length, 1);
  await client.act(1);
  assert.deepEqual(calls[1], ["/sessions/private-session/actions", {expected_revision: 0, action_id: 1}]);
  assert.equal(client.view.revision, 1);
  assert.equal(client.storage.getItem(SESSION_KEY), "private-session");
});

test("double clicks submit only one action while pending", async () => {
  let finish;
  let posts = 0;
  const client = new GameClient({storage: storage(), fetchImpl: async () => {
    posts += 1;
    return new Promise(resolve => { finish = resolve; });
  }});
  client.accept(view());
  const first = client.act(1);
  assert.equal(client.busy, true);
  await client.act(1);
  finish(response(view(1)));
  await first;
  assert.equal(posts, 1);
  assert.equal(client.busy, false);
});

for (const failure of ["lost_response", "stale_revision", "non_json", "timeout"]) {
  test(`${failure}: recover with GET and never repeat the action`, async () => {
    const calls = [];
    const client = new GameClient({storage: storage(), timeoutMs: 10, fetchImpl: async (url, options) => {
      calls.push(options.method);
      if (options.method === "GET") return response(view(1));
      if (failure === "stale_revision") return error(409, failure);
      if (failure === "non_json") return new Response("Waking up", {status: 503});
      if (failure === "timeout") return new Promise((resolve, reject) => options.signal.addEventListener("abort", () => reject(new Error("abort"))));
      throw new Error("Connection closed after action was applied");
    }});
    client.accept(view());
    await client.act(1);
    assert.deepEqual(calls, ["POST", "GET"]);
    assert.equal(client.view.revision, 1);
    assert.equal(client.needsRecovery, false);
    assert.ok(client.notice);
  });
}

test("unsuccessful recovery blocks play until a successful explicit reconnect", async () => {
  let offline = true;
  const calls = [];
  const client = new GameClient({storage: storage(), fetchImpl: async (url, options) => {
    calls.push(options.method);
    if (offline) throw new Error("offline");
    return response(view(2));
  }});
  client.accept(view());
  await client.act(1);
  assert.equal(client.needsRecovery, true);
  await client.act(1);
  assert.deepEqual(calls, ["POST", "GET"]);
  offline = false;
  await client.reconnect();
  assert.equal(client.needsRecovery, false);
  assert.equal(client.view.revision, 2);
});

test("expired sessions clear storage and permit a fresh start", async () => {
  const saved = storage();
  saved.setItem(SESSION_KEY, "expired");
  const client = new GameClient({storage: saved, fetchImpl: async (url, options) => options.method === "GET" ? error(404, "session_not_found") : response(view())});
  await client.restore();
  assert.equal(client.view, null);
  assert.equal(saved.getItem(SESSION_KEY), undefined);
  assert.equal(client.needsRecovery, false);
  await client.start();
  assert.equal(client.sessionId, "private-session");
});

test("failed sessions are deleted before returning to the start screen", async () => {
  const calls = [];
  const client = new GameClient({storage: storage(), fetchImpl: async (url, options) => {
    calls.push(options.method);
    return options.method === "DELETE" ? new Response(null, {status: 204}) : error(409, "session_failed");
  }});
  client.accept(view());
  await client.reconnect();
  assert.deepEqual(calls, ["GET", "DELETE"]);
  assert.equal(client.view, null);
  assert.equal(client.sessionId, null);
});

test("only terminal hands can start the next hand", async () => {
  const calls = [];
  const client = new GameClient({storage: storage(), fetchImpl: async (url, options) => { calls.push([url, JSON.parse(options.body)]); return response(view(5)); }});
  client.accept(view(3));
  await client.newHand();
  assert.equal(calls.length, 0);
  client.accept(view(4, {terminated: true, legal_actions: []}));
  await client.newHand();
  assert.deepEqual(calls, [["/sessions/private-session/hands", {expected_revision: 4}]]);
});

test("capacity and blocked browser storage fail safely", async () => {
  const blocked = {getItem() {throw new Error("blocked");}, setItem() {throw new Error("blocked");}};
  let full = true;
  const client = new GameClient({storage: blocked, fetchImpl: async () => full ? error(503, "session_capacity") : response(view())});
  await client.start();
  assert.match(client.notice, /busy/);
  assert.equal(client.busy, false);
  full = false;
  await client.start();
  assert.equal(client.sessionId, "private-session");
});

test("the default browser fetch keeps its Window receiver", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async function () { assert.equal(this, globalThis); return response(view()); };
  try {
    const client = new GameClient({storage: storage()});
    await client.start();
    assert.equal(client.view.revision, 0);
  } finally { globalThis.fetch = original; }
});

test("an inaccessible sessionStorage property does not prevent play", async () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "sessionStorage", {configurable: true, get() {throw new Error("denied");}});
  try {
    const client = new GameClient({fetchImpl: async () => response(view())});
    await client.start();
    assert.equal(client.view.revision, 0);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "sessionStorage", descriptor);
    else delete globalThis.sessionStorage;
  }
});
