// Generated with OpenAI Codex; see ATTRIBUTION.md.
export const SESSION_KEY = "ppo-poker-session";

export class ApiError extends Error {
  constructor(status, code, message, retryAfter = 0) {
    super(message);
    this.status = status;
    this.code = code;
    this.retryAfter = retryAfter;
  }
}

export class GameClient {
  constructor({fetchImpl = (...args) => globalThis.fetch(...args), storage, timeoutMs = 90000, clock = () => Date.now()} = {}) {
    this.fetch = fetchImpl;
    this.storage = storage;
    this.timeoutMs = timeoutMs;
    this.clock = clock;
    this.retryAt = 0;
    this.view = null;
    this.busy = false;
    this.needsRecovery = false;
    this.notice = "";
    this.onChange = () => {};
    try {
      this.storage = storage ?? globalThis.sessionStorage;
      this.sessionId = this.storage?.getItem(SESSION_KEY) || null;
    }
    catch { this.sessionId = null; }
  }

  remember(id) {
    this.sessionId = id;
    try {
      if (id) this.storage?.setItem(SESSION_KEY, id);
      else this.storage?.removeItem(SESSION_KEY);
    } catch { /* Play still works when browser storage is unavailable. */ }
  }

  async request(method, path, body, timeoutMs = this.timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await this.fetch(path, {
        method, signal: controller.signal, cache: "no-store",
        headers: {Accept: "application/json", ...(body ? {"Content-Type": "application/json"} : {})},
        ...(body ? {body: JSON.stringify(body)} : {}),
      });
      if (response.status === 204) return null;
      if (!response.headers.get("content-type")?.includes("application/json")) {
        throw new ApiError(response.status, "connection_error", "The backend is unavailable or the connection was interrupted.");
      }
      const result = await response.json();
      if (!response.ok) {
        const seconds = Number(response.headers.get("Retry-After"));
        const retryAfter = Number.isFinite(seconds) && seconds > 0 ? Math.ceil(seconds) : 1;
        if (response.status === 429) this.retryAt = this.clock() + retryAfter * 1000;
        throw new ApiError(response.status, result.error?.code || "request_failed", result.error?.message || "The request could not be completed.", retryAfter);
      }
      return result;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      throw new ApiError(0, "connection_error", "Connection interrupted. Reconnect to check your table.");
    } finally { clearTimeout(timer); }
  }

  accept(view) {
    if (!view || typeof view.session_id !== "string" || !Number.isInteger(view.revision) || !Array.isArray(view.legal_actions)) {
      throw new ApiError(0, "connection_error", "The table returned an unexpected response.");
    }
    this.view = view;
    this.remember(view.session_id);
    this.needsRecovery = false;
  }

  async run(operation) {
    if (this.busy) return;
    this.busy = true;
    this.notice = "";
    this.onChange();
    try { await operation(); }
    catch (error) {
      this.notice = error.code === "session_capacity" ? "All seats are busy. Please try again in a little while." : error.status === 429 ? this.cooldownMessage() : error.message;
    } finally {
      this.busy = false;
      this.onChange();
    }
  }

  async sync(successMessage = "") {
    if (!this.sessionId) return;
    this.needsRecovery = true;
    try {
      this.accept(await this.request("GET", `/sessions/${encodeURIComponent(this.sessionId)}`));
      this.notice = successMessage;
    } catch (error) {
      if (error.status === 404 || error.code === "session_failed") {
        if (error.code === "session_failed") {
          try { await this.request("DELETE", `/sessions/${encodeURIComponent(this.sessionId)}`, undefined, 5000); }
          catch { /* Failed sessions also expire on the server. */ }
        }
        this.remember(null);
        this.view = null;
        this.needsRecovery = false;
        this.notice = "That session has ended. Start a new game to take a seat.";
      } else {
        this.notice = "Unable to reconnect yet. Wait a moment, then reconnect to check your table.";
      }
    }
  }

  restore() { return this.run(() => this.sync()); }
  reconnect() { return this.run(() => this.sync("Table reconnected. Review the action before continuing.")); }

  start() {
    return this.run(async () => {
      if (this.view || this.sessionId) return;
      this.checkCooldown();
      this.accept(await this.request("POST", "/sessions"));
    });
  }

  mutate(kind, actionId) {
    return this.run(async () => {
      if (!this.view || this.needsRecovery) return;
      if (kind === "actions" && (this.view.terminated || !this.view.legal_actions.some(action => action.action_id === actionId))) return;
      if (kind === "hands" && !this.view.terminated) return;
      this.checkCooldown();
      const body = {expected_revision: this.view.revision};
      if (kind === "actions") body.action_id = actionId;
      try {
        this.accept(await this.request("POST", `/sessions/${encodeURIComponent(this.sessionId)}/${kind}`, body));
      } catch (error) {
        if (error.status === 429) await this.sync(this.cooldownMessage());
        else if (error.status === 422) { this.notice = "That action could not be accepted. Reconnect to check the table."; this.needsRecovery = true; }
        else {
          // A lost response can still mean the action succeeded; only read to recover.
          await this.sync(error.code === "stale_revision" ? "Table updated. Choose your next action." : "Connection recovered. Review the table before acting again.");
        }
      }
    });
  }

  act(actionId) { return this.mutate("actions", actionId); }
  newHand() { return this.mutate("hands"); }

  cooldownMessage() {
    const seconds = Math.max(1, Math.ceil((this.retryAt - this.clock()) / 1000));
    return `Please wait ${seconds} second${seconds === 1 ? "" : "s"}, then choose your action again.`;
  }

  checkCooldown() {
    if (this.clock() < this.retryAt) throw new ApiError(429, "rate_limited", this.cooldownMessage());
  }
}
