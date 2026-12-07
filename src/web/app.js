// Generated with OpenAI Codex; see ATTRIBUTION.md.
import {GameClient} from "/static/client.mjs";

const client = new GameClient();
const byId = id => document.getElementById(id);
const streets = ["Preflop", "Flop", "Turn", "River"];
const ranks = "23456789TJQKA";
const suits = ["♣", "♦", "♥", "♠"];
const suitNames = ["clubs", "diamonds", "hearts", "spades"];
const rankNames = {T: "10", J: "Jack", Q: "Queen", K: "King", A: "Ace"};
const chips = amount => new Intl.NumberFormat("en-US").format(amount);
const chipAmount = amount => `${chips(amount)} chip${amount === 1 ? "" : "s"}`;
const bb = amount => `${amount > 0 ? "+" : ""}${Number(amount.toFixed(2))}`;

function card(id, mode = "face") {
  const element = document.createElement("div");
  element.className = `card ${mode === "face" ? "" : mode}`;
  element.setAttribute("role", "img");
  if (mode !== "face") {
    element.setAttribute("aria-label", mode === "back" ? "Face-down card" : "Unrevealed card slot");
    if (mode === "back") element.textContent = "♠";
    return element;
  }
  const rank = ranks[Math.floor(id / 4)];
  const suit = id % 4;
  if (suit === 1 || suit === 2) element.classList.add("red");
  element.setAttribute("aria-label", `${rankNames[rank] || rank} of ${suitNames[suit]}`);
  const value = document.createElement("span");
  value.className = "card-rank";
  value.textContent = rank === "T" ? "10" : rank;
  const symbol = document.createElement("span");
  symbol.className = "card-suit";
  symbol.textContent = suits[suit];
  element.append(value, symbol);
  return element;
}

function renderCards(id, values, count, placeholder) {
  const fragment = document.createDocumentFragment();
  for (let index = 0; index < count; index += 1) {
    fragment.append(values?.[index] == null ? card(null, placeholder) : card(values[index]));
  }
  byId(id).replaceChildren(fragment);
}

function button(label, callback, {detail, style = "", actionId} = {}) {
  const element = document.createElement("button");
  element.type = "button";
  element.className = `action-button ${style}`;
  const title = document.createElement("span");
  title.textContent = label;
  element.append(title);
  if (detail) {
    const subtitle = document.createElement("small");
    subtitle.textContent = detail;
    element.append(subtitle);
  }
  if (actionId != null) element.dataset.actionId = actionId;
  element.disabled = client.busy;
  element.addEventListener("click", callback);
  return element;
}

function renderHistory(view) {
  const container = byId("history");
  container.replaceChildren();
  const history = view?.history || [];
  byId("history-count").textContent = `${history.length} action${history.length === 1 ? "" : "s"}`;
  if (!history.length) {
    const empty = document.createElement("li");
    empty.className = "history-empty";
    empty.textContent = "The action starts when you do.";
    container.append(empty);
    return;
  }
  let previousStreet = -1;
  for (const item of history) {
    if (item.street !== previousStreet) {
      const heading = document.createElement("li");
      heading.className = "street-heading";
      heading.textContent = streets[item.street];
      container.append(heading);
      previousStreet = item.street;
    }
    const row = document.createElement("li");
    const player = document.createElement("span");
    player.className = "history-player";
    player.textContent = item.player === 0 ? "You" : "Bot";
    const action = document.createElement("span");
    action.className = "history-action";
    action.textContent = {
      blind: `Posts ${chips(item.amount)}`, fold: "Folds", check: "Checks",
      call: `Calls ${chips(item.amount)}`, bet: `Bets ${chips(item.raise_to)}`,
      raise: `Raises to ${chips(item.raise_to)}`,
    }[item.kind];
    row.append(player, action);
    container.append(row);
  }
  container.scrollTop = container.scrollHeight;
}

function outcomeText(view) {
  const net = view.outcome.rewards_bb[0];
  const verb = net > 0 ? "You won" : net < 0 ? "Bot won" : "Split pot";
  const amount = net === 0 ? "" : ` ${Math.abs(net)} BB`;
  return `${verb}${amount} · ${view.outcome.reason === "fold" ? "Fold" : "Showdown"}`;
}

function renderControls(view) {
  const primary = byId("primary-actions");
  const raises = byId("raise-actions");
  primary.replaceChildren();
  raises.replaceChildren();
  byId("controls").setAttribute("aria-busy", String(client.busy));
  byId("notice").hidden = !client.notice;
  byId("notice").textContent = client.notice;
  if (client.needsRecovery || (!view && client.sessionId)) {
    byId("decision-title").textContent = client.busy ? "Reconnecting…" : "Connection interrupted";
    byId("decision-detail").textContent = "Your last action will not be repeated";
    primary.append(button(client.busy ? "Checking table…" : "Reconnect", () => client.reconnect(), {style: "primary"}));
    byId("action-hint").textContent = "Reconnect to read the current table before acting again.";
  } else if (!view) {
    byId("decision-title").textContent = "Take a seat";
    byId("decision-detail").textContent = "Play against the trained bot";
    primary.append(button(client.busy ? "Opening table…" : "Start game", () => client.start(), {style: "primary"}));
    byId("action-hint").textContent = "All amounts are play chips. No account needed.";
  } else if (view.terminated) {
    byId("decision-title").textContent = outcomeText(view);
    byId("decision-detail").textContent = `Hand ${view.hand_number} complete`;
    primary.append(button(client.busy ? "Dealing…" : "Next hand", () => client.newHand(), {style: "primary", detail: "Fresh 200 BB stacks"}));
    byId("action-hint").textContent = "Your session result carries over. The button alternates each hand.";
  } else {
    byId("decision-title").textContent = client.busy ? "Bot is acting…" : "Your move";
    const call = view.legal_actions.find(action => action.action_id === 1);
    byId("decision-detail").textContent = call?.amount ? `${chipAmount(call.amount)} to call` : "You can check";
    for (const action of view.legal_actions) {
      const betting = Math.max(...view.bets) === 0;
      const detail = action.raise_to != null ? `${action.action_id === 8 ? "to" : betting ? "Bet to" : "Raise to"} ${chips(action.raise_to)}` : action.amount ? chipAmount(action.amount) : undefined;
      const style = action.action_id === 0 ? "fold" : action.action_id === 1 ? "primary" : action.action_id === 8 ? "all-in" : "";
      const element = button(action.label, () => client.act(action.action_id), {detail, style, actionId: action.action_id});
      (action.action_id === 0 || action.action_id === 1 || action.action_id === 8 ? primary : raises).append(element);
    }
    byId("action-hint").textContent = "Bet sizes show your total for this betting round.";
  }
}

function render() {
  const view = client.view;
  renderCards("human-cards", view?.human_cards, 2, "empty");
  renderCards("bot-cards", view?.bot_cards, 2, "back");
  renderCards("board-cards", view?.board_cards, 5, "empty");
  byId("human-stack").textContent = chips(view?.stacks[0] ?? 400);
  byId("bot-stack").textContent = chips(view?.stacks[1] ?? 400);
  byId("human-dealer").hidden = !view || view.button !== 0;
  byId("bot-dealer").hidden = !view || view.button !== 1;
  byId("human-bet").textContent = view && !view.terminated ? `In front: ${chipAmount(view.bets[0])}` : "200 BB starting stack";
  byId("bot-bet").textContent = view && !view.terminated ? `In front: ${chipAmount(view.bets[1])}` : "Self-play trained opponent";
  byId("pot-value").replaceChildren(document.createTextNode(`${chips(view?.pot ?? 0)} `));
  const unit = document.createElement("span");
  unit.textContent = "chips";
  byId("pot-value").append(unit);
  byId("hand-label").textContent = view ? `Hand ${view.hand_number}` : "Your seat is open";
  byId("street-label").textContent = view ? streets[view.street] : "No-limit Hold’em";
  byId("table-status").textContent = view ? view.terminated ? outcomeText(view) : client.needsRecovery ? "Reconnecting to your table" : client.busy ? "Bot is acting…" : "Your turn" : "One opponent. A fresh hand. Your move.";
  const total = view?.human_total_bb ?? 0;
  const result = byId("session-result");
  result.replaceChildren(document.createTextNode(`${bb(total)} `));
  const resultUnit = document.createElement("small");
  resultUnit.textContent = "BB";
  result.append(resultUnit);
  result.className = total > 0 ? "positive" : total < 0 ? "negative" : "";
  byId("hands-played").textContent = view?.completed_hands ?? 0;
  renderHistory(view);
  renderControls(view);
}

client.onChange = render;
render();
if (client.sessionId) client.restore();
