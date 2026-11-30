const POLL_MS = 3000;

function csrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  return meta ? meta.content : "";
}

function showFormError(message) {
  const slot = document.querySelector("#form-error");
  if (slot) slot.textContent = message;
}

async function submitForm(form) {
  const action = form.dataset.action;
  const headers = { "x-csrf-token": csrfToken() };
  let method = "POST";
  let body;
  if (action === "delete") {
    method = "DELETE";
  } else if (action === "github") {
    headers["content-type"] = "application/json";
    body = JSON.stringify({ url: new FormData(form).get("url") });
  } else if (action === "upload") {
    body = new FormData(form);
  }
  const response = await fetch(form.action, { method, headers, body });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    showFormError(data.message || "The request failed.");
    return;
  }
  if (action === "logout") window.location.assign("/");
  else window.location.reload();
}

function numberOrNull(value) {
  if (!String(value).trim()) return null;
  const number = Number(value);
  return Number.isInteger(number) ? number : null;
}

async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      let name = "message";
      const data = [];
      for (const line of part.split("\n")) {
        if (line.startsWith("event:")) name = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trim());
      }
      if (data.length) onEvent(name, JSON.parse(data.join("\n")));
    }
  }
}

function scrollChat() {
  const chat = document.querySelector("#chat");
  if (chat) chat.scrollTop = chat.scrollHeight;
}

function keepAnswer() {
  const final = document.querySelector("#final");
  const stream = document.querySelector("#stream");
  if (!final || !stream || !final.childNodes.length) return;
  const kept = document.createElement("div");
  kept.className = "bubble assistant";
  while (final.firstChild) kept.appendChild(final.firstChild);
  stream.before(kept);
}

async function ask(form) {
  const stream = document.querySelector("#stream");
  const final = document.querySelector("#final");
  const chat = document.querySelector("#chat");
  const button = form.querySelector("button");
  const question = String(new FormData(form).get("question") || "");
  keepAnswer();
  const mine = document.createElement("div");
  mine.className = "bubble user";
  mine.textContent = question;
  if (chat && stream) chat.insertBefore(mine, stream);
  const empty = document.querySelector(".empty-chat");
  if (empty) empty.remove();
  stream.hidden = false;
  stream.textContent = "";
  stream.className = "bubble assistant stream";
  final.replaceChildren();
  button.disabled = true;
  form.querySelector("#question").value = "";
  const targetPath = String(new FormData(form).get("target_path") || "").trim();
  const body = {
    question,
    target_path: targetPath || null,
    target_start_line: numberOrNull(new FormData(form).get("target_start_line")),
    target_end_line: numberOrNull(new FormData(form).get("target_end_line")),
  };
  scrollChat();
  try {
    const response = await fetch(form.action, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-csrf-token": csrfToken(),
        accept: "text/event-stream",
      },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      stream.textContent = data.message || "The question was not answered.";
      stream.className = "bubble assistant answer-failed";
      return;
    }
    let complete = false;
    let draft = "";
    await readEvents(response, (name, data) => {
      if (name === "token") {
        draft += data.text || "";
        const prefix = draft.trimStart();
        const hidden = "INSUFFICIENT_EVIDENCE".startsWith(prefix) || prefix.startsWith("INSUFFICIENT_EVIDENCE");
        stream.textContent = "Generating answer…" + (hidden ? "" : "\n" + draft);
        scrollChat();
      } else if (name === "error") {
        complete = true;
        stream.textContent = data.display_message || "The request failed.";
        stream.className = "bubble assistant answer-failed";
        final.replaceChildren();
      } else if (name === "final") {
        complete = true;
        stream.hidden = true;
        stream.textContent = "";
        final.innerHTML = data.html || "";
        scrollChat();
      }
    });
    if (!complete) throw new Error("Stream interrupted");
  } catch {
    stream.textContent = "The request failed.";
    stream.className = "bubble assistant answer-failed";
  } finally {
    button.disabled = form.dataset.ready !== "true";
  }
}

document.addEventListener("submit", (event) => {
  const form = event.target;
  if (!(form instanceof HTMLFormElement) || !form.dataset.action) return;
  event.preventDefault();
  if (form.dataset.confirm && !window.confirm(form.dataset.confirm)) return;
  const pending = form.dataset.action === "ask" ? ask(form) : submitForm(form);
  pending.catch(() => showFormError("The request failed."));
});

async function pollSources() {
  const rows = document.querySelectorAll("[data-poll]");
  for (const row of rows) {
    const response = await fetch("/sources/" + row.dataset.poll, {
      headers: { accept: "application/json" },
    });
    if (!response.ok) continue;
    const data = await response.json();
    const stage = row.querySelector("[data-field='stage']");
    if (stage) stage.textContent = data.stage || "—";
    const status = row.querySelector("[data-field='status']");
    if (status) status.textContent = data.status;
    if (
      (data.status === "ready" || data.status === "failed") &&
      row.dataset.status !== data.status
    ) {
      window.location.reload();
      return;
    }
    row.dataset.status = data.status;
  }
}

setInterval(pollSources, POLL_MS);
