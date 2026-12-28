import "./art.js";

const $ = (selector) => document.querySelector(selector);
function node(tag, text = "", className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  return el;
}
function empty(container, title, detail, action, click) {
  const box = node("div", "", "empty"),
    button = node("button", action, "primary");
  button.onclick = click;
  box.append(node("h2", title), node("p", detail), button);
  container.replaceChildren(box);
}
function notice(message, dismiss = true) {
  $("#notice span").textContent = message;
  $("#notice button").hidden = !dismiss;
  $("#notice").hidden = !message;
}
$("#notice button").onclick = () => notice("");
let key = "",
  browsing = false,
  page = "",
  pending;
const recent = [];
function connected(action) {
  if (key) return action();
  pending = action;
  $("#authError").textContent = "";
  $("#login").showModal();
}
$("#connect").onclick = () => {
  if (key) {
    $("#question").value = "";
    filter.value = "";
    location.reload();
  } else connected(() => {});
};
$("#cancel").onclick = () => $("#login").close();
let login;
$("#login").onclose = () => {
  login?.abort();
  $("#key").value = "";
};
$("#credentials").onsubmit = async (e) => {
  e.preventDefault();
  const value = $("#key").value.trim();
  const submit = $("#credentials .primary");
  submit.disabled = true;
  login = new AbortController();
  try {
    const res = await fetch("/session", {
      headers: { "X-API-Key": value },
      signal: login.signal,
      redirect: "error",
    });
    if (!res.ok) throw Error();
    const session = await res.json();
    key = value;
    browsing = session.library;
    $("#connect span").textContent = "Disconnect";
    $("#connect").setAttribute("aria-label", "Disconnect");
    $("#login").close();
  } catch (err) {
    if (!login.signal.aborted)
      $("#authError").textContent = "Could not connect. Check the key and server.";
    return;
  } finally {
    submit.disabled = false;
  }
  if (page === "library") load();
  pending();
};
async function request(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { ...options.headers, "X-API-Key": key },
    redirect: "error",
    cache: "no-store",
  });
  if (!res.ok)
    throw new Error(
      {
        401: "Disconnect and check your API key.",
        413: "PDF exceeds 50 MiB.",
        415: "Select a valid PDF.",
        429: "Upload queue full. Try again shortly.",
      }[res.status] || "Request failed. Please try again.",
    );
  return res;
}

// One optimistic upload at a time; a queued job is never presented as indexed.
const choose = () => connected(() => $("#file").click());
$("#upload").onclick = $("#attach").onclick = choose;
$("#file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (file.size > 50 * 1024 * 1024) return notice("PDF exceeds 50 MiB.");
  $("#attach").disabled = $("#upload").disabled = true;
  const data = new FormData();
  const pendingFile = $("#pending");
  pendingFile.textContent = "Uploading · " + file.name;
  pendingFile.hidden = false;
  data.append("file", file);
  let accepted = false;
  notice("Uploading " + file.name + "…", false);
  try {
    let job = await (await request("/ingest", { method: "POST", body: data })).json();
    accepted = true;
    pendingFile.textContent = "Indexing · " + file.name;
    notice("Indexing " + file.name + "…", false);
    while (["queued", "running"].includes(job.status)) {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      job = await (await request("/ingest/" + job.job_id)).json();
    }
    if (job.status !== "ready") {
      notice("Indexing failed. Check the PDF and retry.");
      return;
    }
    notice(file.name + " is ready.");
    if (page === "library") load();
  } catch (err) {
    notice(
      accepted
        ? "Job status unavailable. Check the library before retrying."
        : "Upload failed. " + err.message,
    );
  } finally {
    pendingFile.hidden = true;
    pendingFile.textContent = "";
    $("#attach").disabled = $("#upload").disabled = false;
  }
};

// Never put the key into a URL. Fetch just the variant required by this slot.
const urls = new Map();
const observer = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (!isIntersecting || !target.isConnected) continue;
    observer.unobserve(target);
    const { doc, number } = target.dataset;
    const pixels = target.clientWidth * devicePixelRatio;
    const size = pixels <= 320 ? "small" : pixels <= 720 ? "medium" : "large";
    const controller = new AbortController();
    urls.set(target, { controller });
    request("/documents/" + doc + "/pages/" + number + "/preview?size=" + size, {
      signal: controller.signal,
    })
      .then((res) => res.blob())
      .then((blob) => {
        if (controller.signal.aborted) return;
        const url = URL.createObjectURL(blob);
        urls.get(target).url = url;
        target.src = url;
      })
      .catch(() => {
        if (!controller.signal.aborted) target.alt = "Preview unavailable";
      });
  }
});
function release(container) {
  for (const img of container.querySelectorAll("img")) {
    observer.unobserve(img);
    const entry = urls.get(img);
    entry?.controller.abort();
    if (entry?.url) URL.revokeObjectURL(entry.url);
    urls.delete(img);
  }
}
function image(doc, number) {
  const img = node("img");
  img.loading = "lazy";
  img.decoding = "async";
  img.width = 320;
  img.height = 440;
  img.alt = "";
  img.dataset.doc = doc.id;
  img.dataset.number = number;
  observer.observe(img);
  return img;
}
function read(doc, number = 1) {
  release($("#paper"));
  $("#filename").textContent = doc.filename;
  $("#paper").replaceChildren(image(doc, number));
  $("#number").textContent = number + " / " + doc.pages;
  $("#back").disabled = number <= 1;
  $("#forward").disabled = number >= doc.pages;
  $("#back").onclick = () => read(doc, number - 1);
  $("#forward").onclick = () => read(doc, number + 1);
  if (!$("#reader").open) $("#reader").showModal();
}
$("#close").onclick = () => $("#reader").close();
$("#reader").onclose = () => release($("#paper"));

const grid = $("#grid"),
  filter = $("#filter");
let timer, listing;
function cancelList() {
  clearTimeout(timer);
  listing?.abort();
  release(grid);
  grid.removeAttribute("aria-busy");
}
function card(doc) {
  const button = node(doc ? "button" : "div", "", "card");
  const frame = node("div", "", "preview");
  if (doc) {
    frame.append(image(doc, 1));
    button.onclick = () => read(doc);
    button.title = doc.filename;
    button.append(
      frame,
      node("strong", doc.filename),
      node("small", doc.pages + (doc.pages === 1 ? " page" : " pages")),
    );
  } else {
    button.setAttribute("aria-hidden", "true");
    frame.classList.add("skeleton");
    button.append(frame, node("span", "", "skeleton"), node("span", "", "skeleton"));
  }
  return button;
}
function load(cursors = [], delay = 0) {
  cancelList();
  $("#pager").hidden = true;
  filter.hidden = !browsing;
  if (!key)
    return empty(
      grid,
      "Connect your library",
      "Use the API key for this workspace.",
      "Connect",
      () => connected(() => {}),
    );
  if (!browsing)
    return empty(
      grid,
      "Browsing is off",
      "This workspace allows questions without exposing full pages.",
      "Ask a question",
      () => (location.hash = "ask"),
    );
  listing = new AbortController();
  const { signal } = listing;
  const params = new URLSearchParams({ q: filter.value.trim() });
  if (cursors.length) params.set("after", cursors.at(-1));
  grid.replaceChildren(...Array.from({ length: 12 }, () => card()));
  grid.setAttribute("aria-busy", "true");
  timer = setTimeout(async () => {
    try {
      const data = await (await request("/documents?" + params, { signal })).json();
      if (signal.aborted) return;
      if (!data.items.length) {
        if (filter.value.trim() || cursors.length)
          return empty(grid, "No matches", "Try another filename.", "Clear search", () => {
            filter.value = "";
            load();
            filter.focus();
          });
        return empty(
          grid,
          "No documents yet",
          "Upload a PDF to start asking questions.",
          "Upload PDF",
          () => $("#upload").click(),
        );
      }
      grid.replaceChildren(...data.items.map(card));
      $("#pager").hidden = !cursors.length && !data.next_cursor;
      $("#pager span").textContent = "Page " + (cursors.length + 1);
      $("#prev").disabled = !cursors.length;
      $("#next").disabled = !data.next_cursor;
      $("#prev").onclick = () => {
        load(cursors.slice(0, -1));
        window.scrollTo(0, 0);
      };
      $("#next").onclick = () => {
        load([...cursors, data.next_cursor]);
        window.scrollTo(0, 0);
      };
    } catch (err) {
      if (!signal.aborted)
        empty(grid, "Library unavailable", err.message, "Retry", () => load(cursors));
    } finally {
      if (!signal.aborted) grid.removeAttribute("aria-busy");
    }
  }, delay);
}
filter.oninput = () => load([], 300);

const question = $("#question"),
  answer = $("#answer");
let query;
$("#stop").onclick = () => query?.abort();
function prompt(text) {
  location.hash = "ask";
  question.value = text;
  question.focus();
}
for (const suggestion of document.querySelectorAll("[data-prompt]")) {
  suggestion.onclick = () => prompt(suggestion.dataset.prompt);
}
question.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("#composer").requestSubmit();
  }
};
$("#composer").onsubmit = (e) => {
  e.preventDefault();
  const text = question.value.trim();
  if (text) connected(() => ask(text));
};

// The service emits one JSON data line per event. Split only complete SSE frames,
// not transport chunks, and never render a partial answer after an error.
async function ask(text) {
  query?.abort();
  query = new AbortController();
  const { signal } = query;
  $("#send").hidden = true;
  $("#stop").hidden = false;
  answer.hidden = false;
  answer.replaceChildren(
    node("strong", "Checking your documents…"),
    node("span", "", "skeleton"),
    node("span", "", "skeleton"),
  );
  const refs = new Map();
  let body = "",
    buffer = "",
    done;
  try {
    const res = await request("/query/stream", {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: text }),
    });
    const stream = res.body.pipeThrough(new TextDecoderStream()).getReader();
    while (!done) {
      const chunk = await stream.read();
      if (signal.aborted) return;
      if (chunk.done) throw Error("Connection interrupted. Try again.");
      const frames = (buffer + chunk.value).split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const type = frame.match(/^event: (.+)$/m)?.[1];
        if (!type) continue;
        const data = JSON.parse(frame.match(/^data: (.+)$/m)[1]);
        if (type === "error") throw Error("Query failed. Try again.");
        if (type === "citation") refs.set(data.claim, { ...data.source });
        if (type === "nli") refs.get(data.claim).score = data.entailment;
        if (type === "graph_path") refs.get(data.claim).edges = data.edges;
        if (type === "token") body += data.text;
        if (type === "done") done = data;
      }
    }
    stream.releaseLock();
    if (done.status !== "verified") {
      answer.replaceChildren(
        node("strong", "Not enough verified evidence"),
        node("p", "Try a narrower question or upload another source."),
      );
      return;
    }
    for (const [i, ref] of refs)
      body = body.replace("[" + ref.doc_id + ":" + ref.page + "]", "[" + i + "]");
    answer.replaceChildren(node("strong", "Verified answer"), node("p", body));
    for (const [i, ref] of refs) {
      answer.append(
        node(
          "small",
          "[" + i + "] " + ref.filename + " · Page " + ref.page + " · NLI " + ref.score.toFixed(2),
        ),
      );
      if (ref.edges?.length)
        answer.append(
          node(
            "small",
            "Graph context: " +
              ref.edges.map((e) => [e.subject, e.predicate, e.object].join(" ")).join("; "),
          ),
        );
    }
    if (done.unavailable.length)
      answer.append(node("small", "Unavailable: " + done.unavailable.join(", ")));
    recent.unshift(text);
    recent.splice(30);
  } catch (err) {
    if (!signal.aborted) answer.replaceChildren(node("p", err.message));
  } finally {
    if (query.signal === signal) {
      $("#send").hidden = false;
      $("#stop").hidden = true;
      if (signal.aborted) answer.hidden = true;
    }
  }
}

function historyView() {
  $("#clear").hidden = !recent.length;
  if (!recent.length)
    return empty(
      $("#recent"),
      "No questions yet",
      "Verified questions appear here for this tab only.",
      "Ask a question",
      () => prompt(""),
    );
  $("#recent").replaceChildren(
    ...recent.map((text) => {
      const button = node("button", text, "row");
      button.onclick = () => {
        answer.hidden = true;
        prompt(text);
      };
      return button;
    }),
  );
}
$("#clear").onclick = () => {
  recent.length = 0;
  historyView();
};
$("#sources").onclick = () => (location.hash = "library");
function navigate() {
  cancelList();
  query?.abort();
  page = ["library", "history"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "ask";
  for (const section of document.querySelectorAll("main section"))
    section.hidden = section.id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (page === "library") load();
  if (page === "history") historyView();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
navigate();
