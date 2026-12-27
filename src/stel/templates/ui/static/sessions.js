// stel ui sessions page: asks /api/sessions once and draws it. Paths and names
// from transcripts reach the page only as text nodes and attribute values,
// never as markup, and nothing is loaded from another origin.
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var LABELS_UP_TO = 60; // nodes; past this only the selection is labelled
  var ROUNDS = 220;
  var SPACING = 100;
  var SMALLEST = 6; // radius of a session with the fewest tokens, or none recorded
  var LARGEST = 16;
  // What a session did to a file: see `Edit` in session_map.py.
  var DID = {
    overlap: "edited while another session was editing it", edited: "edited",
    untimed: "edited, at a time not recorded", none: "not edited",
    unrecorded: "edits not recorded"
  };
  var map = document.getElementById("map");
  var details = document.getElementById("details");
  var status = document.getElementById("status");
  if (!map) { return; }

  function element(name, text, className) {
    var made = document.createElement(name);
    if (text !== undefined) { made.textContent = text; }
    if (className) { made.className = className; }
    return made;
  }
  function shape(name, attributes) {
    var made = document.createElementNS(SVG, name);
    Object.keys(attributes).forEach(function (key) { made.setAttribute(key, attributes[key]); });
    return made;
  }
  function plural(count, one, many) { return count + " " + (count === 1 ? one : many); }
  function when(iso, short) {
    if (!iso) { return null; }
    var date = new Date(iso);
    var parts = { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" };
    if (!short) { parts.year = "numeric"; }
    return isNaN(date.getTime()) ? null : date.toLocaleString(undefined, parts);
  }

  function number(count) { return count === null ? "not recorded" : count.toLocaleString(); }
  function output(session) { return session.usage ? session.usage.output_tokens : null; }
  function tokens(session) {
    var u = session.usage;
    if (!u) { return [["Tokens", "not recorded"]]; }
    return [["Output tokens", number(u.output_tokens)], ["New input tokens", number(u.new_input_tokens)],
            ["Input tokens read from cache", number(u.cache_read_tokens)]];
  }

  // --- the graph ---------------------------------------------------------

  function build(data) {
    var nodes = [];
    var links = [];
    function add(node) { node.index = nodes.length; node.near = []; nodes.push(node); return node; }
    function link(a, b, kind) {
      links.push({ a: a, b: b, kind: kind });
      a.near.push({ node: b, kind: kind });
      b.near.push({ node: a, kind: kind });
    }
    var most = data.sessions.reduce(function (top, s) { return Math.max(top, output(s) || 0); }, 1);
    var sessions = data.sessions.map(function (s) {
      var place = s.repository ? s.repository.split("/").pop() : s.harness;
      var started = when(s.started_at, true);
      return add({ kind: "session", style: s.harness, session: s,
                   radius: SMALLEST + (LARGEST - SMALLEST) * Math.sqrt((output(s) || 0) / most),
                   label: place + " · " + (started || s.session_id) });
    });
    data.threads.forEach(function (group) {
      var main = group.main === null
        ? add({ kind: "absent", style: "absent", label: "main thread not found",
                id: group.session_group_id })
        : sessions[group.main];
      group.threads.forEach(function (i) { link(sessions[i], main, "thread"); });
    });
    var files = data.files.map(function (f) {
      var node = add({ kind: "file", edits: f.edits, label: f.label,
                       style: f.edits.indexOf("overlap") < 0 ? "file" : "file-overlap" });
      f.sessions.forEach(function (i, at) { link(sessions[i], node, f.edits[at]); });
      return node;
    });
    var context = data.context.map(function (c) {
      var node = add({ kind: "context", context: c, label: c.id.slice(0, 12),
                       style: c.cited_by.length ? "context-cited" : "context-returned" });
      var cited = new Set(c.cited_by);
      c.sessions.forEach(function (i) {
        link(sessions[i], node, cited.has(i) ? "cited" : "returned");
      });
      return node;
    });
    return { nodes: nodes, links: links, files: files, context: context };
  }

  // --- layout: connected shapes by force, the rest in rows beneath ----------

  function layout(graph, done) {
    var linked = graph.nodes.filter(function (n) { return n.near.length; });
    var alone = graph.nodes.filter(function (n) { return !n.near.length; });
    linked.forEach(function (n, i) { // a fixed spiral: the same data draws the same map
      var turn = i * 2.399963;
      var far = SPACING * 0.6 * Math.sqrt(i + 0.5);
      n.x = far * Math.cos(turn);
      n.y = far * Math.sin(turn);
    });
    var round = 0;
    function step() {
      var limit = SPACING * 2 * (1 - round / ROUNDS) + 0.5;
      linked.forEach(function (n) { n.dx = -n.x * 0.06; n.dy = -n.y * 0.06; });
      for (var i = 0; i < linked.length; i += 1) {
        var a = linked[i];
        for (var j = i + 1; j < linked.length; j += 1) {
          var b = linked[j];
          var x = a.x - b.x;
          var y = a.y - b.y;
          var push = (SPACING * SPACING) / Math.max(x * x + y * y, 1);
          a.dx += x * push; a.dy += y * push;
          b.dx -= x * push; b.dy -= y * push;
        }
      }
      graph.links.forEach(function (l) {
        var x = l.a.x - l.b.x;
        var y = l.a.y - l.b.y;
        var pull = Math.sqrt(x * x + y * y) / SPACING;
        l.a.dx -= x * pull; l.a.dy -= y * pull;
        l.b.dx += x * pull; l.b.dy += y * pull;
      });
      linked.forEach(function (n) {
        var size = Math.sqrt(n.dx * n.dx + n.dy * n.dy) || 1;
        var move = Math.min(size, limit) / size;
        n.x += n.dx * move;
        n.y += n.dy * move;
      });
      round += 1;
    }
    function work() { // in slices, so a large map does not freeze the page
      var until = performance.now() + 25;
      while (round < ROUNDS && performance.now() < until) { step(); }
      if (round < ROUNDS) { window.setTimeout(work, 0); return; }
      var box = bounds(linked);
      var columns = Math.max(4, Math.ceil(Math.sqrt(alone.length * 2)));
      var gap = graph.nodes.length <= LABELS_UP_TO ? 170 : 40;
      alone.forEach(function (n, i) {
        n.x = (box.left + box.right) / 2 + ((i % columns) - (columns - 1) / 2) * gap;
        n.y = box.bottom + 70 + Math.floor(i / columns) * 45;
      });
      done();
    }
    work();
  }

  function bounds(nodes) {
    var box = { left: 0, right: 0, top: 0, bottom: 0 };
    nodes.forEach(function (n, i) {
      box.left = i ? Math.min(box.left, n.x) : n.x;
      box.right = i ? Math.max(box.right, n.x) : n.x;
      box.top = i ? Math.min(box.top, n.y) : n.y;
      box.bottom = i ? Math.max(box.bottom, n.y) : n.y;
    });
    return box;
  }

  // --- drawing -------------------------------------------------------------

  var view = { x: 0, y: 0, width: 960, height: 540 };
  function scale() { // map units to one pixel on screen
    var size = map.getBoundingClientRect();
    return Math.max(view.width / (size.width || 960), view.height / (size.height || 540));
  }
  function look() {
    // Labels keep their size on screen until the map is far out.
    map.style.setProperty("--label", 11 * Math.min(scale(), 1.6) + "px");
    map.setAttribute("viewBox", [view.x, view.y, view.width, view.height].join(" "));
  }
  function zoom(factor) {
    view.x += view.width * (1 - factor) / 2;
    view.y += view.height * (1 - factor) / 2;
    view.width *= factor;
    view.height *= factor;
    look();
  }
  function fit(graph) {
    var box = bounds(graph.nodes);
    view.width = Math.max(box.right - box.left + 240, 480);
    view.height = Math.max(box.bottom - box.top + 90, 270);
    view.x = (box.left + box.right - view.width) / 2;
    view.y = (box.top + box.bottom - view.height) / 2;
    look();
  }

  function mark(node) {
    var className = "mark " + node.style;
    if (node.style === "file-overlap") {
      return shape("path", { class: className, d: "M0 -11 L11 9 L-11 9 Z" });
    }
    if (node.kind === "file") {
      return shape("rect", { class: className, x: -6, y: -6, width: 12, height: 12 });
    }
    if (node.kind === "context") {
      return shape("path", { class: className, d: "M0 -8 L8 0 L0 8 L-8 0 Z" });
    }
    return shape("circle", { class: className, r: node.radius || 8 });
  }

  function draw(graph) {
    var always = graph.nodes.length <= LABELS_UP_TO;
    graph.links.forEach(function (l) {
      l.drawn = shape("line", { class: "line " + l.kind, x1: l.a.x, y1: l.a.y, x2: l.b.x, y2: l.b.y });
      map.appendChild(l.drawn);
    });
    graph.nodes.forEach(function (n) {
      var group = shape("g", { class: "node", tabindex: 0, role: "button",
                               transform: "translate(" + n.x + " " + n.y + ")" });
      group.setAttribute("aria-label", kindName(n) + ": " + n.label);
      var title = shape("title", {});
      title.textContent = kindName(n) + ": " + n.label;
      group.appendChild(title);
      group.appendChild(mark(n));
      n.caption = shape("text", { x: 0, y: 13 + (n.radius || 8), "text-anchor": "middle" });
      n.caption.textContent = n.label.length > 32 ? "…" + n.label.slice(-31) : n.label;
      n.caption.style.display = always ? "" : "none";
      group.appendChild(n.caption);
      group.addEventListener("click", function () { choose(graph, n); });
      group.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(graph, n); }
      });
      n.drawn = group;
      map.appendChild(group);
    });
  }

  function kindName(node) {
    return { session: "Session", absent: "Session", file: "File", context: "Context" }[node.kind];
  }

  // --- selection -----------------------------------------------------------

  function choose(graph, node) {
    var always = graph.nodes.length <= LABELS_UP_TO;
    var shown = new Set([node]);
    node.near.forEach(function (n) { shown.add(n.node); });
    graph.nodes.forEach(function (n) {
      n.drawn.classList.toggle("dim", !shown.has(n));
      n.drawn.classList.toggle("chosen", n === node);
      n.caption.style.display = always || shown.has(n) ? "" : "none";
    });
    graph.links.forEach(function (l) {
      l.drawn.classList.toggle("dim", l.a !== node && l.b !== node);
    });
    describe(graph, node);
  }
  function clear(graph) {
    var always = graph.nodes.length <= LABELS_UP_TO;
    graph.nodes.forEach(function (n) {
      n.drawn.classList.remove("dim", "chosen");
      n.caption.style.display = always ? "" : "none";
    });
    graph.links.forEach(function (l) { l.drawn.classList.remove("dim"); });
    details.replaceChildren(element("p", "Nothing selected.", "muted"));
  }

  function facts(node) {
    if (node.kind === "session") {
      var s = node.session;
      return [["Harness", s.harness], ["Session id", s.session_id],
              ["Repository", s.repository || "not known"], ["Started", when(s.started_at) || "not recorded"],
              ["Last activity", when(s.ended_at) || "not recorded"], ["Exchanges", String(s.exchanges)],
              ["Language models", s.models ? s.models.join(", ") : "not recorded"]].concat(tokens(s));
    }
    if (node.kind === "file") { return [["Edited at the same time", together(node.edits)]]; }
    if (node.kind === "absent") { return [["Shared session id", node.id]]; }
    if (node.kind === "context") {
      var c = node.context;
      return [["Context id", c.id], ["Model", c.models.join(", ") || "not recorded"],
              ["Scope", c.scopes.join(", ")]];
    }
    return [];
  }

  function editors(edits) {
    var count = edits.filter(function (e) { return e !== "none" && e !== "unrecorded"; }).length;
    var unknown = edits.filter(function (e) { return e === "unrecorded"; }).length;
    return count + (unknown ? " (" + unknown + " not recorded)" : "");
  }
  function together(edits) {
    if (edits.indexOf("overlap") >= 0) { return "yes"; }
    var unsure = edits.indexOf("untimed") >= 0 || edits.indexOf("unrecorded") >= 0;
    var possible = edits.filter(function (e) { return e !== "none"; }).length;
    return unsure && possible > 1 ? "not known" : "no";
  }

  function picker(graph, node) {
    var button = element("button", node.label, "pick");
    button.type = "button";
    button.addEventListener("click", function () { choose(graph, node); });
    return button;
  }

  function describe(graph, node) {
    var heading = element("h3", kindName(node) + ": " + node.label);
    var table = element("table");
    facts(node).forEach(function (fact) {
      var row = element("tr");
      row.appendChild(element("th", fact[0]));
      row.appendChild(element("td", fact[1]));
      table.appendChild(row);
    });
    var list = element("ul");
    var relation = { thread: " (same session)", cited: " (cited)", returned: " (returned, not cited)" };
    node.near.forEach(function (n) {
      var item = element("li");
      item.appendChild(picker(graph, n.node));
      item.appendChild(document.createTextNode(relation[n.kind] || " (" + DID[n.kind] + ")"));
      list.appendChild(item);
    });
    details.replaceChildren(heading);
    if (table.childNodes.length) { details.appendChild(table); }
    details.appendChild(node.near.length ? list
      : element("p", "Shares no file or context with another session shown.", "muted"));
  }

  // --- tables and notices ----------------------------------------------------

  function tabulate(id, headings, rows, none) {
    var place = document.getElementById(id);
    if (!rows.length) { place.replaceChildren(element("p", none, "muted")); return; }
    var table = element("table");
    var head = element("tr");
    headings.forEach(function (h) { head.appendChild(element("th", h)); });
    var thead = element("thead");
    thead.appendChild(head);
    table.appendChild(thead);
    var body = element("tbody");
    rows.forEach(function (cells) {
      var row = element("tr");
      cells.forEach(function (cell) {
        var td = element("td");
        td.append(cell);
        row.appendChild(td);
      });
      body.appendChild(row);
    });
    table.appendChild(body);
    place.replaceChildren(table);
  }

  function notices(data) {
    var why = {
      linked: "a link, which stel does not follow", too_large: "too large to read here",
      unreadable: "could not be opened", invalid: "not a transcript/v1 document this version reads",
      duplicate: "a second copy of a session already shown"
    };
    var lines = [];
    var total = 0;
    var reasons = [];
    Object.keys(why).forEach(function (reason) {
      var count = data.skipped[reason];
      total += count;
      if (count) { reasons.push(count + " " + why[reason]); }
    });
    if (total) { lines.push("Skipped " + plural(total, "document", "documents") + ": " + reasons.join("; ") + "."); }
    if (data.older_documents) {
      lines.push(plural(data.older_documents, "older document was", "older documents were") +
        " not read: this page reads the newest ones only.");
    }
    if (data.omitted.files) { lines.push(plural(data.omitted.files, "more shared file is", "more shared files are") + " not drawn."); }
    if (data.omitted.context) { lines.push(plural(data.omitted.context, "more shared context record is", "more shared context records are") + " not drawn."); }
    var uncounted = data.sessions.filter(function (s) { return output(s) === null; }).length;
    if (uncounted) {
      lines.push(plural(uncounted, "session or thread has", "sessions and threads have") +
        " no output token count recorded, and " + (uncounted === 1 ? "is" : "are") + " drawn at the smallest size.");
    }
    document.getElementById("notices").replaceChildren.apply(
      document.getElementById("notices"), lines.map(function (line) { return element("li", line); }));
  }

  function show(data) {
    notices(data);
    if (!data.sessions.length) {
      status.textContent = "No session to show. Run stel transcripts sync with --out set to this directory, then reload.";
      return;
    }
    var graph = build(data);
    var summary = plural(data.sessions.length, "session or thread", "sessions and threads") + ", " +
      plural(data.files.length, "shared file", "shared files") + ", " +
      plural(data.context.length, "shared context record", "shared context records") + ".";
    status.textContent = summary + " Drawing…";
    tabulate("files", ["File", "Sessions and threads", "Edited by", "Edited at the same time"], graph.files.map(function (n) {
      return [picker(graph, n), String(n.near.length), editors(n.edits), together(n.edits)];
    }), "No file was touched by more than one session.");
    tabulate("context", ["Context id", "Model", "Scope", "Sessions and threads", "Cited by"],
      graph.context.map(function (n) {
        return [picker(graph, n), n.context.models.join(", ") || "not recorded",
                n.context.scopes.join(", "), String(n.near.length), String(n.context.cited_by.length)];
      }), "No context record was retrieved by more than one session.");
    layout(graph, function () {
      document.getElementById("drawn").hidden = false;
      draw(graph);
      fit(graph);
      status.textContent = summary;
      document.getElementById("zoom-in").addEventListener("click", function () { zoom(0.75); });
      document.getElementById("zoom-out").addEventListener("click", function () { zoom(1 / 0.75); });
      document.getElementById("fit").addEventListener("click", function () { clear(graph); fit(graph); });
    });
  }

  var held = null;
  map.addEventListener("pointerdown", function (event) { held = { x: event.clientX, y: event.clientY }; });
  window.addEventListener("pointerup", function () { held = null; });
  window.addEventListener("pointermove", function (event) {
    if (!held) { return; }
    view.x -= (event.clientX - held.x) * scale();
    view.y -= (event.clientY - held.y) * scale();
    held = { x: event.clientX, y: event.clientY };
    look();
  });

  fetch("/api/sessions", { cache: "no-store" })
    .then(function (response) {
      return response.json().then(function (body) {
        if (!response.ok) { throw new Error(body.error.message); }
        return body;
      });
    })
    .then(show)
    .catch(function (error) { status.textContent = "The sessions could not be read: " + error.message; });
})();
