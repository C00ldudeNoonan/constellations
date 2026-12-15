// stel ui: reload the page when an artifact under target/ changes.
// Polls /api/status; no dependency, nothing loaded from another origin.
(function () {
  "use strict";
  var meta = document.querySelector('meta[name="stel-ui-token"]');
  if (!meta) { return; }
  var seen = meta.getAttribute("content");
  var INTERVAL_MS = 2000;
  function poll() {
    fetch("/api/status", { cache: "no-store" })
      .then(function (response) { return response.ok ? response.json() : null; })
      .then(function (body) {
        if (body && body.token && body.token !== seen) {
          window.location.reload();
        }
      })
      .catch(function () { /* server stopped or unreachable: keep the page as it is */ });
  }
  window.setInterval(poll, INTERVAL_MS);
})();
