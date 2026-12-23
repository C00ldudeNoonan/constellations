// stel ui live run page, and a kept run that may still be going: refetch this
// page and swap in its body every two seconds. The server renders and escapes; nothing here builds markup from
// event data, and nothing is loaded from another origin.
(function () {
  "use strict";
  var INTERVAL_MS = 2000;
  function poll() {
    fetch(window.location.pathname, { cache: "no-store" })
      .then(function (response) { return response.ok ? response.text() : null; })
      .then(function (html) {
        if (html === null) { return; }
        var next = new DOMParser().parseFromString(html, "text/html").getElementById("live");
        var current = document.getElementById("live");
        if (next && current) { current.replaceWith(next); }
      })
      .catch(function () { /* server stopped or unreachable: keep the page as it is */ })
      .then(function () { window.setTimeout(poll, INTERVAL_MS); });
  }
  window.setTimeout(poll, INTERVAL_MS);
})();
