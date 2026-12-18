# Vendored third-party asset

`3d-force-graph.min.js` — the rendering library for the concept-cloud
visualization (issue #255). It is vendored (rather than loaded from a CDN) so a
generated artifact is a single self-contained file that renders offline in any
browser.

- **Package:** `3d-force-graph` (bundles three.js)
- **Version:** 1.80.0
- **Upstream:** https://github.com/vasturiano/3d-force-graph
- **License:** MIT © Vasco Asturiano (https://github.com/vasturiano/3d-force-graph/blob/master/LICENSE)

## Regenerating / upgrading

```bash
curl -sL "https://unpkg.com/3d-force-graph@<version>/dist/3d-force-graph.min.js" \
  -o 3d-force-graph.min.js
```

The artifact renderer inlines this file at render time; the generated HTML also
carries a CDN fallback loader for the case the vendored copy is stripped.

## three.js (`three.min.js`, `three.LICENSE`)

- **Package:** `three` 0.179.1 (3d-force-graph 1.80.0 peers `three >=0.179`).
- **Why:** the 3d-force-graph build above uses `window.THREE` when present and
  otherwise falls back to a minimal subset with no sprites, so star glow,
  labels and fog only exist when this file is inlined first. three.js stopped
  shipping a global build at r160, so this one is bundled from the module build.
- **Regenerating:**

  ```bash
  npm pack three@0.179.1          # check the tarball against `npm view three@0.179.1 dist.integrity`
  tar -xzf three-0.179.1.tgz
  echo "export * from './package/build/three.module.min.js';" > entry.js
  npx esbuild@0.25.9 entry.js --bundle --minify --format=iife \
    --global-name=THREE --legal-comments=none --outfile=three.min.js
  ```

- **Integrity:** the 0.179.1 tarball matched the registry's
  `sha512-5y/elSIQbrvKOISxpwXCR4sQqHtGiOI+MKLc3SsBdDXA2hz3Mdp3X59aUp8DyybMa34aeBwbFTpdoLJaUDEWSw==`.
- **License:** MIT (c) three.js authors (`three.LICENSE`).
