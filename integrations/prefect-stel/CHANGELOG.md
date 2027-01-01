# Changelog

## Unreleased

- First version (constellations#1126, ALE-1270; ADR-0096): `StelProject`,
  `build_stel`, `StelBuildConfig`, `StelBuildError` and `StelRefreshError`.
  Reads `run_results` `schema_version: 2` and `manifest_version` 6 and 7.
- `revoke_stel` and `StelRevokeError`: run `stel revoke` from a flow, under the
  concurrency limit of the builds, and refresh what it changed. Needs `target` on the
  `StelProject`. Reads the `stel revoke` result `schema_version: 1`.
