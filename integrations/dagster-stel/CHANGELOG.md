# Changelog

## Unreleased

- First version (constellations#1113, ALE-1269; ADR-0096): `StelProject`,
  `build_stel_assets`, `build_stel_downstream_sensor` and `StelBuildConfig`.
  Reads `run_results` `schema_version: 2` and `manifest_version` 6 and 7.
- `build_stel_revoke_job`: a job that runs `stel revoke`, in the pool of the builds.
  The downstream sensor refreshes what it changed. Needs `target` on the
  `StelProject`. Reads the `stel revoke` result `schema_version: 1`.
