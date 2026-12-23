#!/bin/sh
# Build the docs site on Vercel (issue #1031, ADR-0080). Vercel runs
# `install`, then `build`, from vercel.json; its build image has no uv.
#
# The build is the docs workflow's (.github/workflows/docs.yml), with one
# difference: the site is served from the root of the Vercel domain rather
# than from /constellations/, so staging writes mkdocs.site.yml with that
# site_url and Zensical builds from it.
set -eu

# Pinned, so a Vercel build never resolves differently from one run by hand.
UV_VERSION=0.11.26
UV_DIR="${HOME}/.local/bin"
UV="${UV_DIR}/uv"

case "${1:-}" in
install)
    if [ ! -x "$UV" ]; then
        curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" |
            env UV_INSTALL_DIR="$UV_DIR" INSTALLER_NO_MODIFY_PATH=1 sh
    fi
    "$UV" sync --only-group docs --locked --python 3.12
    ;;
build)
    # Set by Vercel to the production domain, previews included, so every
    # deployment's canonical links and sitemap name the production site.
    : "${VERCEL_PROJECT_PRODUCTION_URL:?is set by Vercel: export the domain to build elsewhere}"
    "$UV" run --no-sync python scripts/docs_site.py \
        --site-url "https://${VERCEL_PROJECT_PRODUCTION_URL}/"
    "$UV" run --no-sync zensical build --strict --config-file mkdocs.site.yml
    ;;
*)
    echo "usage: $0 install|build" >&2
    exit 2
    ;;
esac
