# Deploying the explorer (lab-internal)

User decision 2026-12-11: hosted on the lab web server for the team, behind one shared password (basic auth), not
indexed. The page shows crops and whole frames from family homes (children included), so it must stay behind the
password: never a public link, never Pages.

The server, login, paths, and the update and take-down commands are in `deploy/DEPLOY_PRIVATE.md` (git-ignored; kept
next to this file on ccn2). `deploy/make_bundle.sh` packs the page and the payload for upload.
