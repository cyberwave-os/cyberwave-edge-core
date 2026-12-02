# Minimal stub image used by the worker-lifecycle real-Docker integration
# tests (CYB-2139). Edge Core's ``_run_container`` passes no CMD/entrypoint,
# so the image's default CMD must be long-running on its own. ``alpine:3.20``
# alone exits immediately when ``docker run --detach`` is used; this layer
# keeps the fixture running and handles Docker's SIGTERM. A bare sleep as
# PID 1 ignores SIGTERM and burns the entire grace period on every stop.
FROM alpine:3.20
CMD ["sh", "-c", "trap 'exit 0' TERM; while :; do sleep 1; done"]
