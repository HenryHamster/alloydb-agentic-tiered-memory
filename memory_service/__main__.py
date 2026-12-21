"""Run the memory service: python -m memory_service [--host 0.0.0.0] [--port 8765]

Environment: DB_* (see db_clients.py), PROJECT_ID, REGION, GENAI_LOCATION, LLM_PROVIDER,
LLM_MODEL, MEMORY_MAINTENANCE_MODEL, MEMORY_SERVICE_TOKEN, MEMORY_DEFAULT_NAME,
MEMORY_IDLE_SECONDS, GOOGLE_APPLICATION_CREDENTIALS.
"""

import argparse
import logging
import os
import sys
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tiered memory service")
    parser.add_argument("--host", default=os.getenv("MEMORY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MEMORY_PORT", "8765")))
    parser.add_argument("--migrate-only", action="store_true")
    parser.add_argument(
        "--requeue-failed", action="store_true", help="put failed turns back in the queue and exit"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=os.getenv("MEMORY_LOG_LEVEL", "INFO"),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("memory_service")

    import psycopg2
    import uvicorn

    from memory_service.app import build_service_from_env, create_app
    from memory_service.core import migrate

    service = build_service_from_env()
    # The database may still be starting (docker compose brings both up together).
    for attempt in range(60):
        try:
            applied = migrate(service.connect)
            break
        except psycopg2.OperationalError as error:
            if attempt == 59:
                raise
            log.info("Waiting for the database: %s", str(error).strip())
            time.sleep(2)
    if applied:
        log.info("Applied schema: %s", ", ".join(applied))
    if args.requeue_failed:
        log.info("Requeued %d failed turns", service.requeue_failed())
        return
    if args.migrate_only:
        return
    token = os.getenv("MEMORY_SERVICE_TOKEN", "").strip() or None
    if not token and args.host not in ("127.0.0.1", "localhost"):
        log.warning("MEMORY_SERVICE_TOKEN is not set; anyone who can reach this port can use it")
    requeued = service.requeue_failed()  # e.g. turns that failed during a long outage
    if requeued:
        log.info("Requeued %d failed turns", requeued)
    service.start()
    try:
        uvicorn.run(
            create_app(service, token=token, default_memory=os.getenv("MEMORY_DEFAULT_NAME")),
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    finally:
        service.stop()


if __name__ == "__main__":
    main()
