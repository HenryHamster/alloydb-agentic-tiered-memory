import os

import google.auth
import psycopg2
from google.auth.transport.requests import Request

# Database connection settings from environment variables. Valkey is used only by the
# original codelab modules kept for baseline comparisons (install the `codelab` extra).
DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER")

VALKEY_HOST = os.getenv("VALKEY_HOST", "127.0.0.1")
VALKEY_PORT = int(os.getenv("VALKEY_PORT", "6379"))


def get_db_connection(*, credentials=None):
    """Use managed IAM by default, or explicit PostgreSQL connection settings."""
    # ADC uses the attached VM identity when no local credentials were configured.
    # The developer worker passes Compute Engine credentials explicitly, so a user's
    # local connection settings or ADC cannot replace its service identity.
    if credentials is None:
        dsn = os.getenv("DB_DSN")
        password = os.getenv("DB_PASSWORD")
        if dsn and password:
            raise ValueError("Set only one of DB_DSN and DB_PASSWORD")
        if dsn or password:
            return _connect_postgres(dsn, password)
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    if not credentials.valid:
        credentials.refresh(Request())
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=credentials.token,
        sslmode="require",
        connect_timeout=20,
    )


def _connect_postgres(dsn, password):
    if dsn:
        try:
            settings = psycopg2.extensions.parse_dsn(dsn)
        except psycopg2.ProgrammingError:
            raise ValueError("DB_DSN is not a valid PostgreSQL connection string") from None
    else:
        settings = dict(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=password)
    settings["sslmode"] = os.getenv("DB_SSLMODE") or settings.get("sslmode", "require")
    settings.setdefault("connect_timeout", 20)
    return psycopg2.connect(**settings)


def get_valkey_client():
    import redis  # codelab extra; the memory system itself has no Valkey

    return redis.Redis(
        host=VALKEY_HOST, port=VALKEY_PORT, db=0, socket_timeout=5.0, socket_connect_timeout=5.0
    )


if __name__ == "__main__":
    print(f"Database endpoint settings: {DB_HOST}:{DB_PORT}; Valkey: {VALKEY_HOST}:{VALKEY_PORT}")
    print("Database and Valkey connection client modules loaded successfully.")
