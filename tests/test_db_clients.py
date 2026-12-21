from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import db_clients


@pytest.fixture
def connections(monkeypatch):
    for name in ("DB_DSN", "DB_PASSWORD", "DB_SSLMODE"):
        monkeypatch.delenv(name, raising=False)
    connect = Mock()
    refresh = Mock()
    credentials = SimpleNamespace(valid=False, token="iam-token", refresh=refresh)
    adc = Mock(return_value=(credentials, None))
    monkeypatch.setattr(db_clients.psycopg2, "connect", connect)
    monkeypatch.setattr(db_clients.google.auth, "default", adc)
    return connect, adc, credentials


def test_managed_connection_uses_adc_and_requires_tls(connections):
    connect, adc, credentials = connections

    assert db_clients.get_db_connection() is connect.return_value

    adc.assert_called_once_with(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh.assert_called_once()
    assert connect.call_args.kwargs["password"] == "iam-token"
    assert connect.call_args.kwargs["sslmode"] == "require"


def test_explicit_managed_credentials_keep_iam(monkeypatch, connections):
    connect, adc, credentials = connections
    monkeypatch.setenv("DB_PASSWORD", "unused-password")
    monkeypatch.setenv("DB_SSLMODE", "disable")
    credentials.valid = True

    db_clients.get_db_connection(credentials=credentials)

    adc.assert_not_called()
    credentials.refresh.assert_not_called()
    assert connect.call_args.kwargs["password"] == "iam-token"
    assert connect.call_args.kwargs["sslmode"] == "require"


@pytest.mark.parametrize(("override", "expected"), [(None, "require"), ("disable", "disable")])
def test_password_connection_skips_adc(monkeypatch, connections, override, expected):
    connect, adc, _ = connections
    monkeypatch.setenv("DB_PASSWORD", "synthetic password with spaces")
    if override:
        monkeypatch.setenv("DB_SSLMODE", override)

    db_clients.get_db_connection()

    adc.assert_not_called()
    connect.assert_called_once_with(
        host=db_clients.DB_HOST,
        port=db_clients.DB_PORT,
        dbname=db_clients.DB_NAME,
        user=db_clients.DB_USER,
        password="synthetic password with spaces",
        sslmode=expected,
        connect_timeout=20,
    )


@pytest.mark.parametrize(("override", "expected"), [(None, "prefer"), ("disable", "disable")])
def test_dsn_supplies_connection_and_tls_settings(monkeypatch, connections, override, expected):
    connect, adc, _ = connections
    monkeypatch.setenv(
        "DB_DSN",
        "postgresql://tester:secret@127.0.0.1:15432/memory?sslmode=prefer&connect_timeout=3",
    )
    if override:
        monkeypatch.setenv("DB_SSLMODE", override)

    db_clients.get_db_connection()

    adc.assert_not_called()
    connect.assert_called_once_with(
        host="127.0.0.1",
        port="15432",
        dbname="memory",
        user="tester",
        password="secret",
        sslmode=expected,
        connect_timeout="3",
    )


def test_ambiguous_local_credentials_fail_before_connect(monkeypatch, connections):
    connect, adc, _ = connections
    monkeypatch.setenv("DB_DSN", "dbname=memory")
    monkeypatch.setenv("DB_PASSWORD", "unused-password")

    with pytest.raises(ValueError, match="DB_DSN.*DB_PASSWORD"):
        db_clients.get_db_connection()

    connect.assert_not_called()
    adc.assert_not_called()


def test_invalid_dsn_does_not_echo_password(monkeypatch, connections):
    connect, adc, _ = connections
    monkeypatch.setenv("DB_DSN", "password='synthetic-secret")

    with pytest.raises(ValueError, match="^DB_DSN is not a valid PostgreSQL connection string$"):
        db_clients.get_db_connection()

    connect.assert_not_called()
    adc.assert_not_called()
