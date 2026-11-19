# Portions of this file are derived from neo4j-haystack (https://github.com/prosto/neo4j-haystack),
# Copyright (c) 2023-present Sergey Bondarenco, MIT License. See THIRD_PARTY_NOTICES.md.

"""
Unit tests for Neo4jClientConfig (no database needed).

Ported from the community neo4j-haystack package (tests/neo4j_haystack/client/test_client_config.py), plus tests
for the Secret-based credentials that replace plain-text usernames/passwords.
"""

import pytest
from haystack.utils import Secret
from neo4j import basic_auth

from haystack_integrations.document_stores.neo4j import Neo4jClient, Neo4jClientConfig


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "secret-password")


def test_url_is_mandatory():
    with pytest.raises(ValueError, match="url"):
        Neo4jClientConfig(url="")


def test_auth_is_mandatory(monkeypatch):
    monkeypatch.delenv("NEO4J_USERNAME")
    with pytest.raises(ValueError, match="credentials are missing"):
        Neo4jClientConfig().resolve_auth()

    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.delenv("NEO4J_PASSWORD")
    with pytest.raises(ValueError, match="credentials are missing"):
        Neo4jClientConfig().resolve_auth()

    # an auth object is enough
    auth = basic_auth("username", "password")
    assert Neo4jClientConfig(username=None, password=None, auth=auth).resolve_auth() is auth


def test_auth_from_driver_config():
    auth = basic_auth("user", "pw")
    config = Neo4jClientConfig(driver_config={"auth": auth, "keep_alive": True})
    assert config.resolve_auth() is auth
    assert config.driver_config == {"keep_alive": True}  # not passed to the driver twice


def test_defaults_read_env_secrets():
    config = Neo4jClientConfig()
    assert config.url == "bolt://localhost:7687"
    assert config.database is None
    assert config.resolve_auth() == ("neo4j", "secret-password")


def test_plain_string_credentials_are_rejected():
    with pytest.raises(TypeError, match="Secret"):
        Neo4jClientConfig(username="neo4j", password="pw")  # noqa: S106


def test_client_config_to_dict_never_writes_the_password():
    config = Neo4jClientConfig(
        url="bolt://localhost:7687",
        database="neo4j",
        driver_config={"connection_timeout": 60.0, "keep_alive": True},
        session_config={"fetch_size": 1000},
        transaction_config={"timeout": 10},
    )
    data = config.to_dict()

    assert "secret-password" not in str(data)
    assert data == {
        "type": "haystack_integrations.common.neo4j.client.Neo4jClientConfig",
        "init_parameters": {
            "url": "bolt://localhost:7687",
            "database": "neo4j",
            "username": {"type": "env_var", "env_vars": ["NEO4J_USERNAME"], "strict": False},
            "password": {"type": "env_var", "env_vars": ["NEO4J_PASSWORD"], "strict": False},
            "driver_config": {"connection_timeout": 60.0, "keep_alive": True},
            "session_config": {"fetch_size": 1000},
            "transaction_config": {"timeout": 10},
        },
    }


def test_client_config_from_dict():
    data = {
        "type": "haystack_integrations.common.neo4j.client.Neo4jClientConfig",
        "init_parameters": {
            "url": "bolt://localhost:7687",
            "database": "neo4j",
            "username": {"type": "env_var", "env_vars": ["NEO4J_USERNAME"], "strict": False},
            "password": {"type": "env_var", "env_vars": ["NEO4J_PASSWORD"], "strict": False},
            "driver_config": {"connection_timeout": 60.0, "keep_alive": True},
            "session_config": {"fetch_size": 1000},
            "transaction_config": {"timeout": 10},
        },
    }
    original = str(data)

    config = Neo4jClientConfig.from_dict(data)

    assert str(data) == original  # input not modified
    assert config.url == "bolt://localhost:7687"
    assert config.database == "neo4j"
    assert config.resolve_auth() == ("neo4j", "secret-password")
    assert config.driver_config == {"connection_timeout": 60.0, "keep_alive": True}
    assert config.session_config == {"fetch_size": 1000}
    assert config.transaction_config == {"timeout": 10}
    assert Neo4jClientConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_token_secrets_refuse_to_serialize():
    config = Neo4jClientConfig(username=Secret.from_token("neo4j"), password=Secret.from_token("pw"))
    with pytest.raises(ValueError, match="token"):
        config.to_dict()


def test_client_does_not_connect_on_creation():
    # Unreachable host: creating the client must still work (the driver connects on the first query).
    client = Neo4jClient(Neo4jClientConfig(url="bolt://unreachable.invalid:7687"))
    client.close_driver()


# ---------------------------------------------------------------------------------------------------- issue #6
# https://github.com/prosto/neo4j-haystack/issues/6: custom auth tokens (e.g. AWS Neptune IAM / SigV4).


def test_connection_failure_raises_neo4j_client_error():
    # The community package raised "TypeError: Neo4jClientError() takes no keyword arguments" here.
    from haystack_integrations.common.neo4j.errors import Neo4jClientError

    client = Neo4jClient(Neo4jClientConfig(url="bolt://localhost:1", auth=basic_auth("user", "pw")))
    with pytest.raises(Neo4jClientError, match="Could not connect"):
        client.verify_connectivity()
    client.close_driver()


def test_failed_store_init_has_no_attribute_error_on_cleanup(monkeypatch):
    # The community package hid the real error behind "AttributeError: ... has no attribute 'neo4j_client'"
    # raised from __del__.
    import gc
    import sys

    from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    monkeypatch.delenv("NEO4J_USERNAME")
    with pytest.raises(ValueError, match="credentials are missing"):
        Neo4jDocumentStore()
    gc.collect()
    assert unraisable == []
