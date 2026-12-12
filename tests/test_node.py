"""Tests for node.py (``agentlab node`` CLI). No network, no interactive input.

Parallel modules (``identity`` / ``artifacts``) may not exist yet when this
file runs; those cases skip via ``importorskip`` by module name rather than
failing, while ``doctor`` (stdlib + scripts/hardware_probe.py) always runs.
"""

import json
import pathlib

import pytest

import node

_REPO = pathlib.Path(__file__).resolve().parent.parent
_PROBE = _REPO / "scripts" / "hardware_probe.py"


def _line_value(output: str, key: str) -> str | None:
    for line in output.splitlines():
        if line.startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return None


def _init_lab(tmp_path, capsys, *extra_args):
    """Run ``node init`` into tmp_path/keys; return (keys_dir, lab_id, output)."""
    keys_dir = tmp_path / "keys"
    rc = node.main(
        ["init", "--name", "Test Lab", "--keys-dir", str(keys_dir), *extra_args]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    lab_id = _line_value(captured.out, "lab_id")
    assert lab_id
    return keys_dir, lab_id, captured.out


# ---------------------------------------------------------------------------
# doctor: no identity/cryptography needed, probe must be present
# ---------------------------------------------------------------------------

def test_doctor_runs(capsys):
    if not _PROBE.is_file():
        pytest.skip("scripts/hardware_probe.py not available")
    rc = node.main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "device" in out
    assert "class" in out
    assert "memory_gb" in out
    assert "bandwidth" in out
    assert "recommended_runtime" in out
    assert "env" in out


def test_doctor_json(capsys):
    if not _PROBE.is_file():
        pytest.skip("scripts/hardware_probe.py not available")
    rc = node.main(["doctor", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    passport = json.loads(out)
    assert passport["schema"] == "agentlab-hardware-passport/1"
    assert "device" in passport
    assert "class" in passport
    assert "memory_gb" in passport


def test_status_missing_keys_returns_2(tmp_path, capsys):
    rc = node.main(["status", "--keys", str(tmp_path / "does-not-exist")])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()


# ---------------------------------------------------------------------------
# init + status round-trip (needs cryptography + identity.py)
# ---------------------------------------------------------------------------

def test_init_and_status_round_trip(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    keys_dir, lab_id, init_out = _init_lab(tmp_path, capsys)
    assert "lab_id:" in init_out
    assert keys_dir.is_dir()
    assert any(p.is_file() for p in keys_dir.rglob("*"))

    # --keys accepts the keys directory produced by init.
    rc = node.main(["status", "--keys", str(keys_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert _line_value(out, "lab_id") == lab_id
    fingerprint = _line_value(out, "public_key_fingerprint")
    assert fingerprint and fingerprint != "unknown"
    assert all(ch in "0123456789abcdef" for ch in fingerprint.lower())


def test_init_and_status_passphrase_env(tmp_path, capsys, monkeypatch):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    monkeypatch.setenv("AGENTLAB_TEST_PASSPHRASE", "test-only passphrase")
    keys_dir, lab_id, _ = _init_lab(
        tmp_path, capsys, "--passphrase-env", "AGENTLAB_TEST_PASSPHRASE"
    )

    rc = node.main(
        [
            "status",
            "--keys",
            str(keys_dir),
            "--passphrase-env",
            "AGENTLAB_TEST_PASSPHRASE",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert _line_value(out, "lab_id") == lab_id


# ---------------------------------------------------------------------------
# Exact key loading + passphrase honesty
# ---------------------------------------------------------------------------

def _only_key_file(keys_dir):
    keys = sorted(keys_dir.glob("*.key.pem"))
    assert len(keys) == 1, keys
    return keys[0]


def test_ambiguous_keys_dir_refused(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    keys_dir, _lab_id, _ = _init_lab(tmp_path, capsys)
    key_file = _only_key_file(keys_dir)
    # A second *.key.pem directly inside the same directory makes --keys
    # <dir> ambiguous: the CLI must refuse rather than guess.
    (keys_dir / "other.key.pem").write_bytes(key_file.read_bytes())

    rc = node.main(["status", "--keys", str(keys_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "ambiguous" in captured.err
    assert "other.key.pem" in captured.err
    assert str(key_file.name) in captured.err


def test_empty_keys_dir_refused(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    empty = tmp_path / "empty-keys"
    empty.mkdir()
    rc = node.main(["status", "--keys", str(empty)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.strip()


def test_explicit_key_file_ignores_sibling_junk(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    keys_dir, lab_id, _ = _init_lab(tmp_path, capsys)
    key_file = _only_key_file(keys_dir)
    # Junk siblings (even another *.key.pem) must be ignored when an
    # explicit file path is given: load only that file, never fall back.
    (keys_dir / "junk.key.pem").write_bytes(b"not a real key")
    (keys_dir / "junk.txt").write_text("junk", encoding="utf-8")

    rc = node.main(["status", "--keys", str(key_file)])
    out = capsys.readouterr().out
    assert rc == 0
    assert _line_value(out, "lab_id") == lab_id


def test_missing_passphrase_env_init_returns_2(tmp_path, capsys, monkeypatch):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    var = "AGENTLAB_TEST_MISSING_PASSPHRASE"
    monkeypatch.delenv(var, raising=False)
    keys_dir = tmp_path / "keys"
    rc = node.main(
        [
            "init",
            "--name",
            "Test Lab",
            "--keys-dir",
            str(keys_dir),
            "--passphrase-env",
            var,
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert var in captured.err
    assert "unset/empty" in captured.err
    # Nothing should have been saved.
    assert not list(keys_dir.glob("*.key.pem")) if keys_dir.exists() else True


def test_init_without_passphrase_flag_still_works_dev(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")

    keys_dir = tmp_path / "keys"
    rc = node.main(["init", "--name", "Test Lab", "--keys-dir", str(keys_dir)])
    captured = capsys.readouterr()
    # Dev convenience: still succeeds (exit 0) but warns loudly on stderr.
    assert rc == 0
    assert "WARNING" in captured.err
    assert "UNENCRYPTED" in captured.err
    assert _line_value(captured.out, "lab_id")
    assert _only_key_file(keys_dir).is_file()


# ---------------------------------------------------------------------------
# passport: publishes a signed hardware-passport artifact (needs artifacts.py)
# ---------------------------------------------------------------------------

def test_passport_publishes_artifact(tmp_path, capsys):
    pytest.importorskip("cryptography")
    pytest.importorskip("identity")
    pytest.importorskip("artifacts")

    keys_dir, lab_id, _ = _init_lab(tmp_path, capsys)
    store = tmp_path / "store"

    rc = node.main(
        ["passport", "--store", str(store), "--keys", str(keys_dir)]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert _line_value(captured.out, "lab_id") == lab_id
    payload_hash = _line_value(captured.out, "payload_hash")
    assert payload_hash

    # A manifest file must exist somewhere under the store and describe
    # this hardware-passport artifact (by kind and/or payload hash).
    files = [p for p in store.rglob("*") if p.is_file()]
    assert files, f"artifact store is empty: {store}"
    manifest_found = False
    for path in files:
        if path.name == "manifest.json" or "manifest" in path.name.lower():
            manifest_found = True
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and (
            data.get("kind") == "hardware-passport"
            or data.get("payload_hash") == payload_hash
        ):
            manifest_found = True
    assert manifest_found

    # status --store counts the published manifest.
    rc = node.main(["status", "--keys", str(keys_dir), "--store", str(store)])
    out = capsys.readouterr().out
    assert rc == 0
    count = _line_value(out, "manifest_count")
    assert count is not None and int(count) >= 1
