"""The lever registry (levers.py) and its spec (docs/LEVERS.md) must agree."""

import pathlib

import levers

REPO = pathlib.Path(__file__).resolve().parent.parent


def test_lever_registry_shape():
    ids = levers.lever_ids()
    assert len(ids) == len(set(ids))  # unique
    for lever in levers.LEVERS:
        for key in ("id", "name", "objective", "metric", "mechanism", "modules", "status"):
            assert lever[key], f"{lever['id']} missing {key}"
        assert lever["status"] in {"implemented", "partial", "designed"}


def test_every_lever_documented():
    doc = (REPO / "docs" / "LEVERS.md").read_text()
    for lever in levers.LEVERS:
        assert lever["name"] in doc, f"lever {lever['id']} not in docs/LEVERS.md"
        assert lever["metric"].split(";")[0][:40] in doc or lever["id"] in doc


def test_registry_covers_the_named_levers():
    # The dimensions called out explicitly as goals must all be present.
    for required in ("compute", "storage", "bandwidth", "knowledge"):
        assert required in levers.lever_ids()
