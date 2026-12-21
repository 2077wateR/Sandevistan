"""Prepare isolated, confirmed targets for the fake scheduler workers."""

from hashlib import sha256

from studio import devices, market, market_check, market_sync, project_market


def replica(node, home, dataset="demo", *, source=b"controller snapshot"):
    key = market_sync.slot(node, dataset)
    path = home / ".cache" / "sandevistan" / ("daily-v1-" + key)
    for directory in (path.parent.parent, path.parent, path):
        directory.mkdir(exist_ok=True, mode=0o700)
    digest = sha256(source).hexdigest()
    block = path / digest
    block.write_bytes(source)
    block.chmod(0o600)
    blocks = {"close": [{"size": len(source), "digest": digest, "step": 1, "rows": ""}]}
    version = market_sync._version(dataset, blocks)
    market_sync._publish(key, {
        "dataset": dataset, "version": version, "checked": 1234567, "size": len(source),
        "stamp": market_sync._stamp(dataset), "derived": True, "blocks": blocks,
    })
    return {"marketSlot": key, "marketVersion": version}, block


def ready_target(monkeypatch, folder, node_id=None):
    monkeypatch.setattr(devices, "STATE", folder)
    monkeypatch.setattr(market, "STATE", folder)
    node = devices.profile(node_id) if node_id else devices.update_profile({
        "host": "worker.invalid", "port": 22, "name": "test"
    })[-1]
    package, block = replica(node, folder)

    def fake_read(profile, command, payload):
        if profile.get("root"):
            assert "python -B - demo" in command
            return b"SDV-MARKET " + project_market.identity("demo").encode()
        assert profile["id"] == node["id"]
        current = block.with_name(payload.split()[0].decode())
        if not current.is_file() or sha256(current.read_bytes()).hexdigest() != current.name:
            return b"SDV-MISSING"
        return b"SDV-READY"

    monkeypatch.setattr(market_check, "_read", fake_read)
    return node, package
