import threading

from api.model_manager import ModelManager, ModelMetadata


class FakeRegistry:
    """Stands in for the MLflow registry: choose which version is champion and which fail to load."""
    def __init__(self):
        self.champion = None
        self.broken = set()
        self.lookup_error = None
        self.load_calls = []

    def get_version(self):
        if self.lookup_error:
            raise self.lookup_error
        return self.champion

    def load(self, version):
        self.load_calls.append(version)
        if version in self.broken:
            raise RuntimeError("corrupt artifact")
        return f"model-v{version}", ModelMetadata(threshold=float(version) / 200)


def make(registry):
    return ModelManager(registry.get_version, registry.load, poll_seconds=0.01)


def test_no_champion_means_no_model():
    reg = FakeRegistry()
    m = make(reg)
    assert m.refresh() == "no_champion"
    assert m.current is None


def test_loads_champion_and_does_not_reload_same_version():
    reg = FakeRegistry()
    reg.champion = "1"
    m = make(reg)
    assert m.refresh() == "loaded"
    assert m.current.version == "1"
    assert m.refresh() == "unchanged"
    assert reg.load_calls == ["1"]


def test_swaps_to_new_champion():
    reg = FakeRegistry()
    reg.champion = "1"
    m = make(reg)
    m.refresh()
    reg.champion = "2"
    assert m.refresh() == "loaded"
    assert m.current.version == "2"
    assert m.current.model == "model-v2"


def test_failed_load_keeps_old_model():
    reg = FakeRegistry()
    reg.champion = "1"
    m = make(reg)
    m.refresh()
    reg.champion = "2"
    reg.broken.add("2")
    assert m.refresh() == "load_failed"
    assert m.current.version == "1"          # old model still serving
    assert "version 2" in m.last_error
    reg.broken.clear()                        # artifact fixed -> next check recovers
    assert m.refresh() == "loaded"
    assert m.current.version == "2"
    assert m.last_error is None


def test_registry_outage_keeps_old_model():
    reg = FakeRegistry()
    reg.champion = "1"
    m = make(reg)
    m.refresh()
    reg.lookup_error = ConnectionError("registry down")
    assert m.refresh() == "registry_error"
    assert m.current.version == "1"


def test_readers_never_see_an_empty_model_during_swaps():
    reg = FakeRegistry()
    reg.champion = "0"
    m = make(reg)
    m.refresh()
    stop = threading.Event()
    problems = []

    def reader():
        while not stop.is_set():
            cur = m.current
            if (cur is None or cur.model != f"model-v{cur.version}"
                    or cur.metadata.threshold != float(cur.version) / 200):
                problems.append(cur)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for i in range(1, 200):
        reg.champion = str(i)
        m.refresh()
    stop.set()
    for t in threads:
        t.join()
    assert problems == []
    assert m.current.version == "199"


def test_error_clears_when_champion_goes_back_to_serving_version():
    reg = FakeRegistry()
    reg.champion = "1"
    m = make(reg)
    m.refresh()
    reg.champion = "2"
    reg.broken.add("2")
    m.refresh()
    assert m.last_error is not None
    reg.champion = "1"                        # champion restored to the version we serve
    assert m.refresh() == "unchanged"
    assert m.last_error is None
