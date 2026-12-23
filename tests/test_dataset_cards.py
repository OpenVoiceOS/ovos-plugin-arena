"""The funding block is defined once and cannot be dropped on the way out."""
from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from registry.schemas import SamplePolicy
from runner import publish_sample_set
from runner.dataset_cards import (
    FUNDING_BLOCK,
    MissingFundingBlock,
    check_funding_block,
    relicensed_card,
)


class _Source:
    hf_id = "OpenVoiceOS/intents-for-eval"


class _EvalDef:
    source = _Source
    dataset_id = "intents-for-eval"
    display_name = None
    license = "apache-2.0"


class _Adapter:
    modality = "stt"
    card_tags = ("stt",)
    card_task = "Speech-to-text"


def test_the_block_names_the_fund_the_grant_and_the_programme():
    assert "NGI0 Commons Fund" in FUNDING_BLOCK
    assert "https://nlnet.nl" in FUNDING_BLOCK
    assert "101135429" in FUNDING_BLOCK
    assert "Next Generation Internet" in FUNDING_BLOCK


def test_a_card_without_the_block_is_refused():
    card = "---\nlicense: apache-2.0\n---\n\nAn OVOS Plugin Arena benchmark repository.\n"
    with pytest.raises(MissingFundingBlock) as excinfo:
        check_funding_block(card, "OpenVoiceOS/ovos-intent-bench-meteocat")
    assert "ovos-intent-bench-meteocat" in str(excinfo.value)


def test_a_card_carrying_the_block_passes_through_unchanged():
    card = f"# a card\n\n{FUNDING_BLOCK}\n"
    assert check_funding_block(card, "repo") is card


def test_both_publishers_produce_a_card_the_guard_accepts():
    from runner.intent_bench import _dataset_card
    from runner.media_bench import dataset_card

    intent = _dataset_card("intent", "intents-for-eval", _EvalDef, ["en-US"])
    media = dataset_card(_Adapter, "minds14", _EvalDef, ["en-US"])
    assert check_funding_block(intent, "repo") is intent
    assert check_funding_block(media, "repo") is media


class _RecordingApi:
    """Stands in for ``HfApi``, remembering what a publisher tried to upload."""

    def __init__(self, repo_files=()):
        self.uploaded_files = []
        self.uploaded_folders = []
        self._repo_files = list(repo_files)

    def create_repo(self, *a, **kw):
        pass

    def list_repo_files(self, repo, repo_type=None):
        return list(self._repo_files)

    def upload_file(self, **kw):
        self.uploaded_files.append(kw)

    def upload_folder(self, **kw):
        self.uploaded_folders.append(kw)


def test_a_publisher_refuses_to_upload_a_card_missing_the_block(monkeypatch, tmp_path):
    """The guard has to stop the upload, not merely describe the rule.

    A card pass has already replaced a correct card with one naming no funder.
    The publisher must fail where the card is written.
    """
    import huggingface_hub

    from runner import intent_bench

    api = _RecordingApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **kw: api)
    monkeypatch.setattr(
        intent_bench, "_dataset_card",
        lambda *a, **kw: "---\nlicense: apache-2.0\n---\n\nA benchmark repo.\n")

    bench_dir = tmp_path / "bench"
    (bench_dir / "intent" / "en-US").mkdir(parents=True)
    (bench_dir / "intent" / "en-US" / "fighter.jsonl").write_text("{}\n")

    with pytest.raises(MissingFundingBlock):
        intent_bench.upload_predictions(bench_dir, "intents-for-eval", _EvalDef)
    assert api.uploaded_files == []
    assert api.uploaded_folders == []


class _Hub:
    """The Hub with one README, or the error that reading it raises."""

    def __init__(self, readme):
        self.readme = readme
        self.uploaded = {}

    def download(self, tmp_path):
        def hf_hub_download(repo, path, repo_type=None, force_download=False, **kw):
            assert (repo, path) == ("OpenVoiceOS/ovos-stt-bench-minds14", "README.md")
            assert force_download, "a cached copy must not stand in for the card"
            if isinstance(self.readme, Exception):
                raise self.readme
            (tmp_path / "README.md").write_text(self.readme)
            return str(tmp_path / "README.md")
        return hf_hub_download

    def create_repo(self, *a, **kw):
        pass

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, **kw):
        assert repo_id == "OpenVoiceOS/ovos-stt-bench-minds14"
        self.uploaded[path_in_repo] = path_or_fileobj.decode()


NOT_FOUND = EntryNotFoundError("404")
MINDS = SimpleNamespace(
    dataset_id="minds14", lang="en-US", display_name=None, license="cc-by-4.0", role="eval",
    modality=SimpleNamespace(value="stt"), predictions_hf=None,
    source=SimpleNamespace(hf_id="PolyAI/minds14", revision="main"),
    sample_policy=SamplePolicy(max_samples=1, seed=0))
MANIFEST = {"sample_ids": ["1"], "total_rows": 1, "seed": 0, "max_samples": 1}


@pytest.fixture
def publish(monkeypatch, tmp_path):
    """Run the weekly job over one dataset, with a given README on the Hub."""
    def run(readme, *args, manifest=None):
        hub = _Hub(readme)
        monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: hub)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download(tmp_path))
        monkeypatch.setattr("registry.loaders.list_datasets", lambda modality=None: [MINDS])
        monkeypatch.setattr("runner.intent_bench.resolve_revision", lambda *a, **k: "rev")
        monkeypatch.setattr(publish_sample_set, "existing_sample_set", lambda *a: manifest)
        monkeypatch.setattr(publish_sample_set, "compute_sample_set", lambda *a, **k: MANIFEST)
        return publish_sample_set.main(list(args) or ["--upload", "--skip-existing"]), hub.uploaded
    return run


def test_a_new_manifest_repo_gets_a_card(publish):
    code, uploaded = publish(NOT_FOUND)
    assert code == 0
    assert set(uploaded) == {"sample_sets/en_US.json", "README.md"}
    card = uploaded["README.md"]
    assert FUNDING_BLOCK in card
    assert "license: cc-by-4.0\n" in card, "the card has the licence of the source set"
    assert "live in the benchmark repository" not in card
    assert "then go to this repository too" in card


def test_a_repo_that_has_its_manifest_gets_the_missing_card(publish):
    assert publish(NOT_FOUND, manifest=MANIFEST)[1].keys() == {"README.md"}


def test_a_dry_run_writes_no_card(publish):
    assert publish(NOT_FOUND, "--skip-existing", manifest=MANIFEST) == (0, {})


@pytest.mark.parametrize("error", [
    LocalEntryNotFoundError("503, and nothing in the cache"),
    ConnectionError("reset"),
    TimeoutError("read"),
])
def test_a_card_that_cannot_be_read_is_never_replaced(publish, error):
    code, uploaded = publish(error, manifest=MANIFEST)
    assert (code, uploaded) == (1, {})


def test_the_card_of_a_prediction_publisher_stays(publish):
    from runner.media_bench import dataset_card

    card = dataset_card(_Adapter, "minds14", _EvalDef, ["en-US"])
    assert publish(card, manifest=MANIFEST) == (0, {})


def test_an_empty_card_of_another_writer_stays(publish):
    assert publish("", manifest=MANIFEST) == (0, {})


def test_the_weekly_run_and_the_licence_rewrite_agree(publish):
    """Each leaves the card of the other alone, so the two never take turns."""
    card = publish(NOT_FOUND, manifest=MANIFEST)[1]["README.md"]
    assert publish(card, manifest=MANIFEST) == (0, {})
    assert relicensed_card(card, MINDS, "repo") == card
