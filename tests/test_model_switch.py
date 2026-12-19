"""The base/adapter switch, tested on a real (tiny, random) Qwen2 network with a real LoRA adapter.

Nothing is downloaded: the network, tokenizer and adapter are created in a temporary folder and
loaded through the project's own ``build_chat_model``.
"""

import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
pytest.importorskip("langchain_huggingface")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from researchpilot.intelligence.model_factory import build_chat_model  # noqa: E402
from researchpilot.intelligence.model_switch import ADAPTER, BASE, ModelSwitch, ModelUnavailable  # noqa: E402
from researchpilot.retrieval.config import RetrievalConfig  # noqa: E402
from researchpilot.ui.runner import Engine  # noqa: E402
from researchpilot.ui.server import create_app  # noqa: E402

PROMPT = "How does retrieval help"
QUESTION = "How does RAG help?"


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    root = tmp_path_factory.mktemp("tiny")
    base, adapter = root / "base", root / "tiny-adapter"
    tok = Tokenizer(models.BPE())                            # byte-level BPE, the format Qwen2 uses
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.train_from_iterator([PROMPT], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<unk>", "<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")
    fast.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    fast.save_pretrained(base)

    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=320, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    transformers.Qwen2ForCausalLM(config).save_pretrained(base)
    lora = peft.LoraConfig(r=8, lora_alpha=64, target_modules=["q_proj", "v_proj", "up_proj"], task_type="CAUSAL_LM",
                           init_lora_weights=False)          # random weights, so the adapter changes the output
    model = transformers.AutoModelForCausalLM.from_pretrained(base)
    peft.get_peft_model(model, lora).save_pretrained(adapter)
    return str(base), str(adapter)


def load(base, adapter_path=""):
    return build_chat_model("huggingface", base, max_tokens=12, adapter_path=adapter_path, device_map="cpu")


def text(llm):
    return llm.invoke(PROMPT).content


@pytest.fixture(scope="module")
def expected(folders):
    """What each model says when it is loaded on its own, the way the evaluation did it."""
    base, adapter = folders
    answers = {BASE: text(load(base)), ADAPTER: text(load(base, adapter))}
    assert answers[BASE] != answers[ADAPTER], "the test adapter must change the output"
    return answers


def test_each_choice_answers_exactly_like_the_model_loaded_on_its_own(folders, expected):
    base, adapter = folders
    switch = ModelSwitch(load(base), adapter)
    for choice in (BASE, ADAPTER, BASE, ADAPTER, ADAPTER, BASE):
        assert text(switch.use(choice)) == expected[choice]
        assert switch.active() == choice


def test_only_one_copy_of_the_base_weights_is_kept(folders):
    base, adapter = folders
    llm = load(base)
    before = {id(p) for p in llm.llm.pipeline.model.parameters()}
    switch = ModelSwitch(llm, adapter)
    switch.use(ADAPTER)
    attached = llm.llm.pipeline.model
    assert before <= {id(p) for p in attached.parameters()}
    switch.use(BASE)
    switch.use(ADAPTER)
    assert llm.llm.pipeline.model is attached, "the adapter must be attached once"


def test_missing_or_mismatched_adapter_is_reported_and_refused(folders, tmp_path):
    base, adapter = folders
    missing = ModelSwitch(load(base), str(tmp_path / "nothing"))
    assert "not in" in missing.problem()
    with pytest.raises(ModelUnavailable):
        missing.use(ADAPTER)
    assert text(missing.use(BASE))
    llm = load(base)
    llm.model_id = "some/other-model"
    assert "does not match" in ModelSwitch(llm, adapter).problem()


class Retriever:
    def search(self, query, top_k=5, domain=None):
        return [{"rank": 1, "chunk_id": "c1", "paper_id": "p1", "title": "RAG", "text": "w1 w2 w3", "page_start": 1,
                 "page_end": 1, "domain": "RAG", "score": 0.95, "metadata": {}}]


def test_the_web_api_answers_with_the_selected_model(folders):
    base, adapter = folders
    cfg = RetrievalConfig.from_file(ROOT / "configs/retrieval.json")
    engine = Engine(lambda _: Retriever(), lambda: load(base), cfg, switch_factory=lambda m: ModelSwitch(m, adapter))
    engine.load()
    client = TestClient(create_app(engine, ROOT))
    assert client.get("/api/status").json()["active_model"] == BASE

    def ask(**body):
        run_id = client.post("/api/runs", json={"question": QUESTION, "pipeline": "traditional", **body}).json()["id"]
        for _ in range(600):
            run = engine.runs[run_id]
            if run.status in ("done", "error") and not engine._busy.locked():
                break
            time.sleep(0.02)
        assert run.status == "done", run.events[-1]
        used = next(e for e in run.events if e["type"] == "model")
        assert used["active"] == client.get("/api/status").json()["active_model"]
        return used["active"], run.events[-1]["response"]["answer"]

    default, with_adapter, base_again = ask(), ask(model="adapter"), ask(model="base")
    assert [default[0], with_adapter[0], base_again[0]] == [BASE, ADAPTER, BASE]
    assert default == base_again
    assert with_adapter[1] != default[1]
