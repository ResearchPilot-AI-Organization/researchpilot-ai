import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytest.importorskip("langchain_core")


def make_chunks(n_papers=6, per_paper=4):
    from researchpilot.retrieval.schema import Chunk
    topics = ["retrieval", "agents", "scaling", "reflection", "graphs", "rerankers", "memory", "tools"]
    out = []
    for p in range(n_papers):
        t = topics[p % len(topics)]
        for i in range(per_paper):
            text = (f"This paper studies {t} for language models in detail. "
                    f"We propose a method based on {t} that improves results on benchmarks. "
                    f"Experiments show the {t} approach is effective and efficient across many tasks. ") * 2
            out.append(Chunk(f"P{p}::c{i}", f"P{p}", f"A study of {t} number {p}", text, i + 1, i + 1, "RAG"))
    return out


@pytest.fixture
def chunks():
    return make_chunks()


@pytest.fixture
def tiny_model_dir(tmp_path, chunks):
    """Tiny Qwen2-architecture model + word-level tokenizer with a chat template, saved locally (no download)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    from researchpilot.peft.data import make_sample, to_messages

    specials = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]
    pre = pre_tokenizers.Whitespace()
    words = set()
    for row in make_sample(chunks, n_papers=6):
        for m in to_messages(row):
            words.update(w for w, _ in pre.pre_tokenize_str(m["role"] + " " + m["content"]))
    vocab = {tok: i for i, tok in enumerate(specials + sorted(words))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
                       "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"))
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      pad_token_id=0, eos_token_id=vocab["<|im_end|>"])
    d = tmp_path / "tiny-qwen"
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return d
