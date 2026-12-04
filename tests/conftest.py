from __future__ import annotations

import pytest

from medextract.data import parse_pubtator, to_record

# Two abstracts in PubTator format, including a composite mention (two MeSH ids, 7 columns),
# an unlinked mention (-1) and CID relations.
PUBTATOR = """\
100|t|Cisplatin-induced nephrotoxicity in rats.
100|a|Cisplatin caused renal and hepatic toxicity. Naloxone did not prevent nephrotoxicity.
100\t0\t9\tCisplatin\tChemical\tD002945
100\t18\t32\tnephrotoxicity\tDisease\tD007674
100\t42\t51\tCisplatin\tChemical\tD002945
100\t59\t85\trenal and hepatic toxicity\tDisease\tD007674|D056486\trenal toxicity|hepatic toxicity
100\t87\t95\tNaloxone\tChemical\tD009270
100\t112\t126\tnephrotoxicity\tDisease\tD007674
100\tCID\tD002945\tD007674
100\tCID\tD002945\tD056486

200|t|Seizures after high dose bupivacaine.
200|a|A patient developed seizures; [3H]-foo was unrelated.
200\t0\t8\tSeizures\tDisease\tD012640
200\t25\t36\tbupivacaine\tChemical\tD002045
200\t58\t66\tseizures\tDisease\tD012640
200\t68\t76\t[3H]-foo\tChemical\t-1
200\tCID\tD002045\tD012640
"""


@pytest.fixture
def docs():
    return list(parse_pubtator(PUBTATOR.splitlines(keepends=True)))


@pytest.fixture
def records(docs):
    return [to_record(d) for d in docs]


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """Byte-level BPE trained in memory: covers any text, no download."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast

    bpe = ByteLevelBPETokenizer()
    corpus = [PUBTATOR, '{"chemicals": [], "diseases": [], "relations": []}'] * 5
    bpe.train_from_iterator(corpus, vocab_size=400, special_tokens=["<pad>", "</s>"])
    return PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="</s>", pad_token="<pad>")


@pytest.fixture
def tiny_model(tiny_tokenizer):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(tiny_tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        pad_token_id=tiny_tokenizer.pad_token_id,
        eos_token_id=tiny_tokenizer.eos_token_id,
    )
    return LlamaForCausalLM(cfg)
