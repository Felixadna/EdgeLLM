"""Generate deterministic miniature architecture fixtures, never pretrained results."""
from pathlib import Path
import sys
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import convert

root = Path("runs/fixture")
root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
for tied in (False, True):
    path = root / str(int(tied))
    config = Qwen3Config(
        vocab_size=257,
        hidden_size=96,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=tied,
        eos_token_id=256,
    )
    model = Qwen3ForCausalLM(config).half().eval()
    model.save_pretrained(path, max_shard_size="100KB")
    for group in (0, 64, 128):
        convert(path, path / f"{group}.edge", group)
    print(path, "ready")
