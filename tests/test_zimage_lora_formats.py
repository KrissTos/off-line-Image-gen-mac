"""Z-Image LoRA key layouts: what loads, and what the list calls each file."""
import pytest
import torch
from safetensors.torch import save_file

import server
from core.lora_zimage import LoRANetwork


class ZImageTransformer2DModel(torch.nn.Module):   # the loader matches by class name
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].attention = torch.nn.Module()
        self.layers[0].attention.to_k = torch.nn.Linear(8, 8, bias=False)


def _weights(prefix):
    return {f"{prefix}.lora_A.weight": torch.ones(2, 8), f"{prefix}.lora_B.weight": torch.ones(8, 2)}


@pytest.mark.parametrize("prefix", ["diffusion_model.layers.0.attention.to_k",
                                    "transformer.layers.0.attention.to_k"])
def test_published_key_prefixes_load(prefix):
    net = LoRANetwork(ZImageTransformer2DModel(), lora_dim=2, alpha=2)
    net.load_weights(_weights(prefix))
    up = net.lora_modules[0].lora_up.weight
    assert torch.equal(up, torch.ones(8, 2))


def test_nothing_matched_is_an_error_not_a_silent_load():
    net = LoRANetwork(ZImageTransformer2DModel(), lora_dim=2, alpha=2)
    with pytest.raises(ValueError, match="no weights"):
        net.load_weights(_weights("lora_unet_input_blocks_4_1_proj_in"))


@pytest.mark.parametrize("key,expected", [
    ("diffusion_model.layers.0.attention.to_k.lora_A.weight", "zimage"),
    ("transformer.noise_refiner.0.attention.to_k.lora_A.weight", "zimage"),
    ("transformer$$layers$$0$$attention$$to_k.lora_down.weight", "zimage"),
    ("lora_unet_input_blocks_4_1_proj_in.lora_down.weight", "unsupported"),   # SDXL
])
def test_list_labels_only_zimage_layouts_as_zimage(tmp_path, key, expected):
    f = tmp_path / "x.safetensors"
    save_file({key: torch.zeros(2, 8)}, str(f))
    assert server._detect_lora_type(str(f)) == expected
