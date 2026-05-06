from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_dim: int = 256
    decoder_dim: int = 256
    protein_layers: int = 4
    context_layers: int = 4
    decoder_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    max_smiles_len: int = 96
    max_pocket_len: int = 64
    latent_dim: int = 256
    distance_tau: float = 10.0
    use_dist_attn: bool = True
    use_coord_aug: bool = True
