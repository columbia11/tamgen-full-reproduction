import torch
import torch.nn as nn
import torch.nn.functional as F
from tamgen_full.config import ModelConfig
from tamgen_full.models.protein_encoder import ProteinEncoder
from tamgen_full.models.contextual_encoder import ContextualEncoder
from tamgen_full.models.compound_decoder import CompoundDecoder


class TamGenModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.protein = ProteinEncoder(
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            layers=cfg.protein_layers,
            dropout=cfg.dropout,
            tau=cfg.distance_tau,
            use_dist_attn=cfg.use_dist_attn,
            use_coord_aug=cfg.use_coord_aug,
        )
        self.context = ContextualEncoder(
            vocab_size=cfg.vocab_size,
            hidden_dim=cfg.hidden_dim,
            layers=cfg.context_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )
        self.decoder = CompoundDecoder(
            vocab_size=cfg.vocab_size,
            dim=cfg.decoder_dim,
            layers=cfg.decoder_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            max_len=cfg.max_smiles_len,
        )
        if cfg.hidden_dim != cfg.decoder_dim:
            self.bridge = nn.Linear(cfg.hidden_dim, cfg.decoder_dim)
        else:
            self.bridge = nn.Identity()

    def encode(self, aa_ids, coords, pocket_mask, seed_ids=None, seed_mask=None):
        pocket = self.protein(aa_ids, coords, pocket_mask)
        mu, logvar = self.context(pocket, seed_ids=seed_ids, seed_mask=seed_mask)
        z = self.context.reparameterize(mu, logvar).unsqueeze(1)
        memory = self.bridge(pocket + z)
        return memory, mu, logvar

    def forward(self, batch, pad_id: int):
        memory, mu, logvar = self.encode(
            batch["aa_ids"], batch["coords"], batch["pocket_mask"],
            seed_ids=batch.get("seed_ids"), seed_mask=batch.get("seed_mask"),
        )
        logits = self.decoder(batch["smiles_in"], memory, memory_key_padding_mask=~batch["pocket_mask"])
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["smiles_out"].reshape(-1), ignore_index=pad_id)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return {"logits": logits, "ce": ce, "kl": kl, "loss": ce + 0.1 * kl}

    @torch.no_grad()
    def sample(self, aa_ids, coords, pocket_mask, bos_id, eos_id, pad_id, seed_ids=None, seed_mask=None, max_len=96, num_samples=1, temperature=1.0):
        memory, mu, logvar = self.encode(aa_ids, coords, pocket_mask, seed_ids=seed_ids, seed_mask=seed_mask)
        device = aa_ids.device
        outs = torch.full((num_samples, 1), bos_id, dtype=torch.long, device=device)
        memory = memory.repeat(num_samples, 1, 1)
        mem_mask = (~pocket_mask).repeat(num_samples, 1)
        for _ in range(max_len - 1):
            logits = self.decoder(outs, memory, memory_key_padding_mask=mem_mask)[:, -1] / max(temperature, 1e-6)
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            outs = torch.cat([outs, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return outs
