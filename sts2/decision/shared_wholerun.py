from __future__ import annotations
import torch
from torch import nn
from sts2.game import native_actions as C
from sts2.game import vocab as vocab
from .entity_combat import EntityCombatNetwork
from .split_policy import OverworldEncoder

MERGED_UPPER_PHASE = -1

class LearnedCardTable(nn.Module):
    """Random, trainable base/upgraded IDs; no pretrained rule encoder."""
    def __init__(self, count, width=64):
        super().__init__()
        self.num_embeddings, self.embedding_dim = count, width
        self.weight = nn.Parameter(torch.randn(count, 2, width) * .02)

    def versioned_forward(self, ids, upgrades):
        result = self.weight[ids.long(), upgrades.gt(0).long()]
        return result * ids.ne(0)[..., None]

class SharedOverworldEncoder(OverworldEncoder):
    """Remove only masked queries that no existing action/value head reads."""

    @staticmethod
    def merged_token_counts(obs, rows=None):
        """Retained key/query counts for common upper screens, before padding."""
        def take(key):
            return obs[key] if rows is None else obs[key][rows]
        phase = take('phase').reshape(-1)
        kept = (2 + obs['potions'].shape[1] + (take('deck_ids') != 0).sum(axis=1)
                + (take('relics') != 0).sum(axis=1))
        kept += ((take('map_full_rooms') != 0)
                 | (take('map_full_features')[..., 3] > .5)).sum(axis=1)
        counts = {
            'combat_reward': sum(obs[k].shape[1] for k in
                ('offer_card_ids', 'reward_gold', 'reward_relic_ids', 'reward_potion_ids'))
                + (1 if 'reward_keys' in obs else 0),
            'event': sum(obs[k].shape[1] for k in ('neow_bonus_ids', 'event_option_ids')
                         if k in obs),
            'shop': sum(obs[k].shape[1] for k in
                        ('shop_card_ids', 'shop_relic_ids', 'shop_potion_ids')),
            'boss_relic': obs['boss_relic_ids'].shape[1],
            'map': obs['map_node_rooms'].shape[1],
        }
        for name, extra in counts.items():
            kept += (phase == vocab.PHASE_VOCAB_INDEX[name]) * extra
        return kept

    @classmethod
    def merged_width(cls, obs, rows=None, *, multiple=32):
        """Physical width for common upper screens; accepts host arrays or tensors."""
        kept = cls.merged_token_counts(obs, rows)
        return (int(kept.max().item()) + multiple - 1) // multiple * multiple

    def forward(self, obs, shared, phase_id, active_widths=None, map_encoding=None):
        if phase_id != MERGED_UPPER_PHASE:
            return super().forward(obs, shared, phase_id,
                                   active_widths=active_widths, map_encoding=map_encoding)
        # A shared Transformer has no cross-row attention. Pack each screen's
        # original role sequence, then run the independent rows together.
        phase = obs['phase'].long().flatten()
        blocks = self._context_blocks(obs, shared, active_widths)
        active_roles = {}
        # Absent training branches must remain absent from autograd: a zero
        # gradient would still advance their existing Adam momentum.
        present = set(torch.unique(phase).tolist()) if self.training else None
        for name in ('combat_reward', 'map', 'shop', 'boss_relic', 'event'):
            screen = vocab.PHASE_VOCAB_INDEX[name]
            if present is not None and screen not in present:
                continue
            added = self._screen_blocks(obs, shared, screen)
            blocks.extend(added)
            for role, _, _ in added:
                active_roles[role] = phase == screen
        blocks.extend(self._map_blocks(obs, MERGED_UPPER_PHASE, map_encoding))
        count, device = len(phase), phase.device
        tokens = [self._role(self.cls.expand(count, -1, -1), 'cls')]
        masks = [torch.zeros(count, 1, dtype=torch.bool, device=device)]
        discards = [torch.zeros_like(masks[0])]
        spans, offset = {}, 1
        for role, token, pad in blocks:
            spans[role] = offset, offset + token.shape[1]
            offset += token.shape[1]
            active = active_roles.get(role)
            inactive = (torch.zeros_like(pad) if active is None
                        else (~active[:, None]).expand_as(pad))
            discard = inactive.clone()
            if role in ('deck', 'relic', 'selected'):
                discard = discard | pad
            if role == 'map_full':
                discard = discard | (pad & ~(obs['map_full_features'][..., 3] > .5))
            tokens.append(self._role(token, role))
            masks.append(pad | inactive)
            discards.append(discard)
        source, pad_mask = torch.cat(tokens, 1), torch.cat(masks, 1)
        discard = torch.cat(discards, 1)
        width = min(source.shape[1], active_widths[2])
        positions = torch.argsort(discard.to(torch.int32), dim=1, stable=True)[:, :width]
        gather = positions[:, :, None].expand(-1, -1, source.shape[-1])
        encoded = self.transformer(source.gather(1, gather),
                                   src_key_padding_mask=pad_mask.gather(1, positions))
        output = torch.zeros_like(source).scatter(1, gather, encoded)
        contextual = {role: output[:, begin:end] for role, (begin, end) in spans.items()}
        contextual['__active_roles__'] = active_roles
        return output[:, 0], contextual

    def _transform_tokens(self, source, pad_mask, spans, *, map_features=None, packed_width=None):
        if not self.training:
            return super()._transform_tokens(source, pad_mask, spans, map_features=map_features)
        # A key mask does NOT imply an unused query: a PAD card may still be
        # the explicit skip candidate. Preserve all pointer-head roles in full.
        discard = torch.zeros_like(pad_mask)
        for role in ('deck', 'relic', 'selected'):
            if role in spans:
                begin, end = spans[role]
                discard[:, begin:end] = pad_mask[:, begin:end]
        if 'map_full' in spans and map_features is not None:
            begin, end = spans['map_full']
            # Map scores consume choice flags, not room IDs. Preserve a choice
            # even when its ID is PAD; never infer action validity from identity.
            discard[:, begin:end] = pad_mask[:, begin:end] & ~(map_features[..., 3] > .5)
        width = int((~discard).sum(1).max().item()) if packed_width is None else packed_width
        positions = torch.argsort(discard.to(torch.int32), dim=1, stable=True)[:, :width]
        gather = positions[:, :, None].expand(-1, -1, source.shape[-1])
        packed = source.gather(1, gather)
        packed_mask = pad_mask.gather(1, positions)
        encoded = self.transformer(packed, src_key_padding_mask=packed_mask)
        # The original role spans and native candidate slots remain unchanged.
        return torch.zeros_like(source).scatter(1, gather, encoded)

class SharedTrainingEncoder(nn.TransformerEncoder):
    """Update-only autocast; master parameters and collection remain FP32."""
    update_precision = 'fp32'

    def forward(self, src, *args, **kwargs):
        if self.training and self.update_precision == 'fp16':
            if not src.is_cuda or src.dtype != torch.float32:
                raise ValueError('shared FP16 updates require CUDA FP32 activations')
            with torch.autocast('cuda', dtype=torch.float16):
                return super().forward(src, *args, **kwargs).float()
        return super().forward(src, *args, **kwargs)

class ScalarCombatNetwork(EntityCombatNetwork):
    encoder_type = SharedTrainingEncoder
    compact_training_tokens = False

    def __init__(self, space, config, card_embedding):
        super().__init__(space, config, card_embedding=card_embedding)
        # The old distribution predicts fight-local HP. Whole-run PPO requires
        # an unrestricted scalar in the unchanged strategic reward units.
        del self.distribution, self.transition
        self.value_head = nn.Sequential(nn.Linear(config.width, config.width),
                                       nn.GELU(), nn.Linear(config.width, 1))

    def _value(self, state, obs):
        return self.value_head(state), {}

    @staticmethod
    def required_entity_queries(obs):
        # A masked key can still be a legal query or a selected prefix member.
        # Keep native slot identities; gather/scatter only inside attention.
        legal = obs['combat_legal'].bool()
        targeted = legal[:, 1:91].reshape(-1, 15, 6)
        sources = targeted.any(-1)
        multi = C.JOINT_MULTI - C.JOINT_END
        return dict(
            hand=(obs['hand_ids'] != 0) | sources[:, :10]
                 | obs['select_hand_mask'].bool() | legal[:, multi:multi + 10],
            monster=(obs['monster_id'] != 0) | targeted.any(1)[:, :5],
            potion=(obs['potions'] != 0) | sources[:, 10:],
            relic=obs['relics'] != 0)

    def training_token_counts(self, obs):
        return 1 + 4 * self.config.pile_queries + sum(
            mask.sum(1) for mask in self.required_entity_queries(obs).values())

    def _encode_tokens(self, source, pad_mask, spans, obs):
        if not self.training or not self.compact_training_tokens:
            return super()._encode_tokens(source, pad_mask, spans, obs)
        keep = ~pad_mask
        for name, mask in self.required_entity_queries(obs).items():
            begin, end = spans[name]
            keep[:, begin:end] |= mask[:, :end - begin]
        width = int(keep.sum(1).max().item())
        positions = torch.argsort((~keep).int(), dim=1, stable=True)[:, :width]
        gather = positions[:, :, None].expand(-1, -1, source.shape[-1])
        encoded = self.norm(self.transformer(source.gather(1, gather),
            src_key_padding_mask=pad_mask.gather(1, positions)))
        return torch.zeros_like(source).scatter(1, gather, encoded)
