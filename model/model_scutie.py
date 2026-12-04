import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast


class ScutieConfig(PretrainedConfig):
    model_type = "scutie"

    def __init__(self, hidden_size=768, num_hidden_layers=18, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = kwargs.get("vocab_size", 16384)
        self.num_attention_heads = kwargs.get("num_attention_heads", 12)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", "silu")
        self.intermediate_size = kwargs.get(
            "intermediate_size", math.floor(self.hidden_size * math.pi / 64) * 64
        )
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 8192)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e4)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.pad_token_id = kwargs.get("pad_token_id", 0)


def precompute_freqs_cis(dim: int, end: int = 8192, rope_theta: float = 1e4):
    freqs = 1.0 / (rope_theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    q_embed = (q * cos + rotate_half(q) * sin).to(q.dtype)
    k_embed = (k * cos + rotate_half(k) * sin).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    B, H, T, D = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(B, H, n_rep, T, D)
        .reshape(B, H * n_rep, T, D)
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)


class Attention(nn.Module):
    def __init__(self, config: ScutieConfig):
        super().__init__()
        self.num_key_value_heads = (
            config.num_attention_heads
            if config.num_key_value_heads is None
            else config.num_key_value_heads
        )
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_dim = config.num_attention_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.gate_dim = config.num_attention_heads
        self.Wqkvg = nn.Linear(
            config.hidden_size,
            self.q_dim + 2 * self.kv_dim + self.gate_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention") and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        B, T, _ = x.shape
        qkv = self.Wqkvg(x)
        Q, K, V, gate = qkv.split([self.q_dim, self.kv_dim, self.kv_dim, self.gate_dim], dim=-1)
        gate = gate.contiguous().view(B, T, self.n_local_heads, 1)

        Q = Q.view(B, T, self.n_local_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_local_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_local_kv_heads, self.head_dim).transpose(1, 2)

        Q, K = self.q_norm(Q), self.k_norm(K)

        cos, sin = position_embeddings
        Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        if past_key_value is not None:
            K = torch.cat([past_key_value[0], K], dim=2)
            V = torch.cat([past_key_value[1], V], dim=2)
        past_kv = (K, V) if use_cache else None

        K = repeat_kv(K, self.n_rep)
        V = repeat_kv(V, self.n_rep)

        if self.flash and (not self.is_causal or past_key_value is None or T == 1) \
                and (attention_mask is None or torch.all(attention_mask == 1)):
            use_sdpa_causal = self.is_causal and past_key_value is None and T > 1
            output = F.scaled_dot_product_attention(Q, K, V, is_causal=use_sdpa_causal)
        else:
            scores = (Q @ K.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal:
                scores[:, :, :, -T:] += torch.full(
                    (T, T), float("-inf"), device=scores.device
                ).triu(1)
            if attention_mask is not None:
                scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = F.softmax(scores, dim=-1).type_as(Q) @ V

        output = output.transpose(1, 2).contiguous()
        output = output * torch.sigmoid(gate)
        output = output.view(B, T, -1)
        output = self.o_proj(output)
        return output, past_kv


class FeedForward(nn.Module):
    def __init__(self, config: ScutieConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class ScutieBlock(nn.Module):
    def __init__(self, layer_id: int, config: ScutieConfig):
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value=past_key_value, use_cache=use_cache, attention_mask=attention_mask
        )
        hidden_states = hidden_states + residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


class ScutieModel(nn.Module):
    def __init__(self, config: ScutieConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([ScutieBlock(i, config) for i in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.head_dim, end=config.max_position_embeddings, rope_theta=config.rope_theta
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        T = input_ids.size(1)
        if hasattr(past_key_values, "layers"):
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].size(2) if past_key_values[0] is not None else 0

        if start_pos + T > self.config.max_position_embeddings:
            raise ValueError(
                f"位置索引越界：{start_pos} + {T} > max_position_embeddings="
                f"{self.config.max_position_embeddings}（本模型不支持 YaRN 外推，请截断输入）"
            )

        hidden_states = self.embed_tokens(input_ids)
        cos = self.freqs_cos[start_pos:start_pos + T]
        sin = self.freqs_sin[start_pos:start_pos + T]
        position_embeddings = (cos, sin)

        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states, position_embeddings,
                past_key_value=past_key_value, use_cache=use_cache, attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        return hidden_states, presents


class ScutieForCausalLM(PreTrainedModel):
    config_class = ScutieConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _no_split_modules = ["ScutieBlock"]

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def __init__(self, config: ScutieConfig = None):
        config = config or ScutieConfig()
        super().__init__(config)
        self.model = ScutieModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False,
                labels=None, **kwargs):
        hidden_states, past_key_values = self.model(
            input_ids, attention_mask=attention_mask, past_key_values=past_key_values,
            use_cache=use_cache
        )
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values)

    @staticmethod
    def _sample(logits, input_ids, temperature=0.85, top_k=50, top_p=0.9,
                repetition_penalty=1.0, do_sample=True):
        logits = logits.float()

        if repetition_penalty is not None and repetition_penalty != 1.0:
            score = torch.gather(logits, 1, input_ids)
            penalized = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            logits = logits.scatter(1, input_ids, penalized)

        if (not do_sample) or temperature is None or temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)

        if temperature != 1.0:
            logits = logits / temperature

        if top_k is not None and 0 < top_k < logits.size(-1):
            kth = torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
            cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cumulative > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            logits = logits.masked_fill(remove.scatter(1, sorted_indices, remove), float("-inf"))

        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=1024,
                 temperature=0.85, top_p=0.9, top_k=50, repetition_penalty=1.0,
                 do_sample=True, num_return_sequences=1, use_cache=True,
                 eos_token_id=None, pad_token_id=None, streamer=None, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs)
        if input_ids is None:
            raise ValueError("generate 需要 inputs 或 input_ids")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        device = input_ids.device

        config = self.config
        eos_token_id = config.eos_token_id if eos_token_id is None else eos_token_id
        pad_token_id = config.pad_token_id if pad_token_id is None else pad_token_id
        past_key_values = kwargs.pop("past_key_values", None)

        if num_return_sequences is None or num_return_sequences < 1:
            num_return_sequences = 1
        if num_return_sequences > 1:
            input_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat_interleave(num_return_sequences, dim=0)

        if attention_mask is not None:
            attention_mask = attention_mask.to(input_ids.device)
            if bool(torch.all(attention_mask == 1)):
                attention_mask = None

        max_len = config.max_position_embeddings
        if input_ids.shape[1] + max_new_tokens > max_len:
            if input_ids.shape[1] >= max_len:
                keep = max(min(input_ids.shape[1], max_len - max_new_tokens), 1)
                input_ids = input_ids[:, -keep:]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, -keep:]
            max_new_tokens = max(0, min(max_new_tokens, max_len - input_ids.shape[1]))

        streaming = streamer is not None and input_ids.shape[0] == 1
        if streaming:
            streamer.put(input_ids.cpu())

        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
        for _ in range(max_new_tokens):
            if past_key_values is None:
                feed_ids = input_ids
            else:
                feed_ids = input_ids[:, past_key_values[0][0].size(2):]

            outputs = self.forward(
                feed_ids, attention_mask=attention_mask,
                past_key_values=past_key_values, use_cache=use_cache
            )
            past_key_values = outputs.past_key_values if use_cache else None

            next_token = self._sample(
                outputs.logits[:, -1, :], input_ids,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, do_sample=do_sample
            )
            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), pad_token_id),
                    next_token
                )
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
                )
            if streaming:
                streamer.put(next_token.cpu())

            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if bool(finished.all()):
                    break

        if streaming:
            streamer.end()
        if kwargs.get("return_kv"):
            return {"generated_ids": input_ids, "past_kv": past_key_values}
        return input_ids
