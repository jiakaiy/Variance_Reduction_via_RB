from __future__ import annotations
import importlib
import re
from pathlib import Path
import torch
from rb_diffusion_rl.models.lora import add_lora
from rb_diffusion_rl.data.prompts import create_prompt


MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"


class LLaDA:
    def __init__(self, model, tokenizer, args, model_id="synthetic-test-only", mask_id=126336):
        # LLaDA pads its output vocabulary beyond len(tokenizer).
        head = (
            model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.head
        )
        vocab_size = head.weight.shape[0]
        if not 0 <= mask_id < vocab_size:
            raise ValueError("MASK token outside vocabulary")
        if args.top_k > vocab_size - 1:
            raise ValueError("Support larger than non-MASK vocabulary")
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.model_id = model_id
        self.mask_id = mask_id
        self.device = next(model.parameters()).device
        self.lora_params, self.target_modules = add_lora(model, args)
        self.model_version = 0

    def tokenize_prompt(self, task, args=None):
        args = args or self.args
        messages = create_prompt(task, args.prompt_template)
        prompt_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if len(prompt_ids) > args.max_prompt_length:
            raise ValueError(
                f"Prompt {task['id']} has {len(prompt_ids)} tokens; prompt cannot be truncated"
            )
        return list(prompt_ids)

    def get_logits(self, input_ids, positions):
        """Select active positions from a rollout batch or a single sequence."""
        single = input_ids.ndim == 1
        if single:
            input_ids = input_ids.unsqueeze(0)
        out = self.model(input_ids=input_ids.to(self.device), use_cache=False, return_dict=True)
        rows = torch.arange(len(input_ids), device=self.device)[:, None]
        logits = out.logits[rows, positions.to(self.device)].float()
        return logits[0] if single else logits

    def get_candidate_logits(self, input_ids, positions, ids):
        """Replay states with different active counts on their frozen supports."""
        if input_ids.ndim == 1:
            return self.get_logits(input_ids, positions).gather(-1, ids.to(self.device))
        rows, columns = positions
        out = self.model(input_ids=input_ids.to(self.device), use_cache=False, return_dict=True)
        # Index [state, position, token] together to avoid another [active, vocab] tensor.
        return out.logits[
            rows.to(self.device)[:, None], columns.to(self.device)[:, None], ids.to(self.device)
        ].float()

    def decode(self, completion_ids):
        eos = self.tokenizer.eos_token_id
        if eos is not None and eos in completion_ids:
            completion_ids = completion_ids[: completion_ids.index(eos)]
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True)


def load_model_and_tokenizer(model_dir, args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Real LLaDA requires an allocated GPU; CPU tests use an explicitly synthetic model"
        )
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    root = Path(model_dir)
    # This optional label is recorded once before training, never recomputed here.
    path = root / "model.sha256"
    model_id = MODEL_ID
    if path.is_file():
        model_id = path.read_text().strip()
        if not re.fullmatch("[0-9a-f]{64}", model_id):
            raise ValueError(f"Invalid model ID in {path}")
    hf_config = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    if getattr(hf_config, "d_model", None) != 4096 or getattr(hf_config, "n_layers", None) != 32:
        raise ValueError("Not the expected LLaDA-8B configuration")
    hf_config.flash_attention = False
    hf_config.use_cache = False
    model = AutoModel.from_pretrained(
        root,
        config=hf_config,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    model = LLaDA(model, tokenizer, args, model_id)
    if args.gradient_checkpointing:
        inner = model.model.model
        module = importlib.import_module(type(inner).__module__)
        enum = getattr(module, "ActivationCheckpointingStrategy", None)
        if enum is None or not hasattr(inner, "set_activation_checkpointing"):
            raise RuntimeError(
                "Checkpoint API not found; stop rather than silently disabling memory control"
            )
        inner.set_activation_checkpointing(enum.whole_layer)

    return model
