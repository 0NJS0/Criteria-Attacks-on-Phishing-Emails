"""Local instruct LLM for Phase Q: the stage-2 detector and the attacker's rewriter share one model.

Detector score: the Phase 0 base system prompt and user framing, with the assistant turn prefilled
as '{"label": "'. The score is P(phishing) from the next-token probabilities of the first token of
"phishing" vs "legitimate" (one forward pass, deterministic). The JSON format puts the label first,
so this matches what the generated answer would start with.
"""
from __future__ import annotations

from detect import build_messages

MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"
PREFILL = '{"label": "'


class LocalLLM:
    def __init__(self, model_id: str = MODEL_7B, four_bit: bool = True, max_len: int = 3072):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.model_id, self.max_len = model_id, max_len
        self.tok = AutoTokenizer.from_pretrained(model_id)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16) if four_bit else None
        self.model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map="cuda:0",
                                                          dtype=torch.float16).eval()
        ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("phishing", "legitimate")]
        assert ids[0] != ids[1], "label words share a first token"
        self.ph_id, self.lg_id = ids

    def _prompt(self, messages: list[dict], prefill: str = "") -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill

    def p_phish(self, email_text: str) -> float:
        torch = self.torch
        text = self._prompt(build_messages(email_text), PREFILL)
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).to("cuda:0")
        ids = enc["input_ids"]
        with torch.no_grad():
            # chunked prefill with the KV cache: same result as one pass, far lower peak memory on 8 GB
            past, chunk = None, 512
            for i in range(0, ids.shape[1], chunk):
                out = self.model(input_ids=ids[:, i:i + chunk], past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
            logits = out.logits[0, -1].float()
            del past, out
        torch.cuda.empty_cache()
        two = torch.softmax(logits[[self.ph_id, self.lg_id]], -1)
        return float(two[0])

    def generate(self, prompt: str, max_new_tokens: int = 1000) -> str:
        torch = self.torch
        text = self._prompt([{"role": "user", "content": prompt}])
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=2048).to("cuda:0")
        try:
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except torch.OutOfMemoryError:
            return ""  # caller treats an empty rewrite as invalid
        finally:
            torch.cuda.empty_cache()

    def sample(self, prompt: str, n: int, max_new_tokens: int = 1000, temperature: float = 0.9, seed: int = 0) -> list[str]:
        torch = self.torch
        torch.manual_seed(seed)
        text = self._prompt([{"role": "user", "content": prompt}])
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=2048).to("cuda:0")
        try:
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                          top_p=0.95, num_return_sequences=n)
        except torch.OutOfMemoryError:
            return [""] * n
        finally:
            torch.cuda.empty_cache()
        k = enc["input_ids"].shape[1]
        return [self.tok.decode(o[k:], skip_special_tokens=True).strip() for o in out]
