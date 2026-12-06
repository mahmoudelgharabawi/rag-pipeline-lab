import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from my_rag.trace import get_logger

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
log = get_logger("my_rag.llm")


class LLMClient:
    """Loaded once per process. Call generate() for each request."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading local model %s on %s", MODEL_ID, self.device)
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(self.device)
        self.model.eval()
        log.info("Local model ready in %.1fs", time.perf_counter() - started)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        system: str = "You are a helpful assistant.",
    ) -> str:
        log.info("Generating up to %s new tokens from a %s-character prompt", max_new_tokens, len(prompt))
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        reply = self.tokenizer.decode(
            output_ids[0, inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        )
        reply = reply.strip()
        new_tokens = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
        log.info("Generated %s tokens in %.1fs", new_tokens, time.perf_counter() - started)
        log.info("Model reply: %s", reply.replace("\n", " | "))
        return reply
