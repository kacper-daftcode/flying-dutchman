#!/usr/bin/env python3
"""Discriminating probe for the F3 needle window ([H] 2026-08-22).

The free-decode teacher confabulated the vault keys. Three cells decide
between (a) raw-completion-mode behavior of a chat-tuned model (corpus
is raw by design — trajectory legitimate) and (b) a serving defect in
the stock FP8/DSA path (attention cannot retrieve at all):

  1. forced  — teacher-force the TRUE answer block after the prompt and
               read prompt_logprobs on the answer tokens: high prob of
               the true hex ⇒ the model attends fine, free-decode format
               threw it; near-flat ⇒ retrieval genuinely broken;
  2. chat    — the same needle task through the chat template,
               free-decode: retrieval success ⇒ (a);
  3. raw     — reproduce the original confabulation (engine sanity).
"""
import argparse
import base64
import hashlib
import json
import math

TRUE_KEYS = {
    "A": "sx_needle_vaultA_29169ca4f8181428",
    "B": "sx_needle_vaultB_37cc629acb97d07b",
    "C": "sx_needle_vaultC_20f09e78f062e591",
    "D": "sx_needle_vaultD_8b60c71720d7ade3",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tp", type=int, default=8)
    args = ap.parse_args()

    prompt = None
    with open(args.corpus, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(("format=", "#")) or not line.strip():
                continue
            wid, _mt, b64 = line.rstrip("\n").split("\t")
            if wid == "f3-needle-retrieval":
                prompt = base64.b64decode(b64).decode("utf-8")
    assert prompt is not None

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              max_logprobs=64, trust_remote_code=True,
              max_model_len=16384, gpu_memory_utilization=0.97,
              enforce_eager=True, disable_custom_all_reduce=True,
              kv_cache_dtype="fp8", max_num_batched_tokens=1024,
              max_num_seqs=1)
    tok = llm.get_tokenizer()

    # --- cell 3: raw free-decode (reproduction) --------------------------
    sp = SamplingParams(max_tokens=120, temperature=0.0)
    out = llm.generate([prompt], sp)[0].outputs[0]
    print("=== RAW free-decode (repro) ===")
    print(out.text[:400])

    # --- cell 1: teacher-forced true answer, prompt_logprobs -------------
    answer = (f"{TRUE_KEYS['A']}\n2. {TRUE_KEYS['B']}\n"
              f"3. {TRUE_KEYS['C']}\n4. {TRUE_KEYS['D']}\n")
    forced = prompt + answer
    n_prompt = len(tok(prompt)["input_ids"])
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    req = llm.generate([forced], sp)[0]
    plps = req.prompt_logprobs
    ids = req.prompt_token_ids
    print("=== FORCED true-answer prompt_logprobs (answer segment) ===")
    tot, n, worst = 0.0, 0, []
    for i in range(n_prompt, len(ids)):
        lp = plps[i][ids[i]].logprob if plps[i] and ids[i] in plps[i] else None
        if lp is None:
            continue
        t = tok.decode([ids[i]])
        tot += lp
        n += 1
        worst.append((lp, t))
    worst.sort()
    print(f"answer tokens: {n}, mean logprob {tot/max(n,1):.3f}, "
          f"ppl {math.exp(-tot/max(n,1)):.2f}")
    print("10 worst tokens:", [(f'{l:.2f}', repr(t)) for l, t in worst[:10]])

    # --- cell 2: chat template free-decode -------------------------------
    msgs = [{"role": "user", "content": prompt}]
    chat = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)
    sp = SamplingParams(max_tokens=400, temperature=0.0)
    out = llm.generate([chat], sp)[0].outputs[0]
    print("=== CHAT-template free-decode ===")
    txt = out.text
    hits = sum(1 for k in TRUE_KEYS.values() if k.split("_")[-1] in txt)
    print(f"true-key hits in output: {hits}/4")
    print(txt[-600:])


if __name__ == "__main__":
    main()
