#!/usr/bin/env python3
"""fd-teacher QTF/QREF producer — quality-ladder F3 window, fleet side
([H] 2026-08-22; request: FD internal/docs/quality-ladder-f3-window-request.md).

Produces the teacher pair on the FROZEN F3 corpus with the FP8 master as
the ONLY legal teacher (ladder spec §5.2):

  QTF  — frozen free-decode trajectory: per corpus window, greedy/temp=0
         completion (max_tokens from the corpus row), native token ids;
  QREF — teacher logprobs along EXACTLY that trajectory: per emitted
         position the top-64 logprob partition (token_id, logprob),
         raw softmax (temperature never rescales under greedy);
  MANIFEST — identity: corpus sha256 (fail-closed vs --corpus-sha),
         checkpoint digests (config/index/tokenizer), stack (vllm
         version, image), artifact sha256s.

Consumer contract name: fd-dual-confidence-gate-kld-matrix-v1
(Sinter `exl3_f42_gate.py` accepts an external QTF/QREF pair via env).
Serialization here is JSONL as documented above — flagged in the return
ledger row for consumer confirmation.

Run INSIDE the vLLM container on the teacher host (single sequential
requests — batch-invariant numerics):
    python3 fd_teacher_qtfqref.py --model /model \
        --corpus /corpus/quality-fd-f3-20260822-v1.tsv \
        --corpus-sha 0926ca909b22cfa933ef2ba1bfeba8245cd1f7b078005c15df2c3ee4e2c3e94e \
        --tp 8 --out /out
    (--dry-run parses + verifies the corpus without loading the model)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_corpus(path: str, expected_sha: str | None):
    sha = sha256_file(path)
    if expected_sha and sha != expected_sha:
        raise SystemExit(f"FAIL-CLOSED: corpus sha {sha} != expected "
                         f"{expected_sha}")
    windows = []
    fmt = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("format="):
                fmt = line.split("=", 1)[1]
                continue
            if line.startswith("#"):
                continue
            wid, max_tokens, b64 = line.split("\t")
            prompt = base64.b64decode(b64).decode("utf-8")
            windows.append(dict(id=wid, max_tokens=int(max_tokens),
                                prompt=prompt,
                                prompt_sha256=hashlib.sha256(
                                    prompt.encode("utf-8")).hexdigest()))
    assert fmt == "sinter-quality-corpus-v1", f"unknown corpus format {fmt}"
    return sha, windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--corpus-sha", default=None)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--eager", action="store_true",
                    help="enforce_eager (saves CUDA-graph memory on "
                         "tight-VRAM hosts)")
    ap.add_argument("--max-batched-tokens", type=int, default=1024,
                    help="chunked-prefill budget; bounds the MoE "
                         "profile-run workspace on tight-VRAM hosts")
    ap.add_argument("--forced-answers", default=None,
                    help="JSON {window_id: answer_text}: additionally "
                         "teacher-force prompt+answer and emit top-64 "
                         "partitions along the ANSWER tokens to "
                         "QREF_FORCED.jsonl (the 'direct retrieval "
                         "signal' cell for the needle window — the "
                         "free-decode trajectory of a chat-tuned teacher "
                         "is high-entropy at the raw-completion answer "
                         "branch and carries no true-key positions)")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    corpus_sha, windows = load_corpus(args.corpus, args.corpus_sha)
    print(f"corpus OK: sha256={corpus_sha} windows={len(windows)}")
    for w in windows:
        print(f"  {w['id']}: max_tokens={w['max_tokens']} "
              f"prompt_chars={len(w['prompt'])}")
    if args.dry_run:
        return

    os.makedirs(args.out, exist_ok=True)
    from vllm import LLM, SamplingParams
    import vllm

    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              max_logprobs=args.topk, trust_remote_code=True,
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem_util,
              enforce_eager=args.eager,
              disable_custom_all_reduce=True,
              kv_cache_dtype="fp8",
              max_num_batched_tokens=args.max_batched_tokens,
              max_num_seqs=1)

    qtf_path = os.path.join(args.out, "QTF.jsonl")
    qref_path = os.path.join(args.out, "QREF.jsonl")
    t0 = time.time()
    with open(qtf_path, "w") as fq, open(qref_path, "w") as fr:
        for w in windows:
            sp = SamplingParams(max_tokens=w["max_tokens"], temperature=0.0,
                                logprobs=args.topk)
            out = llm.generate([w["prompt"]], sp)[0]
            co = out.outputs[0]
            token_ids = [int(t) for t in co.token_ids]
            fq.write(json.dumps(dict(
                id=w["id"], prompt_sha256=w["prompt_sha256"],
                prompt_tokens=len(out.prompt_token_ids),
                completion_token_ids=token_ids,
                finish_reason=co.finish_reason)) + "\n")
            for pos, (tid, lp) in enumerate(zip(token_ids, co.logprobs)):
                top = sorted(((int(k), float(v.logprob))
                              for k, v in lp.items()),
                             key=lambda x: x[1], reverse=True)
                fr.write(json.dumps(dict(
                    id=w["id"], pos=pos, token_id=tid,
                    top=[[t, round(l, 6)] for t, l in top[:args.topk]]))
                    + "\n")
            print(f"{w['id']}: {len(token_ids)} tokens "
                  f"({co.finish_reason}) elapsed={time.time()-t0:.0f}s",
                  flush=True)

    forced_art = None
    if args.forced_answers:
        with open(args.forced_answers) as ff:
            forced_map = json.load(ff)
        by_id = {w["id"]: w for w in windows}
        fpath = os.path.join(args.out, "QREF_FORCED.jsonl")
        with open(fpath, "w") as fo:
            for wid, answer in forced_map.items():
                w = by_id[wid]
                full = w["prompt"] + answer
                n_prompt = len(llm.get_tokenizer()(w["prompt"])["input_ids"])
                sp = SamplingParams(max_tokens=1, temperature=0.0,
                                    prompt_logprobs=args.topk)
                req = llm.generate([full], sp)[0]
                ids = req.prompt_token_ids
                for pos, i in enumerate(range(n_prompt, len(ids))):
                    lp = req.prompt_logprobs[i]
                    top = sorted(((int(k), float(v.logprob))
                                  for k, v in lp.items()),
                                 key=lambda x: x[1], reverse=True)
                    fo.write(json.dumps(dict(
                        id=f"{wid}#forced", pos=pos, token_id=int(ids[i]),
                        top=[[t, round(l, 6)] for t, l in
                             top[:args.topk]])) + "\n")
                print(f"{wid}#forced: {len(ids)-n_prompt} answer tokens",
                      flush=True)
        forced_art = dict(file="QREF_FORCED.jsonl",
                          sha256=sha256_file(fpath),
                          answers_sha256=sha256_file(args.forced_answers))

    manifest = dict(
        contract="fd-dual-confidence-gate-kld-matrix-v1",
        producer="fd_teacher_qtfqref.py (fleet, F3 window request "
                 "2026-08-22)",
        teacher="master FP8 (the only legal quality reference — ladder "
                "spec §5.2)",
        corpus=dict(file=os.path.basename(args.corpus), sha256=corpus_sha),
        checkpoint=dict(
            path=args.model,
            config_sha256=sha256_file(os.path.join(args.model,
                                                   "config.json")),
            index_sha256=sha256_file(os.path.join(
                args.model, "model.safetensors.index.json")),
            tokenizer_sha256=sha256_file(os.path.join(args.model,
                                                      "tokenizer.json")),
        ),
        stack=dict(vllm=vllm.__version__,
                   image=os.environ.get("TEACHER_IMAGE", "unknown"),
                   tp=args.tp, greedy=True, temperature=0.0,
                   topk=args.topk),
        artifacts=dict(
            qtf=dict(file="QTF.jsonl", sha256=sha256_file(qtf_path)),
            qref=dict(file="QREF.jsonl", sha256=sha256_file(qref_path)),
            **({"qref_forced": forced_art} if forced_art else {}),
        ),
        produced_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as fm:
        json.dump(manifest, fm, indent=1)
    print("DONE:", json.dumps(manifest["artifacts"]))


if __name__ == "__main__":
    main()
