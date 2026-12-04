"""Does the exported GGUF answer like the adapter? Load the GGUF with transformers
(dequantized q8_0) and compare plans with the adapter run on the same cases."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from renat.bench import build_splits, parse_plan, score
from renat.prompt import messages

gguf_dir, gguf_file, ref = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
refs = {json.loads(l)["case_id"]: json.loads(l) for l in open(ref)}
cases = [c for c in build_splits()["locked"] if c["case_id"] in refs][:: max(1, 96 // n)][:n]
tok = AutoTokenizer.from_pretrained(gguf_dir, gguf_file=gguf_file)
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(gguf_dir, gguf_file=gguf_file, dtype=torch.float32).eval()
same_plan = same_score = 0
for i in range(0, len(cases), 4):
    ch = cases[i:i + 4]
    texts = [tok.apply_chat_template(messages(c), tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in ch]
    enc = tok(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
    for c, g in zip(ch, out[:, enc["input_ids"].shape[1]:]):
        o = tok.decode(g, skip_special_tokens=True)
        p, pr = parse_plan(o), parse_plan(refs[c["case_id"]]["output"])
        same_plan += int(p == pr)
        same_score += int(score(c, p)["full"] == refs[c["case_id"]]["score"]["full"])
print(json.dumps({"cases": len(cases), "identical_plan": same_plan, "same_full_score": same_score}))
