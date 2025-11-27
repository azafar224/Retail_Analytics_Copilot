# run_agent_hybrid.py
import argparse
import json
from agent.graph_hybrid import GraphHybrid
from tqdm import tqdm

def main(batch_path, out_path):
    g = GraphHybrid()
    inputs = []
    with open(batch_path, "r", encoding="utf-8") as f:
        for line in f:
            inputs.append(json.loads(line))
    outputs = []
    for item in tqdm(inputs):
        qid = item["id"]
        q = item["question"]
        fmt = item.get("format_hint", "")
        out = g.run_question(qid, q, fmt)
        outputs.append(out)
    with open(out_path, "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(json.dumps(o) + "\n")
    print(f"Wrote {len(outputs)} results to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    main(args.batch, args.out)
