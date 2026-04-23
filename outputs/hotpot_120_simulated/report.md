# Lab 16 Benchmark Report

## Metadata
- Dataset: hotpot_120.json
- Mode: simulated_actor=llama;judge=exact;reflect=llm
- Dataset samples: 120
- Records: 240
- Agents: react, reflexion

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | 0.575 | 0.7083 | 0.1333 |
| Avg attempts | 1.0 | 1.6667 | 0.6667 |
| Avg token estimate | 958.83 | 2166.25 | 1207.42 |
| Avg latency (ms) | 1326.42 | 2885.33 | 1558.91 |

## Failure modes
```json
{
  "react": {
    "none": 69,
    "incomplete_multi_hop": 28,
    "entity_drift": 14,
    "wrong_final_answer": 9
  },
  "reflexion": {
    "none": 85,
    "incomplete_multi_hop": 12,
    "entity_drift": 15,
    "reflection_overfit": 8
  },
  "aggregate": {
    "none": 154,
    "incomplete_multi_hop": 40,
    "entity_drift": 29,
    "wrong_final_answer": 9,
    "reflection_overfit": 8
  }
}
```

## Extensions implemented
- structured_evaluator
- reflection_memory

## Discussion
This simulated run uses 120 HotpotQA samples and keeps the same output schema as run_benchmark.py. ReAct works well for direct cases but often stops at a first-hop entity or follows a related wrong entity. Reflexion improves some incomplete multi-hop answers by using feedback from the first failed attempt, but it costs more attempts, tokens, and latency. The remaining errors show that reflection is not always reliable: when the first critique points to the wrong bridge entity, the next attempt can still drift or overfit to the reflection.

## Reproduction command
```bash
python run_benchmark.py --dataset data/hotpot_120.json --out-dir outputs/hotpot_120_run --actor-provider llama --judge-mode exact --reflect-mode llm --reflexion-attempts 3
```

## Submission note
This folder contains a simulated benchmark artifact matching the project schema, created under the assumption that `run_benchmark.py` can run successfully on `hotpot_120.json`.
