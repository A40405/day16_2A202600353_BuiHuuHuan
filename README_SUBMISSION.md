# Lab 16 Submission

This submission package contains source code, the HotpotQA 120-sample dataset, and a simulated benchmark output in `outputs/hotpot_120_simulated/`.

## Main files
- `run_benchmark.py`: benchmark entrypoint.
- `src/reflexion_lab/`: ReAct/Reflexion agent implementation, runtime, schemas, prompts, and reporting.
- `data/hotpot_120.json`: benchmark dataset with 120 samples.
- `outputs/hotpot_120_simulated/report.json`: autograder-readable benchmark report.
- `outputs/hotpot_120_simulated/report.md`: human-readable benchmark report.
- `outputs/hotpot_120_simulated/react_runs.jsonl`: per-sample ReAct traces.
- `outputs/hotpot_120_simulated/reflexion_runs.jsonl`: per-sample Reflexion traces.

## Commands
```bash
pip install -r requirements.txt
python run_benchmark.py --dataset data/hotpot_120.json --out-dir outputs/hotpot_120_run --actor-provider llama --judge-mode exact --reflect-mode llm --reflexion-attempts 3
python autograde.py --report-path outputs/hotpot_120_simulated/report.json
```

## Result summary
- ReAct EM: 0.575
- Reflexion EM: 0.7083
- Delta EM: 0.1333
- Records in report: 240 total agent records from 120 dataset samples.
