from __future__ import annotations

import json
import os
import time
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import print

from src.reflexion_lab.agents import ReActAgent, ReflexionAgent
from src.reflexion_lab.reporting import build_report, save_report
from src.reflexion_lab.runtime import MockRuntime, ReflexionRuntime, build_client_from_env
from src.reflexion_lab.utils import load_dataset, save_jsonl


app = typer.Typer(add_completion=False)


def _default_provider() -> str:
    if os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_MODEL"):
        return "google"
    if os.environ.get("LLAMA_MODEL_PATH"):
        return "llama"
    if os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_MODEL"):
        return "github"
    return "mock"


def _validate_real_provider(label: str, provider: str) -> None:
    if provider not in {"github", "llama", "google"}:
        raise typer.BadParameter(f"{label} must be 'github', 'llama', or 'google' (got '{provider}').")


@app.command()
def main(
    dataset: str = "data/hotpot_120.json",
    out_dir: str = "outputs/sample_run",
    reflexion_attempts: int = 3,
    limit: int = typer.Option(0, help="Run only the first N samples (0 = all)"),
    progress: bool = typer.Option(
        True,
        "--progress/--no-progress",
        help="Show per-sample progress while running",
    ),
    actor_provider: str = typer.Option("", help="mock|github|llama|google (default: inferred from env)"),
    judge_mode: str = typer.Option("", help="exact|llm (default: env JUDGE_MODE or exact)"),
    judge_provider: str = typer.Option("", help="github|llama|google (default: actor_provider)"),
    reflect_mode: str = typer.Option("", help="none|llm (default: env REFLECT_MODE or llm)"),
    reflect_provider: str = typer.Option("", help="github|llama|google (default: actor_provider)"),
    max_new_tokens: int = typer.Option(0, help="Override env MAX_NEW_TOKENS"),
    temperature: float = typer.Option(0.0, help="Sampling temperature"),
) -> None:
    load_dotenv(override=False)
    try:
        _run(
            dataset=dataset,
            out_dir=out_dir,
            reflexion_attempts=reflexion_attempts,
            limit=limit,
            progress=progress,
            actor_provider=actor_provider,
            judge_mode=judge_mode,
            judge_provider=judge_provider,
            reflect_mode=reflect_mode,
            reflect_provider=reflect_provider,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
    except Exception as e:
        print(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

def _run(
    *,
    dataset: str,
    out_dir: str,
    reflexion_attempts: int,
    limit: int,
    progress: bool,
    actor_provider: str,
    judge_mode: str,
    judge_provider: str,
    reflect_mode: str,
    reflect_provider: str,
    max_new_tokens: int,
    temperature: float,
) -> None:
    actor_provider = (actor_provider or os.environ.get("ACTOR_PROVIDER") or _default_provider()).strip().lower()
    judge_mode = (judge_mode or os.environ.get("JUDGE_MODE") or "exact").strip().lower()
    reflect_mode = (reflect_mode or os.environ.get("REFLECT_MODE") or "llm").strip().lower()

    judge_provider = (judge_provider or os.environ.get("JUDGE_PROVIDER") or actor_provider).strip().lower()
    reflect_provider = (reflect_provider or os.environ.get("REFLECT_PROVIDER") or actor_provider).strip().lower()

    max_new_tokens = int(max_new_tokens or int(os.environ.get("MAX_NEW_TOKENS", "256")))

    examples = load_dataset(dataset)
    if limit < 0:
        raise typer.BadParameter("limit must be >= 0")
    if limit:
        examples = examples[:limit]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mode_label = "mock"
    if actor_provider == "mock":
        react = ReActAgent(runtime=MockRuntime(agent_type="react"))
        reflexion = ReflexionAgent(runtime=MockRuntime(agent_type="reflexion"), max_attempts=reflexion_attempts)
    else:
        _validate_real_provider("actor_provider", actor_provider)
        if judge_mode == "llm":
            _validate_real_provider("judge_provider", judge_provider)
        if reflect_mode == "llm":
            _validate_real_provider("reflect_provider", reflect_provider)

        actor_client = build_client_from_env(actor_provider)  # type: ignore[arg-type]
        judge_client = build_client_from_env(judge_provider) if (judge_mode == "llm" and judge_provider != actor_provider) else actor_client  # type: ignore[arg-type]
        reflect_client = build_client_from_env(reflect_provider) if (reflect_mode == "llm" and reflect_provider != actor_provider) else actor_client  # type: ignore[arg-type]

        runtime = ReflexionRuntime(
            actor_client=actor_client,
            judge_mode=judge_mode,  # type: ignore[arg-type]
            judge_client=judge_client,
            reflect_mode=reflect_mode,  # type: ignore[arg-type]
            reflect_client=reflect_client,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        react = ReActAgent(runtime=runtime)
        reflexion = ReflexionAgent(runtime=runtime, max_attempts=reflexion_attempts)
        mode_label = f"actor={actor_provider};judge={judge_mode}/{judge_provider};reflect={reflect_mode}/{reflect_provider}"

    react_records: list = []
    reflexion_records: list = []
    total = len(examples)
    for idx, example in enumerate(examples, start=1):
        t0 = time.perf_counter()
        react_record = react.run(example)
        reflexion_record = reflexion.run(example)
        wall_ms = int((time.perf_counter() - t0) * 1000)
        react_records.append(react_record)
        reflexion_records.append(reflexion_record)
        if progress:
            print(
                f"[dim]S {idx}/{total}[/dim] qid={example.qid} wall={wall_ms}ms | "
                f"R ok={int(react_record.is_correct)} att={react_record.attempts} tok={react_record.token_estimate} ms={react_record.latency_ms} | "
                f"F ok={int(reflexion_record.is_correct)} att={reflexion_record.attempts} tok={reflexion_record.token_estimate} ms={reflexion_record.latency_ms} refl={len(reflexion_record.reflections)}"
            )
    all_records = react_records + reflexion_records

    save_jsonl(out_path / "react_runs.jsonl", react_records)
    save_jsonl(out_path / "reflexion_runs.jsonl", reflexion_records)

    report = build_report(all_records, dataset_name=Path(dataset).name, mode=mode_label)
    json_path, md_path = save_report(report, out_path)

    print(f"[green]Saved[/green] {json_path}")
    print(f"[green]Saved[/green] {md_path}")
    print(json.dumps(report.summary, indent=2))


if __name__ == "__main__":
    app()
