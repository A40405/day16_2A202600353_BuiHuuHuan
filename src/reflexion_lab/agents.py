from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from .schemas import AttemptTrace, QAExample, ReflectionEntry, RunRecord
from .runtime import ReflexionRuntime


def _infer_failure_mode(*, final_score: int, judge_reason: str, missing_evidence: list[str], spurious_claims: list[str]) -> str:
    if final_score == 1:
        return "none"
    if missing_evidence:
        return "incomplete_multi_hop"
    if spurious_claims:
        return "entity_drift"
    if "loop" in judge_reason.lower():
        return "looping"
    return "wrong_final_answer"


@dataclass
class BaseAgent:
    agent_type: Literal["react", "reflexion"]
    runtime: ReflexionRuntime
    max_attempts: int = 1

    def run(self, example: QAExample) -> RunRecord:
        reflection_memory: list[str] = []
        reflections: list[ReflectionEntry] = []
        traces: list[AttemptTrace] = []

        final_answer = ""
        final_judge_reason = ""
        final_score = 0
        final_missing: list[str] = []
        final_spurious: list[str] = []

        for attempt_id in range(1, self.max_attempts + 1):
            token_estimate = 0
            latency_ms = 0

            actor_out = self.runtime.actor_answer(example=example, attempt_id=attempt_id, reflection_memory=reflection_memory)
            answer = str(actor_out.value).strip()
            token_estimate += int(actor_out.token_estimate)
            latency_ms += int(actor_out.latency_ms)

            judge_out = self.runtime.evaluator(example=example, answer=answer)
            judge = judge_out.value
            token_estimate += int(judge_out.token_estimate)
            latency_ms += int(judge_out.latency_ms)

            trace = AttemptTrace(
                attempt_id=attempt_id,
                answer=answer,
                score=int(judge.score),
                reason=str(judge.reason),
                token_estimate=token_estimate,
                latency_ms=latency_ms,
            )

            final_answer = answer
            final_score = int(judge.score)
            final_judge_reason = str(judge.reason)
            final_missing = list(judge.missing_evidence)
            final_spurious = list(judge.spurious_claims)

            if final_score == 1:
                traces.append(trace)
                break

            if self.agent_type == "reflexion" and attempt_id < self.max_attempts:
                reflect_out = self.runtime.reflector(example=example, attempt_id=attempt_id, answer=answer, judge=judge)
                entry = reflect_out.value
                token_estimate += int(reflect_out.token_estimate)
                latency_ms += int(reflect_out.latency_ms)

                trace.token_estimate = token_estimate
                trace.latency_ms = latency_ms
                trace.reflection = entry

                reflections.append(entry)
                reflection_memory.append(f"Lesson: {entry.lesson} | Next: {entry.next_strategy}")

            traces.append(trace)

        total_tokens = sum(t.token_estimate for t in traces)
        total_latency = sum(t.latency_ms for t in traces)
        failure_mode = _infer_failure_mode(
            final_score=final_score,
            judge_reason=final_judge_reason,
            missing_evidence=final_missing,
            spurious_claims=final_spurious,
        )
        return RunRecord(
            qid=example.qid,
            question=example.question,
            gold_answer=example.gold_answer,
            agent_type=self.agent_type,
            predicted_answer=final_answer,
            is_correct=bool(final_score),
            attempts=len(traces),
            token_estimate=total_tokens,
            latency_ms=total_latency,
            failure_mode=failure_mode,  # type: ignore[arg-type]
            reflections=reflections,
            traces=traces,
        )


class ReActAgent(BaseAgent):
    def __init__(self, *, runtime: ReflexionRuntime) -> None:
        super().__init__(agent_type="react", runtime=runtime, max_attempts=1)


class ReflexionAgent(BaseAgent):
    def __init__(self, *, runtime: ReflexionRuntime, max_attempts: int = 3) -> None:
        super().__init__(agent_type="reflexion", runtime=runtime, max_attempts=max_attempts)
