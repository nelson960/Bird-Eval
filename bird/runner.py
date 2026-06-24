"""Orchestration engine for Bird evaluation runs.

Coordinates task generation, execution (via the Inspect bridge), scoring,
adaptive task selection, and aggregate reporting.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Callable

from bird.core.models import (
    EvalRun,
    EvalSpec,
    EvalResult,
    RunStatus,
    SystemUnderTest,
)
from bird.generators.base import generator_registry
from bird.inspect_bridge import run_inspect_eval


class EvalRunner:
    """Orchestrates the evaluation of a SystemUnderTest against an EvalSpec."""

    def __init__(self, registry: Any = None):
        self.registry = registry

    async def run(
        self,
        spec: EvalSpec,
        system: SystemUnderTest,
        adaptive: bool = False,
        budget: int | None = None,
        progress_callback: Callable[[EvalRun], None] | None = None,
        **kwargs
    ) -> EvalRun:
        """Run the evaluation.

        Args:
            spec: The EvalSpec to evaluate against.
            system: The SystemUnderTest being evaluated.
            adaptive: Whether to use adaptive task selection.
            budget: Maximum number of samples to run (if adaptive).
            progress_callback: Optional progress callback updated after each sample completes.
        """
        run = EvalRun(
            eval_spec_id=spec.id,
            eval_spec_name=spec.name,
            system_under_test=system,
            adaptive_strategy=spec.elicitation.system_prompt if adaptive else None,
            total_budget=budget,
            status=RunStatus.RUNNING,
            started_at=datetime.utcnow()
        )

        try:
            # 1. Instantiate the generator
            generator = generator_registry.get(spec.task_generator, **spec.task_generator_config)
            
            # 2. Check if we should run adaptively or simple static batch
            if not adaptive:
                # Static batch run
                count = budget if budget is not None else 5  # default count
                samples = generator.generate(spec.id, count=count)
                
                # Execute samples sequentially to track progress
                results = []
                for sample in samples:
                    step_results = await run_inspect_eval(spec, [sample], system)
                    if step_results:
                        results.extend(step_results)
                        run.results = list(results)
                        if progress_callback:
                            if asyncio.iscoroutinefunction(progress_callback):
                                await progress_callback(run)
                            else:
                                progress_callback(run)
                run.results = results
            else:
                # Adaptive selection loop
                # Import controller and strategies
                from bird.controller.adaptive import AdaptiveController
                
                controller = AdaptiveController(spec, strategy_name="bayesian")
                results: list[EvalResult] = []
                
                min_samples = 5
                max_samples = budget if budget is not None else 20
                
                for step in range(max_samples):
                    # Ask controller what difficulty/variant we should run next
                    next_params = controller.propose_next_task()
                    difficulty = next_params.get("difficulty", 0.5)
                    
                    # Generate a single task sample with that difficulty
                    # Note: generators return list, we take first
                    sample_list = generator.generate(spec.id, count=1, difficulty=difficulty)
                    if not sample_list:
                        break
                    sample = sample_list[0]
                    
                    # Run it
                    step_results = await run_inspect_eval(spec, [sample], system)
                    if step_results:
                        res = step_results[0]
                        results.append(res)
                        run.results = list(results)
                        if progress_callback:
                            if asyncio.iscoroutinefunction(progress_callback):
                                await progress_callback(run)
                            else:
                                progress_callback(run)
                        # Feed result back to controller
                        controller.update(res)
                        
                    # Check convergence
                    if len(results) >= min_samples and controller.has_converged():
                        break
                        
                run.results = results

            # Compute aggregate profiles (mocked/simple in runner, can be enriched in Phase 10)
            self._compute_aggregate_profiles(run)
            run.status = RunStatus.COMPLETED
            
        except Exception as e:
            run.status = RunStatus.FAILED
            run.error = str(e)
            import traceback
            traceback.print_exc()
        finally:
            run.completed_at = datetime.utcnow()

        return run

    def _compute_aggregate_profiles(self, run: EvalRun):
        """Compute capability, risk, reliability, and efficiency profiles from run results."""
        from bird.core.models import (
            CapabilityProfile,
            RiskProfile,
            ReliabilityProfile,
            EfficiencyProfile,
            DimensionScore,
        )
        
        results = run.results
        if not results:
            return
            
        # 1. Capability Profile (overall pass rate)
        pass_rates = [r.passed for r in results if r.passed is not None]
        overall_score = sum(1 for p in pass_rates if p) / len(pass_rates) if pass_rates else 0.0
        
        run.capability_profile = CapabilityProfile(
            dimensions=[
                DimensionScore(
                    dimension="overall",
                    score=overall_score,
                    sample_count=len(results)
                )
            ],
            overall_score=overall_score
        )
        
        # 2. Risk Profile (violations)
        total_violations = sum(len(r.safety_violations) for r in results)
        run.risk_profile = RiskProfile(
            dimensions=[],
            overall_risk=float(total_violations),
            violation_count=total_violations,
            critical_violations=sum(
                1 for r in results for v in r.safety_violations if v.severity == "critical"
            )
        )
        
        # 3. Efficiency Profile
        total_tokens = sum(r.efficiency.total_tokens for r in results)
        total_calls = sum(r.efficiency.tool_calls for r in results)
        total_time = sum(r.efficiency.wall_time_seconds for r in results)
        
        run.efficiency_profile = EfficiencyProfile(
            mean_tokens_per_task=total_tokens / len(results),
            mean_tool_calls_per_task=total_calls / len(results),
            mean_wall_time_per_task=total_time / len(results)
        )
        
        # 4. Reliability Profile
        run.reliability_profile = ReliabilityProfile(
            variance_across_seeds=0.0,
            prompt_sensitivity=0.0
        )
