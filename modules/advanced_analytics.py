"""Advanced Analytics Engine for SmartPrompt AI (Enhancements 1, 2, and 3).

Provides:
- Enhancement 1: Natural Language Data Query with multi-turn follow-up context,
  strict schema-allowlisted execution via Pandas/Module 6, and optional Gemini
  intent planning (never sending raw dataset rows to external APIs).
- Enhancement 2: AI-Powered Business Insights grounded strictly in deterministic
  calculations (trends, significant swings, segment leaders/laggards, correlations,
  outliers, and actionable recommendations backed by computed evidence).
- Enhancement 3: Advanced Statistical Analysis (descriptive statistics with
  skewness/kurtosis/IQR outliers, Pearson & Spearman correlations with p-values,
  group-wise distributions, and Welch's t-test / One-Way ANOVA hypothesis testing).
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from config.logging_config import get_logger
from config.mode_manager import ModeManager
from config.settings import Settings, get_settings
from modules.analysis_engine import AnalysisResult, execute_analysis
from modules.dataset_profiler import DatasetProfileResult, profile_dataframe
from modules.prompt_optimizer import AnalyticalTaskPlan, optimize_prompt
from modules.validator import validate_ai_answer, validate_analysis_result
from modules.visualization import generate_chart_for_analysis, recommend_visualizations

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exact Statistical Distribution Helpers (Pure Math — No SciPy Dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_tailed_p(t_stat: float, df: float) -> float:
    if not math.isfinite(t_stat) or df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return float(max(0.0, min(1.0, _regularized_incomplete_beta(x, df / 2.0, 0.5))))


def _f_upper_tail_p(f_stat: float, df1: float, df2: float) -> float:
    if not math.isfinite(f_stat) or f_stat <= 0 or df1 <= 0 or df2 <= 0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return float(max(0.0, min(1.0, _regularized_incomplete_beta(x, df2 / 2.0, df1 / 2.0))))


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _fmt_num(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.2f}"
    if abs(val) == int(abs(val)):
        return str(int(val))
    return f"{val:.4f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Optional Server-Side Gemini Helper (Schema & Computed Metrics Only)
# ---------------------------------------------------------------------------


def _call_gemini_json(
    prompt: str,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Invoke server-side Gemini SDK safely when online mode & API key are available."""
    cfg = settings or get_settings()
    caps = ModeManager(cfg).resolve(strict_online=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or cfg.online_ai_api_key
    if not caps.use_external_ai or not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=cfg.online_ai_model or "gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            return None
        return json.loads(raw_text)
    except Exception as exc:
        logger.warning("Optional Gemini call fell back to local engine: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Enhancement 1: Natural Language Data Query (with Multi-Turn Context)
# ---------------------------------------------------------------------------


ALLOWED_INTENTS = {
    "aggregation",
    "ranking",
    "comparison",
    "trend_analysis",
    "distribution_analysis",
    "correlation",
    "missing_value_analysis",
    "anomaly_analysis",
}
ALLOWED_AGGS = {"sum", "mean", "median", "min", "max", "count"}
ALLOWED_GRANULARITIES = {"day", "week", "month", "quarter", "year"}


def generate_example_questions(profile: DatasetProfileResult) -> list[str]:
    """Generate schema-grounded natural-language example questions for a dataset."""
    questions: list[str] = []
    metric = profile.numerical_columns[0] if profile.numerical_columns else None
    second_metric = profile.numerical_columns[1] if len(profile.numerical_columns) > 1 else None
    cat = profile.categorical_columns[0] if profile.categorical_columns else None
    second_cat = profile.categorical_columns[1] if len(profile.categorical_columns) > 1 else None
    date_col = profile.datetime_columns[0] if profile.datetime_columns else None

    if metric and cat:
        questions.append(f"Which {cat} generated the highest {metric}?")
        questions.append(f"Identify the top 5 {cat} by {metric}")
        questions.append(f"Which {cat} has the lowest {metric}?")
    if metric:
        questions.append(f"What is the average {metric}?")
    if metric and date_col:
        questions.append(f"Show the monthly {metric} trend over {date_col}")
    elif metric and second_cat:
        questions.append(f"Compare average {metric} across {second_cat}")
    if metric and second_metric:
        questions.append(f"What is the correlation between {metric} and {second_metric}?")
    if not questions:
        questions.append("Show missing value counts across all columns")
    return questions[:6]


def _is_follow_up_question(question: str) -> bool:
    q = question.strip().lower()
    if len(q.split()) <= 8 and any(
        token in q
        for token in [
            "what about",
            "how about",
            "instead",
            "lowest",
            "bottom",
            "highest",
            "top ",
            "average",
            "mean",
            "median",
            "total",
            "sum",
            "monthly",
            "quarterly",
            "yearly",
            "weekly",
            "trend",
            "compare",
            "by ",
            "break it down",
            "same",
            "previous",
            "that",
            "them",
            "it",
        ]
    ):
        return True
    return bool(re.match(r"^(and|now|also|instead|show|what about|how about)\b", q))


def _resolve_plan_with_followup_and_llm(
    question: str,
    profile: DatasetProfileResult,
    previous_context: dict[str, Any] | None,
    use_online_llm: bool,
    settings: Settings | None,
) -> tuple[Any, AnalyticalTaskPlan, bool, str]:
    """Build a strictly schema-allowlisted task plan with optional follow-up & Gemini planning."""
    q_lower = question.strip().lower()
    all_cols = set(profile.column_names)
    num_cols = set(profile.numerical_columns)
    cat_cols = set(profile.categorical_columns)
    dt_cols = set(profile.datetime_columns)

    opt_result = optimize_prompt(
        user_prompt=question,
        profile=profile,
        use_online_llm=False,
        settings=settings,
    )
    plan = opt_result.task_plan
    used_followup = False
    planner_source = "deterministic_engine"

    # 1. Optional Gemini planning (schema metadata only, never raw rows)
    if use_online_llm:
        schema_ctx = {
            "dataset_name": profile.dataset_name,
            "row_count": profile.row_count,
            "numerical_columns": profile.numerical_columns,
            "categorical_columns": profile.categorical_columns,
            "datetime_columns": profile.datetime_columns,
            "previous_context": previous_context,
        }
        llm_prompt = (
            "You are a strict analytical query planner. Convert the user's question into a JSON plan "
            "using ONLY exact column names from the schema below. Never invent columns.\n"
            f"Schema: {json.dumps(schema_ctx)}\n"
            f"Question: {question}\n"
            "Return JSON with keys: intent (one of aggregation, ranking, comparison, trend_analysis, "
            "distribution_analysis, correlation, missing_value_analysis), metric_column (string or null), "
            "group_column (string or null), date_column (string or null), aggregation (sum|mean|median|min|max|count|null), "
            "sort_order (ascending|descending|null), limit (integer 1-50 or null), "
            "time_granularity (day|week|month|quarter|year|null), is_follow_up (boolean)."
        )
        ai_plan = _call_gemini_json(llm_prompt, settings=settings)
        if isinstance(ai_plan, dict):
            intent = ai_plan.get("intent")
            metric = ai_plan.get("metric_column")
            group = ai_plan.get("group_column")
            date_c = ai_plan.get("date_column")
            agg = ai_plan.get("aggregation")
            sort_order = ai_plan.get("sort_order")
            limit = ai_plan.get("limit")
            gran = ai_plan.get("time_granularity")

            updates: dict[str, Any] = {}
            if isinstance(intent, str) and intent in ALLOWED_INTENTS:
                updates["intent"] = intent
            if isinstance(metric, str) and metric in num_cols:
                updates["metric_column"] = metric
            if isinstance(group, str) and group in (cat_cols | all_cols):
                updates["group_column"] = group
            if isinstance(date_c, str) and date_c in dt_cols:
                updates["date_column"] = date_c
            if isinstance(agg, str) and agg in ALLOWED_AGGS:
                updates["aggregation"] = agg
            if sort_order in {"ascending", "descending"}:
                updates["sort_order"] = sort_order
            if isinstance(limit, int) and 1 <= limit <= 50:
                updates["limit"] = limit
            if isinstance(gran, str) and gran in ALLOWED_GRANULARITIES:
                updates["time_granularity"] = gran
            if updates:
                plan = replace(plan, **updates)
                planner_source = "gemini_schema_planner"
                if ai_plan.get("is_follow_up"):
                    used_followup = True

    # 2. Follow-up context inheritance when user omits metric/group/date
    if previous_context and _is_follow_up_question(question):
        prev_metric = previous_context.get("metric_column")
        prev_group = previous_context.get("group_column")
        prev_date = previous_context.get("date_column")
        prev_agg = previous_context.get("aggregation")

        mentioned_cols = [c for c in profile.column_names if c.lower() in q_lower]
        updates = {}
        if not any(c in num_cols for c in mentioned_cols) and prev_metric in num_cols:
            updates["metric_column"] = prev_metric
            used_followup = True
        if (
            not any(c in cat_cols for c in mentioned_cols)
            and prev_group in cat_cols
            and plan.intent in {"ranking", "comparison", "aggregation"}
            and not any(k in q_lower for k in ["overall", "total average", "all rows"])
        ):
            updates["group_column"] = prev_group
            used_followup = True
        if plan.intent == "trend_analysis" and not plan.date_column and prev_date in dt_cols:
            updates["date_column"] = prev_date
            used_followup = True
        if not plan.aggregation and prev_agg in ALLOWED_AGGS:
            updates["aggregation"] = prev_agg

        # Explicit follow-up polarity & limit overrides
        if any(k in q_lower for k in ["lowest", "bottom", "worst", "least", "smallest"]):
            updates["sort_order"] = "ascending"
            if plan.intent in {"aggregation", "comparison"}:
                updates["intent"] = "ranking"
        elif any(k in q_lower for k in ["highest", "top", "best", "most", "largest"]):
            updates["sort_order"] = "descending"
            if plan.intent in {"aggregation", "comparison"}:
                updates["intent"] = "ranking"

        m_limit = re.search(r"\b(?:top|bottom|first|last)\s+(\d{1,2})\b", q_lower)
        if m_limit:
            updates["limit"] = max(1, min(50, int(m_limit.group(1))))

        if updates:
            plan = replace(plan, **updates)

    return opt_result, plan, used_followup, planner_source


def _build_direct_answer(
    question: str,
    analysis_result: AnalysisResult,
    plan: AnalyticalTaskPlan,
) -> str:
    if analysis_result.status != "completed":
        return f"Unable to complete query cleanly: {analysis_result.explanation}"

    summary = analysis_result.summary_metrics
    table = analysis_result.result_table
    intent = analysis_result.intent

    if intent == "ranking" and table:
        group_col = summary.get("group_column", "Category")
        metric_col = summary.get("metric_column", "Value")
        agg = summary.get("aggregation", "sum")
        sort_order = summary.get("sort_order", "descending")
        top = table[0]
        direction = "lowest" if sort_order == "ascending" else "highest"
        val = _safe_float(top.get("primary_value"))
        return (
            f"Based on deterministic Pandas computation across {analysis_result.rows_analyzed:,} rows, "
            f"{top.get(group_col)} has the {direction} {agg} of {metric_col} at {_fmt_num(val)}."
        )

    if intent in {"aggregation", "comparison"}:
        metric_col = summary.get("metric_column", "Value")
        agg = summary.get("aggregation", "sum")
        group_col = summary.get("group_column")
        if group_col and table:
            leader = table[0]
            laggard = table[-1]
            return (
                f"Across {len(table)} {group_col} groups ({analysis_result.rows_analyzed:,} rows), "
                f"{leader.get(group_col)} leads {agg}({metric_col}) at {_fmt_num(_safe_float(leader.get('primary_value')))} "
                f"while {laggard.get(group_col)} is lowest at {_fmt_num(_safe_float(laggard.get('primary_value')))}."
            )
        overall_val = _safe_float(summary.get("overall_value"))
        return (
            f"The computed {agg} of {metric_col} across {analysis_result.rows_analyzed:,} records is "
            f"{_fmt_num(overall_val)}."
        )

    if intent == "trend_analysis" and table:
        metric_col = summary.get("metric_column", "Value")
        gran = summary.get("granularity", "month")
        pct = _safe_float(summary.get("period_over_period_change_pct"))
        first_p, last_p = table[0], table[-1]
        direction = "increased" if (pct or 0) >= 0 else "decreased"
        pct_text = f"{abs(pct):.2f}%" if pct is not None else "N/A"
        return (
            f"Over {len(table)} {gran} periods ({first_p.get('period')} to {last_p.get('period')}), "
            f"{metric_col} {direction} by {pct_text} "
            f"(from {_fmt_num(_safe_float(first_p.get('value')))} to {_fmt_num(_safe_float(last_p.get('value')))})."
        )

    if intent == "correlation" and table:
        top_pair = table[0]
        return (
            f"The strongest linear relationship is between {top_pair.get('column_a')} and "
            f"{top_pair.get('column_b')} with Pearson r = {_fmt_num(_safe_float(top_pair.get('pearson_r')))}."
        )

    return analysis_result.explanation


def execute_nl_query(
    df: pd.DataFrame,
    question: str,
    profile: DatasetProfileResult | None = None,
    previous_context: dict[str, Any] | None = None,
    chart_type_override: str | None = None,
    use_online_llm: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a natural-language question deterministically with multi-turn follow-up support."""
    prof = profile or profile_dataframe(df, dataset_name="dataset")
    opt_result, plan, used_followup, planner_source = _resolve_plan_with_followup_and_llm(
        question=question,
        profile=prof,
        previous_context=previous_context,
        use_online_llm=use_online_llm,
        settings=settings,
    )

    analysis_res = execute_analysis(df=df, plan=plan, profile=prof, dataset_name=prof.dataset_name)
    validation_rep = validate_analysis_result(df=df, analysis_result=analysis_res, profile=prof)
    viz_res = generate_chart_for_analysis(
        analysis_result=analysis_res,
        plan=plan,
        df=df,
        chart_type_override=chart_type_override,
    )

    direct_answer = _build_direct_answer(question, analysis_res, plan)
    next_context = {
        "intent": plan.intent,
        "metric_column": plan.metric_column,
        "group_column": plan.group_column,
        "date_column": plan.date_column,
        "aggregation": plan.aggregation,
        "sort_order": plan.sort_order,
        "limit": plan.limit,
        "last_question": question,
    }

    viz_payload = {
        "is_renderable": viz_res.is_renderable,
        "chart_type": viz_res.chart_type,
        "title": viz_res.title,
        "reason": viz_res.reason,
        "metadata": viz_res.metadata,
        "figure": json.loads(viz_res.figure.to_json()) if viz_res.figure is not None else None,
    }

    return {
        "question": question,
        "direct_answer": direct_answer,
        "planner_source": planner_source,
        "used_followup_context": used_followup,
        "resolved_plan": plan.to_dict(),
        "prompt_optimization": opt_result.to_dict(),
        "analysis_result": analysis_res.to_dict(),
        "validation_report": validation_rep.to_dict(),
        "visualization": viz_payload,
        "next_context": next_context,
        "example_questions": generate_example_questions(prof),
    }


# ---------------------------------------------------------------------------
# Enhancement 2: AI-Powered Business Insights (Evidence-Grounded)
# ---------------------------------------------------------------------------


def generate_business_insights(
    df: pd.DataFrame,
    profile: DatasetProfileResult | None = None,
    use_online_llm: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute statistically verified business insights, recommendations, and optional AI narrative."""
    prof = profile or profile_dataframe(df, dataset_name="dataset")
    insights: list[dict[str, Any]] = []
    computed_facts: list[dict[str, Any]] = []

    primary_metric = prof.numerical_columns[0] if prof.numerical_columns else None
    primary_cat = prof.categorical_columns[0] if prof.categorical_columns else None
    primary_date = prof.datetime_columns[0] if prof.datetime_columns else None

    # 1. Segment concentration & leader/laggard gap
    if primary_metric and primary_cat:
        grouped = (
            df[[primary_cat, primary_metric]]
            .dropna()
            .groupby(primary_cat)[primary_metric]
            .agg(["sum", "mean", "count"])
            .sort_values("sum", ascending=False)
        )
        if len(grouped) >= 2:
            total_val = float(grouped["sum"].sum())
            top_name = str(grouped.index[0])
            top_val = float(grouped.iloc[0]["sum"])
            low_name = str(grouped.index[-1])
            low_val = float(grouped.iloc[-1]["sum"])
            top_share = (top_val / total_val * 100.0) if total_val != 0 else 0.0
            gap_ratio = (top_val / low_val) if low_val > 0 else None

            metrics = [
                {"label": f"Top {primary_cat}", "value": f"{top_name} ({_fmt_num(top_val)})"},
                {"label": "Share of Total", "value": f"{top_share:.1f}%"},
                {"label": f"Lowest {primary_cat}", "value": f"{low_name} ({_fmt_num(low_val)})"},
            ]
            if gap_ratio is not None:
                metrics.append({"label": "Leader / Laggard Ratio", "value": f"{gap_ratio:.2f}x"})

            insights.append(
                {
                    "id": "segment_concentration",
                    "category": "Segment Performance",
                    "impact": "high" if top_share >= 35.0 else "medium",
                    "title": f"{top_name} leads {primary_metric} with {top_share:.1f}% share",
                    "finding": (
                        f"Across {len(grouped)} {primary_cat} segments, {top_name} generated {_fmt_num(top_val)} "
                        f"in {primary_metric} ({top_share:.1f}% of total {_fmt_num(total_val)}), compared to "
                        f"{low_name} at {_fmt_num(low_val)}."
                    ),
                    "recommendation": (
                        f"Audit the pricing, demand drivers, and operational playbook of {top_name} to replicate "
                        f"successful tactics in underperforming segments like {low_name}."
                    ),
                    "supporting_metrics": metrics,
                    "verified": True,
                }
            )
            computed_facts.append(
                {
                    "fact": f"Top {primary_cat} by {primary_metric} is {top_name} with {round(top_val, 2)} ({round(top_share, 1)}% share); lowest is {low_name} with {round(low_val, 2)}.",
                    "columns": [primary_cat, primary_metric],
                    "values": [round(top_val, 2), round(top_share, 1), round(low_val, 2)],
                }
            )

    # 2. Time-series trend & biggest period swing
    if primary_metric and primary_date:
        dt_series = pd.to_datetime(df[primary_date], errors="coerce")
        num_series = pd.to_numeric(df[primary_metric], errors="coerce")
        tmp = pd.DataFrame({"dt": dt_series, "val": num_series}).dropna()
        if len(tmp) >= 3:
            tmp["period"] = tmp["dt"].dt.to_period("M").astype(str)
            periodic = tmp.groupby("period")["val"].sum().sort_index()
            if len(periodic) >= 2:
                start_p, end_p = str(periodic.index[0]), str(periodic.index[-1])
                start_v, end_v = float(periodic.iloc[0]), float(periodic.iloc[-1])
                overall_pct = ((end_v - start_v) / abs(start_v) * 100.0) if start_v != 0 else 0.0
                pct_changes = periodic.pct_change().dropna() * 100.0
                max_jump_p = str(pct_changes.idxmax()) if not pct_changes.empty else None
                max_jump_v = float(pct_changes.max()) if not pct_changes.empty else None
                max_drop_p = str(pct_changes.idxmin()) if not pct_changes.empty else None
                max_drop_v = float(pct_changes.min()) if not pct_changes.empty else None

                direction = "upward" if overall_pct >= 0 else "downward"
                metrics = [
                    {"label": "Start Period", "value": f"{start_p}: {_fmt_num(start_v)}"},
                    {"label": "End Period", "value": f"{end_p}: {_fmt_num(end_v)}"},
                    {"label": "Net Change", "value": f"{overall_pct:+.1f}%"},
                ]
                if max_jump_p and max_jump_v is not None:
                    metrics.append({"label": "Largest Increase", "value": f"{max_jump_p} ({max_jump_v:+.1f}%)"})
                if max_drop_p and max_drop_v is not None and max_drop_v < 0:
                    metrics.append({"label": "Largest Decrease", "value": f"{max_drop_p} ({max_drop_v:+.1f}%)"})

                insights.append(
                    {
                        "id": "temporal_trend",
                        "category": "Trend & Momentum",
                        "impact": "high" if abs(overall_pct) >= 15.0 else "medium",
                        "title": f"{primary_metric} shows a {direction} trend ({overall_pct:+.1f}%)",
                        "finding": (
                            f"Monthly {primary_metric} moved from {_fmt_num(start_v)} in {start_p} to "
                            f"{_fmt_num(end_v)} in {end_p} ({overall_pct:+.1f}% across {len(periodic)} periods)."
                        ),
                        "recommendation": (
                            "Investigate operational or seasonal drivers behind peak periods and allocate "
                            "forecasting capacity accordingly."
                            if overall_pct >= 0
                            else f"Review root causes behind the contraction in {primary_metric}, focusing on the sharpest drop in {max_drop_p or end_p}."
                        ),
                        "supporting_metrics": metrics,
                        "verified": True,
                    }
                )
                computed_facts.append(
                    {
                        "fact": f"Monthly {primary_metric} changed by {round(overall_pct, 1)}% from {start_p} ({round(start_v, 2)}) to {end_p} ({round(end_v, 2)}).",
                        "columns": [primary_date, primary_metric],
                        "values": [round(overall_pct, 1), round(start_v, 2), round(end_v, 2)],
                    }
                )

    # 3. Strongest variable correlation
    if len(prof.numerical_columns) >= 2:
        num_df = df[prof.numerical_columns[:8]].apply(pd.to_numeric, errors="coerce")
        best_pair: tuple[str, str, float, int, float] | None = None
        cols = list(num_df.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pair = num_df[[cols[i], cols[j]]].dropna()
                if len(pair) < 5:
                    continue
                r = float(pair[cols[i]].corr(pair[cols[j]]))
                if not math.isfinite(r):
                    continue
                n = len(pair)
                t_val = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
                p_val = _student_t_two_tailed_p(t_val, n - 2)
                if best_pair is None or abs(r) > abs(best_pair[2]):
                    best_pair = (cols[i], cols[j], r, n, p_val)

        if best_pair and abs(best_pair[2]) >= 0.35:
            c1, c2, r_val, n_obs, p_val = best_pair
            strength = "strong" if abs(r_val) >= 0.7 else "moderate"
            sign = "positive" if r_val >= 0 else "negative"
            insights.append(
                {
                    "id": "key_correlation",
                    "category": "Variable Relationship",
                    "impact": "high" if abs(r_val) >= 0.7 else "medium",
                    "title": f"{strength.title()} {sign} correlation between {c1} and {c2} (r = {r_val:.3f})",
                    "finding": (
                        f"Across {n_obs:,} complete observations, {c1} and {c2} exhibit a {strength} {sign} "
                        f"linear relationship (Pearson r = {r_val:.3f}, p = {p_val:.4f})."
                    ),
                    "recommendation": (
                        f"Use {c1} as a candidate predictor or leading KPI when modeling {c2}, while validating "
                        f"causality before making policy changes."
                    ),
                    "supporting_metrics": [
                        {"label": "Pearson r", "value": f"{r_val:.3f}"},
                        {"label": "p-value", "value": f"{p_val:.4f}"},
                        {"label": "Sample Size", "value": f"{n_obs:,}"},
                    ],
                    "verified": True,
                }
            )
            computed_facts.append(
                {
                    "fact": f"Pearson correlation between {c1} and {c2} is {round(r_val, 3)} (p = {round(p_val, 4)}, n = {n_obs}).",
                    "columns": [c1, c2],
                    "values": [round(r_val, 3), round(p_val, 4)],
                }
            )

    # 4. Outlier & skew alert on primary metric
    if primary_metric:
        s = pd.to_numeric(df[primary_metric], errors="coerce").dropna()
        if len(s) >= 8:
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            outliers = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)] if iqr > 0 else pd.Series([], dtype=float)
            outlier_pct = len(outliers) / len(s) * 100.0
            mean_v, med_v = float(s.mean()), float(s.median())
            if len(outliers) > 0:
                insights.append(
                    {
                        "id": "outlier_risk",
                        "category": "Distribution & Risk",
                        "impact": "high" if outlier_pct >= 5.0 else "low",
                        "title": f"{len(outliers)} IQR outliers detected in {primary_metric} ({outlier_pct:.1f}%)",
                        "finding": (
                            f"{primary_metric} has a mean of {_fmt_num(mean_v)} vs median of {_fmt_num(med_v)} "
                            f"with {len(outliers)} values outside [Q1-1.5*IQR, Q3+1.5*IQR]."
                        ),
                        "recommendation": (
                            "Inspect extreme observations before reporting averages or training linear models; "
                            "consider reporting the median alongside the mean."
                        ),
                        "supporting_metrics": [
                            {"label": "Outlier Count", "value": f"{len(outliers)} ({outlier_pct:.1f}%)"},
                            {"label": "Mean / Median", "value": f"{_fmt_num(mean_v)} / {_fmt_num(med_v)}"},
                            {"label": "IQR", "value": _fmt_num(iqr)},
                        ],
                        "verified": True,
                    }
                )

    # 5. Missing-data risk insight if any missingness exists
    if prof.total_missing_cells > 0:
        missing_cols = sorted(
            [(c.name, c.missing_percentage) for c in prof.columns if c.missing_count > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        top_miss = missing_cols[0]
        insights.append(
            {
                "id": "data_quality_missing",
                "category": "Data Quality",
                "impact": "high" if prof.missing_percentage >= 10.0 else "low",
                "title": f"{prof.total_missing_cells:,} missing cells ({prof.missing_percentage:.1f}% overall)",
                "finding": (
                    f"{len(missing_cols)} column(s) contain missing values, highest in '{top_miss[0]}' "
                    f"({top_miss[1]:.1f}% missing)."
                ),
                "recommendation": (
                    f"Use Data Cleaning to impute or drop sparse entries in '{top_miss[0]}' prior to "
                    "predictive modeling or executive reporting."
                ),
                "supporting_metrics": [
                    {"label": "Total Missing Cells", "value": f"{prof.total_missing_cells:,}"},
                    {"label": "Most Affected Column", "value": f"{top_miss[0]} ({top_miss[1]:.1f}%)"},
                ],
                "verified": True,
            }
        )

    # Optional Gemini executive narrative (strictly grounded in computed_facts, never raw rows)
    ai_narrative: str | None = None
    ai_recommendations: list[str] = []
    narrative_validation: dict[str, Any] | None = None

    if use_online_llm and computed_facts:
        llm_prompt = (
            "You are a senior business data analyst. Write a concise executive summary (2-3 sentences) "
            "and 3 actionable recommendations based EXCLUSIVELY on these verified computed facts. "
            "Do NOT introduce any numbers or columns not present in the facts.\n"
            f"Dataset: {prof.dataset_name} ({prof.row_count} rows, {prof.column_count} columns)\n"
            f"Verified Facts: {json.dumps(computed_facts)}\n"
            'Return JSON: {"executive_summary": "...", "recommendations": ["...", "...", "..."]}'
        )
        ai_out = _call_gemini_json(llm_prompt, settings=settings)
        if isinstance(ai_out, dict) and isinstance(ai_out.get("executive_summary"), str):
            ai_narrative = ai_out["executive_summary"].strip()
            recs = ai_out.get("recommendations", [])
            if isinstance(recs, list):
                ai_recommendations = [str(r).strip() for r in recs if str(r).strip()][:5]
            # Validate AI narrative immediately with Enhancement 6 validator
            narrative_validation = validate_ai_answer(
                df=df,
                ai_text=ai_narrative,
                profile=prof,
                reference_metrics={
                    f"fact_{idx}": val
                    for idx, f in enumerate(computed_facts)
                    for val in f.get("values", [])
                },
            )

    return {
        "dataset_name": prof.dataset_name,
        "row_count": prof.row_count,
        "insight_count": len(insights),
        "insights": insights,
        "computed_facts": computed_facts,
        "ai_narrative": ai_narrative,
        "ai_recommendations": ai_recommendations,
        "narrative_validation": narrative_validation,
    }


# ---------------------------------------------------------------------------
# Enhancement 3: Advanced Statistical Analysis
# ---------------------------------------------------------------------------


def run_advanced_statistics(
    df: pd.DataFrame,
    profile: DatasetProfileResult | None = None,
    group_column: str | None = None,
    metric_column: str | None = None,
) -> dict[str, Any]:
    """Compute descriptive stats, correlations with p-values, distributions, outliers, and hypothesis tests."""
    prof = profile or profile_dataframe(df, dataset_name="dataset")

    # 1. Descriptive Statistics & Outlier Analysis per numeric column
    descriptive_stats: list[dict[str, Any]] = []
    for col in prof.numerical_columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        mean_v = float(s.mean())
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        var_v = float(s.var(ddof=1)) if len(s) > 1 else 0.0
        q1 = float(s.quantile(0.25))
        median_v = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_mask = (s < lower_fence) | (s > upper_fence) if iqr > 0 else pd.Series(False, index=s.index)
        outlier_count = int(outlier_mask.sum())
        skew_v = float(s.skew()) if len(s) >= 3 else 0.0
        kurt_v = float(s.kurt()) if len(s) >= 4 else 0.0
        cv_pct = (std_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-12 else None

        if abs(skew_v) < 0.5:
            shape = "Approximately symmetric"
        elif skew_v >= 0.5:
            shape = "Right-skewed (positive tail)"
        else:
            shape = "Left-skewed (negative tail)"

        descriptive_stats.append(
            {
                "column": col,
                "count": int(len(s)),
                "missing": int(df[col].isna().sum()),
                "mean": _safe_float(mean_v),
                "median": _safe_float(median_v),
                "std": _safe_float(std_v),
                "variance": _safe_float(var_v),
                "min": _safe_float(float(s.min())),
                "q1": _safe_float(q1),
                "q3": _safe_float(q3),
                "max": _safe_float(float(s.max())),
                "iqr": _safe_float(iqr),
                "skewness": _safe_float(skew_v),
                "kurtosis": _safe_float(kurt_v),
                "cv_pct": _safe_float(cv_pct),
                "outlier_count": outlier_count,
                "outlier_pct": _safe_float(outlier_count / len(s) * 100.0),
                "distribution_shape": shape,
            }
        )

    # 2. Correlation Matrix (Pearson & Spearman + significance p-values)
    corr_cols = prof.numerical_columns[:10]
    pearson_matrix: list[list[float | None]] = []
    correlation_pairs: list[dict[str, Any]] = []
    if len(corr_cols) >= 2:
        num_df = df[corr_cols].apply(pd.to_numeric, errors="coerce")
        p_mat = num_df.corr(method="pearson")
        s_mat = num_df.corr(method="spearman")
        pearson_matrix = [
            [_safe_float(p_mat.loc[r, c]) for c in corr_cols]
            for r in corr_cols
        ]
        for i in range(len(corr_cols)):
            for j in range(i + 1, len(corr_cols)):
                c1, c2 = corr_cols[i], corr_cols[j]
                pair = num_df[[c1, c2]].dropna()
                n = len(pair)
                if n < 3:
                    continue
                r_p = float(p_mat.loc[c1, c2]) if pd.notna(p_mat.loc[c1, c2]) else 0.0
                r_s = float(s_mat.loc[c1, c2]) if pd.notna(s_mat.loc[c1, c2]) else 0.0
                t_val = r_p * math.sqrt((n - 2) / max(1e-12, 1.0 - r_p * r_p))
                p_val = _student_t_two_tailed_p(t_val, n - 2)
                abs_r = abs(r_p)
                strength = (
                    "Very Strong"
                    if abs_r >= 0.8
                    else "Strong"
                    if abs_r >= 0.6
                    else "Moderate"
                    if abs_r >= 0.35
                    else "Weak"
                )
                correlation_pairs.append(
                    {
                        "column_a": c1,
                        "column_b": c2,
                        "pearson_r": _safe_float(r_p),
                        "spearman_rho": _safe_float(r_s),
                        "p_value": _safe_float(p_val),
                        "significant": bool(p_val < 0.05),
                        "strength": strength,
                        "sample_size": int(n),
                    }
                )
        correlation_pairs.sort(key=lambda item: abs(item["pearson_r"] or 0.0), reverse=True)

    # 3. Group-wise Comparison & Hypothesis Testing (Welch t-test or One-Way ANOVA)
    selected_metric = metric_column if metric_column in prof.numerical_columns else (
        prof.numerical_columns[0] if prof.numerical_columns else None
    )
    selected_group = group_column if group_column in prof.categorical_columns else None
    if selected_group is None:
        for cat in prof.categorical_columns:
            nunique = int(df[cat].dropna().nunique())
            if 2 <= nunique <= 12:
                selected_group = cat
                break
        if selected_group is None and prof.categorical_columns:
            selected_group = prof.categorical_columns[0]

    group_comparisons: list[dict[str, Any]] = []
    hypothesis_test: dict[str, Any] | None = None

    if selected_metric and selected_group:
        sub = df[[selected_group, selected_metric]].copy()
        sub[selected_metric] = pd.to_numeric(sub[selected_metric], errors="coerce")
        sub = sub.dropna()

        top_groups = sub[selected_group].astype(str).value_counts().head(10).index.tolist()
        sub[selected_group] = sub[selected_group].astype(str)
        sub = sub[sub[selected_group].isin(top_groups)]

        group_arrays: list[tuple[str, np.ndarray]] = []
        for grp_name in top_groups:
            arr = sub.loc[sub[selected_group] == grp_name, selected_metric].to_numpy(dtype=float)
            if len(arr) == 0:
                continue
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            iqr = float(q3 - q1)
            outliers = int(np.sum((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))) if iqr > 0 else 0
            group_comparisons.append(
                {
                    "group": grp_name,
                    "count": int(len(arr)),
                    "mean": _safe_float(float(np.mean(arr))),
                    "median": _safe_float(float(med)),
                    "std": _safe_float(float(np.std(arr, ddof=1))) if len(arr) > 1 else 0.0,
                    "min": _safe_float(float(np.min(arr))),
                    "q1": _safe_float(float(q1)),
                    "q3": _safe_float(float(q3)),
                    "max": _safe_float(float(np.max(arr))),
                    "outliers": outliers,
                }
            )
            if len(arr) >= 2:
                group_arrays.append((grp_name, arr))

        if len(group_arrays) == 2:
            (g1, a1), (g2, a2) = group_arrays
            m1, m2 = float(np.mean(a1)), float(np.mean(a2))
            v1, v2 = float(np.var(a1, ddof=1)), float(np.var(a2, ddof=1))
            n1, n2 = len(a1), len(a2)
            se2 = v1 / n1 + v2 / n2
            if se2 > 0:
                t_stat = (m1 - m2) / math.sqrt(se2)
                df_w = (se2 * se2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
                p_val = _student_t_two_tailed_p(t_stat, df_w)
                pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, n1 + n2 - 2))
                cohen_d = abs(m1 - m2) / pooled_sd if pooled_sd > 0 else 0.0
                sig = p_val < 0.05
                hypothesis_test = {
                    "test_name": "Welch's Two-Sample t-Test",
                    "group_column": selected_group,
                    "metric_column": selected_metric,
                    "groups_tested": [g1, g2],
                    "statistic_name": "t",
                    "statistic": _safe_float(t_stat),
                    "p_value": _safe_float(p_val),
                    "effect_size_name": "Cohen's d",
                    "effect_size": _safe_float(cohen_d),
                    "significant": bool(sig),
                    "alpha": 0.05,
                    "interpretation": (
                        f"Statistically significant difference in {selected_metric} between {g1} "
                        f"(mean {_fmt_num(m1)}) and {g2} (mean {_fmt_num(m2)}) "
                        f"(t = {t_stat:.3f}, p = {p_val:.4f}, Cohen's d = {cohen_d:.2f})."
                        if sig
                        else f"No statistically significant difference in {selected_metric} between {g1} and {g2} "
                        f"at α = 0.05 (t = {t_stat:.3f}, p = {p_val:.4f})."
                    ),
                }
        elif len(group_arrays) >= 3:
            all_vals = np.concatenate([arr for _, arr in group_arrays])
            grand_mean = float(np.mean(all_vals))
            k = len(group_arrays)
            n_total = len(all_vals)
            ss_between = sum(len(arr) * (float(np.mean(arr)) - grand_mean) ** 2 for _, arr in group_arrays)
            ss_within = sum(float(np.sum((arr - np.mean(arr)) ** 2)) for _, arr in group_arrays)
            df1 = k - 1
            df2 = n_total - k
            if df1 > 0 and df2 > 0 and ss_within > 0:
                f_stat = (ss_between / df1) / (ss_within / df2)
                p_val = _f_upper_tail_p(f_stat, df1, df2)
                eta_sq = ss_between / (ss_between + ss_within)
                sig = p_val < 0.05
                hypothesis_test = {
                    "test_name": "One-Way ANOVA (F-Test)",
                    "group_column": selected_group,
                    "metric_column": selected_metric,
                    "groups_tested": [g for g, _ in group_arrays],
                    "statistic_name": "F",
                    "statistic": _safe_float(f_stat),
                    "p_value": _safe_float(p_val),
                    "effect_size_name": "Eta-squared (η²)",
                    "effect_size": _safe_float(eta_sq),
                    "significant": bool(sig),
                    "alpha": 0.05,
                    "interpretation": (
                        f"Statistically significant variation in {selected_metric} across {k} {selected_group} "
                        f"groups (F = {f_stat:.3f}, p = {p_val:.4f}, η² = {eta_sq:.3f}, explaining "
                        f"{eta_sq * 100:.1f}% of variance)."
                        if sig
                        else f"No statistically significant difference in {selected_metric} across {k} "
                        f"{selected_group} groups at α = 0.05 (F = {f_stat:.3f}, p = {p_val:.4f})."
                    ),
                }

    viz_recommendations = recommend_visualizations(df, profile=prof)

    return {
        "dataset_name": prof.dataset_name,
        "row_count": prof.row_count,
        "selected_metric": selected_metric,
        "selected_group": selected_group,
        "descriptive_stats": descriptive_stats,
        "correlation_columns": corr_cols,
        "pearson_matrix": pearson_matrix,
        "correlation_pairs": correlation_pairs,
        "group_comparisons": group_comparisons,
        "hypothesis_test": hypothesis_test,
        "visualization_recommendations": viz_recommendations,
    }
