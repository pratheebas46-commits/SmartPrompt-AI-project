/**
 * Advanced Analytics Engine for SmartPrompt AI:
 * - Enhancement 1: Natural Language Data Query with Follow-Up Context
 * - Enhancement 2: Evidence-Backed Business Insights
 * - Enhancement 3: Advanced Statistical Analysis (Descriptive, Correlation p-values, Group Comparisons, Welch t-test / ANOVA)
 * - Enhancement 5: Intelligent Visualization Recommendations (incl. Box Plots & Correlation Matrices)
 * - Enhancement 6: Stronger AI Answer Validation (multi-claim extraction, column checks, fabrication detection)
 */

import {
  optimizePrompt,
  runDataAnalysis,
  validateAnalysisResult,
  type AggregationOp,
  type AnalysisResult,
  type DatasetProfile,
  type IntentType,
  type TaskPlan,
  type ValidationReport,
} from './smartpromptEngine';
import type { AiQueryPlanResponse } from './aiClient';

// ---------------------------------------------------------------------------
// Shared Math & Statistical Distribution Helpers
// ---------------------------------------------------------------------------

function toNum(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : null;
  const cleaned = String(raw).trim().replace(/[$,%\s,]/g, '');
  if (!cleaned) return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

function round(n: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

function sortedQuantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function logGamma(z: number): number {
  // Lanczos approximation
  const coefs = [
    676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.6150291621406,
    12.507343278686905, -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm = z - 1;
  let x = 0.9999999999998099;
  for (let i = 0; i < coefs.length; i++) {
    x += coefs[i] / (zm + i + 1);
  }
  const t = zm + coefs.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a: number, b: number, x: number): number {
  const MAXIT = 200;
  const EPS = 3e-7;
  const FPMIN = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function regularizedBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

export function twoTailedTTestPValue(tStat: number, df: number): number {
  if (!Number.isFinite(tStat) || !Number.isFinite(df) || df <= 0) return 1;
  const x = df / (df + tStat * tStat);
  return Math.max(0, Math.min(1, regularizedBeta(x, df / 2, 0.5)));
}

export function fTestPValue(fStat: number, df1: number, df2: number): number {
  if (!Number.isFinite(fStat) || fStat <= 0 || df1 <= 0 || df2 <= 0) return 1;
  const x = df2 / (df2 + df1 * fStat);
  return Math.max(0, Math.min(1, regularizedBeta(x, df2 / 2, df1 / 2)));
}

function rankArray(values: number[]): number[] {
  const indexed = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) {
      j++;
    }
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) {
      ranks[indexed[k].i] = avgRank;
    }
    i = j + 1;
  }
  return ranks;
}

function pearsonR(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  if (dx <= 0 || dy <= 0) return 0;
  return num / Math.sqrt(dx * dy);
}

// ---------------------------------------------------------------------------
// Enhancement 1: Natural Language Data Query with Follow-Up Context
// ---------------------------------------------------------------------------

export interface NLQueryTurn {
  id: string;
  question: string;
  answerHeadline: string;
  interpretation: string;
  isFollowUp: boolean;
  plannedBy: 'gemini' | 'local_deterministic';
  taskPlan: TaskPlan;
  analysis: AnalysisResult;
  validation: ValidationReport;
  chartRecommendation: VisualizationRecommendation;
  timestamp: string;
}

export function generateExampleQuestions(profile: DatasetProfile): string[] {
  const num = profile.numericalColumns[0];
  const num2 = profile.numericalColumns[1];
  const cat = profile.categoricalColumns[0];
  const cat2 = profile.categoricalColumns[1];
  const dt = profile.datetimeColumns[0];
  const out: string[] = [];

  if (cat && num) {
    out.push(`Which ${cat} generated the highest ${num}?`);
    out.push(`Which ${cat} has the lowest ${num}?`);
  }
  if (num) {
    out.push(`What is the average ${num} value?`);
  }
  if (dt && num) {
    out.push(`Show the monthly ${num} trend over ${dt}`);
  }
  if (cat && num) {
    out.push(`Identify the top 5 ${cat} by ${num}`);
  } else if (cat2 && num) {
    out.push(`Compare ${num} across ${cat2}`);
  }
  if (num && num2 && out.length < 5) {
    out.push(`What is the correlation between ${num} and ${num2}?`);
  }
  if (out.length === 0) {
    out.push('Summarize this dataset across all columns');
  }
  return out.slice(0, 5);
}

const FOLLOW_UP_PATTERN =
  /\b(now|instead|only|filter|for\s+that|break\s+it\s+down|what\s+about|how\s+about|same|sort|bottom|top\s+\d+|also|exclude|switch\s+to|by\s+\w+)\b/i;

function detectAggregationFromText(q: string): AggregationOp | null {
  const low = q.toLowerCase();
  if (/\b(average|avg|mean)\b/.test(low)) return 'mean';
  if (/\bmedian\b/.test(low)) return 'median';
  if (/\b(count|how many|number of)\b/.test(low)) return 'count';
  if (/\b(minimum|min\b)\b/.test(low)) return 'min';
  if (/\b(maximum|max\b)\b/.test(low)) return 'max';
  if (/\b(total|sum|revenue|generated|sales)\b/.test(low)) return 'sum';
  return null;
}

function detectScalarQuestion(q: string): boolean {
  const low = q.toLowerCase();
  return (
    /\b(what is the|what's the|calculate the|compute the|overall)\s+(average|avg|mean|total|sum|median|min|minimum|max|maximum|count)\b/.test(
      low
    ) && !/\b(by|per|across|each|which|top|bottom|highest|lowest|compare|trend)\b/.test(low)
  );
}

export function executeNaturalLanguageQuery(
  question: string,
  headers: string[],
  rows: Record<string, string>[],
  profile: DatasetProfile,
  previousTurn: NLQueryTurn | null,
  aiPlanResp?: AiQueryPlanResponse | null
): NLQueryTurn {
  const q = question.trim();
  const low = q.toLowerCase();
  const baseOpt = optimizePrompt(q, profile);

  const isFollowUp =
    previousTurn !== null &&
    (FOLLOW_UP_PATTERN.test(q) || q.split(/\s+/).length <= 5) &&
    !/\b(reset|start over|new question)\b/i.test(q);

  let plan: TaskPlan = { ...baseOpt.taskPlan };
  let plannedBy: 'gemini' | 'local_deterministic' = 'local_deterministic';
  let interpretation = `Interpreted as ${plan.intent.replace(/_/g, ' ')} on ${profile.datasetName}.`;

  // Apply Gemini structured plan if valid and schema-verified
  if (aiPlanResp?.usedGemini && aiPlanResp.plan) {
    const gp = aiPlanResp.plan;
    plannedBy = 'gemini';
    const validCols = new Set(headers);
    const metrics: string[] = [];
    if (gp.metricColumn && validCols.has(gp.metricColumn)) metrics.push(gp.metricColumn);
    if (gp.secondaryMetricColumn && validCols.has(gp.secondaryMetricColumn) && !metrics.includes(gp.secondaryMetricColumn)) {
      metrics.push(gp.secondaryMetricColumn);
    }
    const groupBy = gp.groupByColumn && validCols.has(gp.groupByColumn) ? [gp.groupByColumn] : [];
    const timeColumn = gp.timeColumn && validCols.has(gp.timeColumn) ? gp.timeColumn : null;
    const filters =
      gp.filterColumn && validCols.has(gp.filterColumn) && gp.filterValue
        ? [{ column: gp.filterColumn, value: gp.filterValue }]
        : plan.filters;

    plan = {
      ...plan,
      intent: (gp.intent as IntentType) || plan.intent,
      metrics: metrics.length > 0 ? metrics : plan.metrics,
      groupBy: groupBy.length > 0 ? groupBy : plan.groupBy,
      timeColumn: timeColumn ?? plan.timeColumn,
      aggregation: gp.aggregation || plan.aggregation,
      sortOrder: gp.sortOrder === 'asc' ? 'asc' : 'desc',
      topN: gp.topN ?? plan.topN,
      filters,
    };
    if (gp.interpretation) interpretation = gp.interpretation;
  } else if (isFollowUp && previousTurn) {
    // Deterministic follow-up context inheritance
    const prev = previousTurn.taskPlan;
    const explicitMetric = profile.numericalColumns.find((c) => low.includes(c.toLowerCase()));
    const explicitGroup = profile.categoricalColumns.find((c) => low.includes(c.toLowerCase()));
    const explicitDate = profile.datetimeColumns.find((c) => low.includes(c.toLowerCase()));
    const explicitAgg = detectAggregationFromText(q);
    const topMatch = low.match(/\b(?:top|bottom|first|last)\s+(\d+)\b/);

    let sortOrder = prev.sortOrder;
    if (/\b(lowest|worst|bottom|asc|ascending|smallest|least)\b/.test(low)) sortOrder = 'asc';
    if (/\b(highest|best|top|desc|descending|largest|most)\b/.test(low)) sortOrder = 'desc';

    let intent = prev.intent;
    if (/\b(trend|monthly|quarterly|over time|timeline)\b/.test(low)) intent = 'trend_analysis';
    else if (/\b(correlat|relationship)\b/.test(low)) intent = 'correlation';
    else if (/\b(distribut|histogram|spread)\b/.test(low)) intent = 'distribution_analysis';
    else if (/\b(top|bottom|highest|lowest|rank|best|worst)\b/.test(low)) intent = 'ranking';
    else if (/\b(compare|breakdown|break it down|by )\b/.test(low)) intent = 'comparison';

    // Detect category value filters from dataset values
    const mergedFilters = [...prev.filters];
    for (const col of profile.categoricalColumns) {
      const colProf = profile.columns.find((c) => c.name === col);
      const candidates = colProf?.sampleValues ?? [];
      for (const val of candidates) {
        if (val.length >= 2 && new RegExp(`\\b${val.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(q)) {
          const existingIdx = mergedFilters.findIndex((f) => f.column === col);
          if (existingIdx >= 0) mergedFilters[existingIdx] = { column: col, value: val };
          else mergedFilters.push({ column: col, value: val });
        }
      }
    }
    if (/\b(clear filter|all regions|all categories|no filter|remove filter)\b/.test(low)) {
      mergedFilters.length = 0;
    }

    plan = {
      ...prev,
      intent,
      metrics: explicitMetric ? [explicitMetric] : prev.metrics,
      groupBy: explicitGroup ? [explicitGroup] : prev.groupBy,
      timeColumn: explicitDate ?? prev.timeColumn ?? profile.datetimeColumns[0] ?? null,
      aggregation: explicitAgg ?? prev.aggregation,
      sortOrder,
      topN: topMatch ? Math.min(25, Math.max(1, Number(topMatch[1]))) : prev.topN,
      filters: mergedFilters,
    };
    interpretation = `Follow-up query inheriting context from "${previousTurn.question}" (${plan.aggregation}(${plan.metrics[0] || 'records'})${plan.groupBy[0] ? ` by ${plan.groupBy[0]}` : ''}${plan.filters.length ? ` filtered to ${plan.filters.map((f) => `${f.column}=${f.value}`).join(', ')}` : ''}).`;
  }

  // Handle lowest/worst superlatives explicitly even on fresh queries
  if (/\b(lowest|worst|smallest|least|bottom|minimum)\b/i.test(q) && !/\bhighest|top|most|best\b/i.test(q)) {
    plan = { ...plan, sortOrder: 'asc' };
  }
  if (/\b(highest|best|most|largest|top)\b/i.test(q) && plan.groupBy.length > 0 && plan.intent === 'aggregation') {
    plan = { ...plan, intent: 'ranking', sortOrder: 'desc' };
  }
  if (
    (plan.intent === 'ranking' || plan.groupBy.length > 0) &&
    (plan.aggregation === 'max' || plan.aggregation === 'min') &&
    !/\b(maximum|max\b|minimum|min\b|single|peak)\b/i.test(q)
  ) {
    const inferredAgg = detectAggregationFromText(q);
    plan = { ...plan, aggregation: inferredAgg ?? 'sum' };
  }
  if (/\b(top\s+five|five\s+categories|5\s+categories)\b/i.test(q)) {
    plan = { ...plan, intent: 'ranking', topN: 5 };
  }

  // Execute safely via deterministic engine
  const analysis = runDataAnalysis(rows, profile, plan);
  const validation = validateAnalysisResult(rows, profile, plan, analysis);

  // Build crisp, evidence-grounded headline answer
  const metric = plan.metrics[0] || profile.numericalColumns[0] || '';
  const group = plan.groupBy[0] || '';
  let answerHeadline = analysis.summaryText;

  if (detectScalarQuestion(q) && metric) {
    const vals = rows.map((r) => toNum(r[metric])).filter((v): v is number => v !== null);
    if (vals.length > 0) {
      const sorted = [...vals].sort((a, b) => a - b);
      const sum = vals.reduce((a, b) => a + b, 0);
      const mean = sum / vals.length;
      const median = sortedQuantile(sorted, 0.5);
      const min = sorted[0];
      const max = sorted[sorted.length - 1];
      const aggMap: Record<AggregationOp, number> = {
        sum,
        mean,
        median,
        count: vals.length,
        min,
        max,
      };
      const val = aggMap[plan.aggregation];
      answerHeadline = `The computed ${plan.aggregation} of ${metric} is ${round(val, 2).toLocaleString()} across ${vals.length.toLocaleString()} valid records (mean = ${round(mean, 2).toLocaleString()}, median = ${round(median, 2).toLocaleString()}, range = ${round(min, 2).toLocaleString()} to ${round(max, 2).toLocaleString()}).`;
    }
  } else if (analysis.rows.length > 0 && group && metric && (plan.intent === 'ranking' || plan.intent === 'comparison' || plan.intent === 'aggregation')) {
    const first = analysis.rows[0];
    const entity = String(first[analysis.xColumn] ?? '');
    const val = Number(first[analysis.yColumn]);
    if (entity && Number.isFinite(val)) {
      const qualifier = plan.sortOrder === 'asc' ? 'lowest' : 'highest';
      answerHeadline = `${entity} recorded the ${qualifier} ${plan.aggregation}(${metric}) at ${val.toLocaleString(undefined, { maximumFractionDigits: 2 })}${first.share_pct !== undefined ? ` (${first.share_pct}% of total)` : ''}.`;
    }
  } else if (plan.intent === 'trend_analysis' && analysis.rows.length >= 2) {
    const first = analysis.rows[0];
    const last = analysis.rows[analysis.rows.length - 1];
    const v0 = Number(first[analysis.yColumn]) || 0;
    const v1 = Number(last[analysis.yColumn]) || 0;
    const pct = v0 !== 0 ? ((v1 - v0) / Math.abs(v0)) * 100 : 0;
    answerHeadline = `${metric} moved from ${v0.toLocaleString(undefined, { maximumFractionDigits: 2 })} (${first[analysis.xColumn]}) to ${v1.toLocaleString(undefined, { maximumFractionDigits: 2 })} (${last[analysis.xColumn]}), a ${pct >= 0 ? '+' : ''}${pct.toFixed(1)}% change across ${analysis.rows.length} periods.`;
  }

  const recommendations = recommendVisualizations(profile, rows, analysis);
  const chartRecommendation = recommendations[0] ?? {
    chartType: analysis.recommendedChart === 'table' ? 'bar' : analysis.recommendedChart,
    title: analysis.title,
    xColumn: analysis.xColumn,
    yColumn: analysis.yColumn,
    suitabilityScore: 85,
    rationale: `Selected automatically for ${plan.intent.replace(/_/g, ' ')} on ${analysis.xColumn} and ${analysis.yColumn}.`,
    avoidanceWarnings: [],
  };

  return {
    id: `NLQ-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    question: q,
    answerHeadline,
    interpretation,
    isFollowUp,
    plannedBy,
    taskPlan: plan,
    analysis,
    validation,
    chartRecommendation,
    timestamp: new Date().toISOString(),
  };
}

// ---------------------------------------------------------------------------
// Enhancement 2: Evidence-Backed Business Insights
// ---------------------------------------------------------------------------

export interface BusinessInsight {
  id: string;
  category: 'trend' | 'segment' | 'relationship' | 'distribution' | 'data_quality';
  title: string;
  finding: string;
  recommendation: string;
  impact: 'High' | 'Medium' | 'Low';
  supportingMetrics: { label: string; value: string }[];
  source: 'computed';
}

export function generateBusinessInsights(
  headers: string[],
  rows: Record<string, string>[],
  profile: DatasetProfile
): BusinessInsight[] {
  const insights: BusinessInsight[] = [];
  if (rows.length === 0) return insights;

  const primaryMetric = profile.numericalColumns[0];
  const primaryCat = profile.categoricalColumns[0];
  const primaryDate = profile.datetimeColumns[0];

  // 1. Segment concentration & leader/laggard gap
  if (primaryMetric && primaryCat) {
    const totals = new Map<string, { sum: number; count: number }>();
    for (const r of rows) {
      const cat = String(r[primaryCat] ?? '').trim();
      const val = toNum(r[primaryMetric]);
      if (!cat || val === null) continue;
      const prev = totals.get(cat) ?? { sum: 0, count: 0 };
      totals.set(cat, { sum: prev.sum + val, count: prev.count + 1 });
    }
    const ranked = Array.from(totals.entries())
      .map(([name, s]) => ({ name, sum: s.sum, count: s.count, mean: s.sum / s.count }))
      .sort((a, b) => b.sum - a.sum);

    if (ranked.length >= 2) {
      const grandTotal = ranked.reduce((acc, x) => acc + x.sum, 0);
      const top = ranked[0];
      const bottom = ranked[ranked.length - 1];
      const topShare = grandTotal !== 0 ? (top.sum / grandTotal) * 100 : 0;
      const bottomShare = grandTotal !== 0 ? (bottom.sum / grandTotal) * 100 : 0;
      const ratio = bottom.sum > 0 ? top.sum / bottom.sum : null;

      insights.push({
        id: 'ins-segment-leader',
        category: 'segment',
        title: `${top.name} Leads ${primaryMetric} Performance`,
        finding: `'${top.name}' is the top-performing ${primaryCat} with total ${primaryMetric} of ${round(top.sum, 2).toLocaleString()} (${topShare.toFixed(1)}% of total across ${top.count} records), compared to '${bottom.name}' at ${round(bottom.sum, 2).toLocaleString()} (${bottomShare.toFixed(1)}%).`,
        recommendation:
          topShare >= 40
            ? `Monitor concentration risk in '${top.name}' (${topShare.toFixed(1)}% share) while reviewing pricing, mix, or demand drivers in '${bottom.name}' to lift underperforming segments.`
            : `Replicate conversion and retention drivers from '${top.name}' into lower-performing ${primaryCat} segments such as '${bottom.name}'.`,
        impact: topShare >= 35 ? 'High' : 'Medium',
        supportingMetrics: [
          { label: `Top ${primaryCat}`, value: `${top.name} (${round(top.sum, 2).toLocaleString()})` },
          { label: 'Top Share', value: `${topShare.toFixed(1)}%` },
          { label: `Lowest ${primaryCat}`, value: `${bottom.name} (${round(bottom.sum, 2).toLocaleString()})` },
          ...(ratio !== null ? [{ label: 'Leader-to-Laggard Ratio', value: `${ratio.toFixed(2)}x` }] : []),
        ],
        source: 'computed',
      });
    }
  }

  // 2. Time-series trend & peak/trough swings
  if (primaryDate && primaryMetric) {
    const byPeriod = new Map<string, number>();
    for (const r of rows) {
      const rawDate = String(r[primaryDate] ?? '').trim();
      const val = toNum(r[primaryMetric]);
      if (!rawDate || val === null) continue;
      const dt = new Date(rawDate);
      if (Number.isNaN(dt.getTime())) continue;
      const key = `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, '0')}`;
      byPeriod.set(key, (byPeriod.get(key) ?? 0) + val);
    }
    const series = Array.from(byPeriod.entries())
      .map(([period, value]) => ({ period, value }))
      .sort((a, b) => a.period.localeCompare(b.period));

    if (series.length >= 2) {
      const first = series[0];
      const last = series[series.length - 1];
      const overallPct = first.value !== 0 ? ((last.value - first.value) / Math.abs(first.value)) * 100 : 0;
      let peak = series[0];
      let trough = series[0];
      let biggestJump: { from: string; to: string; pct: number } | null = null;
      for (let i = 0; i < series.length; i++) {
        if (series[i].value > peak.value) peak = series[i];
        if (series[i].value < trough.value) trough = series[i];
        if (i > 0 && series[i - 1].value !== 0) {
          const pct = ((series[i].value - series[i - 1].value) / Math.abs(series[i - 1].value)) * 100;
          if (!biggestJump || Math.abs(pct) > Math.abs(biggestJump.pct)) {
            biggestJump = { from: series[i - 1].period, to: series[i].period, pct };
          }
        }
      }

      insights.push({
        id: 'ins-trend',
        category: 'trend',
        title: `${overallPct >= 0 ? 'Upward' : 'Downward'} ${primaryMetric} Trajectory (${overallPct >= 0 ? '+' : ''}${overallPct.toFixed(1)}%)`,
        finding: `Across ${series.length} chronological periods (${first.period} to ${last.period}), ${primaryMetric} changed by ${overallPct >= 0 ? '+' : ''}${overallPct.toFixed(1)}%, peaking in ${peak.period} (${round(peak.value, 2).toLocaleString()}) and dipping lowest in ${trough.period} (${round(trough.value, 2).toLocaleString()}).${biggestJump ? ` Largest period swing occurred from ${biggestJump.from} to ${biggestJump.to} (${biggestJump.pct >= 0 ? '+' : ''}${biggestJump.pct.toFixed(1)}%).` : ''}`,
        recommendation:
          overallPct >= 0
            ? `Sustain momentum from the ${peak.period} peak by analyzing operational or seasonal drivers behind the top periods and forecasting upcoming capacity needs.`
            : `Investigate root causes of the decline since ${peak.period} and run segment-level comparisons to isolate which groups contributed most to the contraction.`,
        impact: Math.abs(overallPct) >= 15 ? 'High' : 'Medium',
        supportingMetrics: [
          { label: 'Net Change', value: `${overallPct >= 0 ? '+' : ''}${overallPct.toFixed(1)}%` },
          { label: 'Peak Period', value: `${peak.period} (${round(peak.value, 2).toLocaleString()})` },
          { label: 'Trough Period', value: `${trough.period} (${round(trough.value, 2).toLocaleString()})` },
          { label: 'Periods Analyzed', value: String(series.length) },
        ],
        source: 'computed',
      });
    }
  }

  // 3. Strongest statistically significant correlation between numerical variables
  if (profile.numericalColumns.length >= 2) {
    let bestPair: { colA: string; colB: string; r: number; pValue: number; n: number } | null = null;
    const numCols = profile.numericalColumns.slice(0, 8);
    for (let i = 0; i < numCols.length; i++) {
      for (let j = i + 1; j < numCols.length; j++) {
        const xs: number[] = [];
        const ys: number[] = [];
        for (const row of rows) {
          const a = toNum(row[numCols[i]]);
          const b = toNum(row[numCols[j]]);
          if (a !== null && b !== null) {
            xs.push(a);
            ys.push(b);
          }
        }
        if (xs.length >= 4) {
          const r = pearsonR(xs, ys);
          const denom = Math.max(1e-12, 1 - r * r);
          const tStat = r * Math.sqrt((xs.length - 2) / denom);
          const pValue = twoTailedTTestPValue(tStat, xs.length - 2);
          if (!bestPair || Math.abs(r) > Math.abs(bestPair.r)) {
            bestPair = { colA: numCols[i], colB: numCols[j], r, pValue, n: xs.length };
          }
        }
      }
    }

    if (bestPair && Math.abs(bestPair.r) >= 0.3) {
      const dir = bestPair.r >= 0 ? 'positive' : 'negative';
      const strength = Math.abs(bestPair.r) >= 0.7 ? 'Strong' : Math.abs(bestPair.r) >= 0.45 ? 'Moderate' : 'Mild';
      insights.push({
        id: 'ins-correlation',
        category: 'relationship',
        title: `${strength} ${dir === 'positive' ? 'Positive' : 'Negative'} Link: ${bestPair.colA} & ${bestPair.colB}`,
        finding: `${bestPair.colA} and ${bestPair.colB} show a ${strength.toLowerCase()} ${dir} linear correlation (Pearson r = ${bestPair.r.toFixed(3)}, p = ${bestPair.pValue < 0.001 ? '< 0.001' : bestPair.pValue.toFixed(4)}, n = ${bestPair.n}).`,
        recommendation: `Use ${bestPair.colA} as a candidate predictor for ${bestPair.colB} in the Predictive Analytics module, while verifying causality before making policy or pricing adjustments.`,
        impact: Math.abs(bestPair.r) >= 0.65 && bestPair.pValue < 0.05 ? 'High' : 'Medium',
        supportingMetrics: [
          { label: 'Pearson r', value: bestPair.r.toFixed(3) },
          { label: 'p-value', value: bestPair.pValue < 0.001 ? '< 0.001' : bestPair.pValue.toFixed(4) },
          { label: 'Sample Size (n)', value: String(bestPair.n) },
          { label: 'Significance (α=0.05)', value: bestPair.pValue < 0.05 ? 'Statistically Significant' : 'Not Significant' },
        ],
        source: 'computed',
      });
    }
  }

  // 4. Distribution skew, outliers & data quality risk
  const outlierCols = profile.columns
    .filter((c) => c.semanticType === 'numerical' && (c.outlierCount ?? 0) > 0)
    .sort((a, b) => (b.outlierCount ?? 0) - (a.outlierCount ?? 0));

  if (outlierCols.length > 0) {
    const topOut = outlierCols[0];
    const pct = profile.rowCount > 0 ? ((topOut.outlierCount ?? 0) / profile.rowCount) * 100 : 0;
    insights.push({
      id: 'ins-outliers',
      category: 'distribution',
      title: `Extreme Values Detected in ${topOut.name}`,
      finding: `${topOut.name} contains ${topOut.outlierCount} IQR outliers (${pct.toFixed(1)}% of rows), with mean ${round(topOut.mean ?? 0, 2).toLocaleString()} vs median ${round(topOut.median ?? 0, 2).toLocaleString()}.`,
      recommendation: `Use median alongside mean when reporting ${topOut.name}, and inspect flagged records in Anomaly Detection to separate high-value events from data-entry errors.`,
      impact: pct >= 5 ? 'High' : 'Medium',
      supportingMetrics: [
        { label: 'IQR Outliers', value: `${topOut.outlierCount} (${pct.toFixed(1)}%)` },
        { label: 'Mean', value: round(topOut.mean ?? 0, 2).toLocaleString() },
        { label: 'Median', value: round(topOut.median ?? 0, 2).toLocaleString() },
        { label: 'Range', value: `${round(topOut.min ?? 0, 2).toLocaleString()} – ${round(topOut.max ?? 0, 2).toLocaleString()}` },
      ],
      source: 'computed',
    });
  }

  if (profile.qualityReport.completenessPct < 98 || profile.qualityReport.duplicateRows > 0) {
    insights.push({
      id: 'ins-quality',
      category: 'data_quality',
      title: 'Data Completeness & Hygiene Opportunity',
      finding: `Dataset completeness is ${profile.qualityReport.completenessPct}% with ${profile.qualityReport.duplicateRows} duplicate row(s) detected across ${profile.rowCount} records (Quality Score: ${profile.qualityReport.qualityScore}/100).`,
      recommendation: `Run Data Cleaning before finalizing forecasts or executive reports to prevent missing values or duplicates from biasing averages and model training.`,
      impact: profile.qualityReport.completenessPct < 90 ? 'High' : 'Low',
      supportingMetrics: [
        { label: 'Completeness', value: `${profile.qualityReport.completenessPct}%` },
        { label: 'Duplicate Rows', value: String(profile.qualityReport.duplicateRows) },
        { label: 'Quality Score', value: `${profile.qualityReport.qualityScore}/100` },
      ],
      source: 'computed',
    });
  }

  // Ensure headers referenced cleanly (unused param guard)
  void headers;
  return insights;
}

// ---------------------------------------------------------------------------
// Enhancement 3: Advanced Statistical Analysis
// ---------------------------------------------------------------------------

export interface DescriptiveStatRow {
  column: string;
  n: number;
  missingPct: number;
  mean: number;
  median: number;
  stdDev: number;
  variance: number;
  min: number;
  q1: number;
  q3: number;
  iqr: number;
  max: number;
  skewness: number;
  kurtosis: number;
  cvPct: number;
  outlierCount: number;
  outlierPct: number;
  distributionShape: string;
}

export interface CorrelationPairRow {
  colA: string;
  colB: string;
  pearsonR: number;
  spearmanRho: number;
  tStatistic: number;
  pValue: number;
  n: number;
  strength: 'Strong' | 'Moderate' | 'Weak' | 'Negligible';
  significant: boolean;
}

export interface GroupBoxStat {
  group: string;
  n: number;
  mean: number;
  median: number;
  stdDev: number;
  min: number;
  whiskerLow: number;
  q1: number;
  q3: number;
  whiskerHigh: number;
  max: number;
  iqr: number;
  outlierValues: number[];
}

export interface HypothesisTestResult {
  applicable: boolean;
  testName: string;
  groupColumn: string;
  metricColumn: string;
  statisticLabel: string;
  statisticValue: number;
  dfLabel: string;
  pValue: number;
  alpha: number;
  significant: boolean;
  effectSizeLabel: string;
  effectSizeValue: number;
  effectMagnitude: string;
  explanation: string;
}

export interface AdvancedStatisticsReport {
  descriptiveStats: DescriptiveStatRow[];
  correlationPairs: CorrelationPairRow[];
  groupColumn: string | null;
  metricColumn: string | null;
  groupComparisons: GroupBoxStat[];
  hypothesisTest: HypothesisTestResult;
  numericBoxStats: GroupBoxStat[];
}

export function runAdvancedStatistics(
  rows: Record<string, string>[],
  profile: DatasetProfile,
  selectedGroupCol?: string,
  selectedMetricCol?: string
): AdvancedStatisticsReport {
  const descriptiveStats: DescriptiveStatRow[] = [];
  const numericBoxStats: GroupBoxStat[] = [];

  for (const col of profile.numericalColumns) {
    const vals = rows.map((r) => toNum(r[col])).filter((v): v is number => v !== null);
    const n = vals.length;
    if (n === 0) continue;
    const sorted = [...vals].sort((a, b) => a - b);
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const variance = n > 1 ? vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1) : 0;
    const stdDev = Math.sqrt(variance);
    const q1 = sortedQuantile(sorted, 0.25);
    const median = sortedQuantile(sorted, 0.5);
    const q3 = sortedQuantile(sorted, 0.75);
    const iqr = q3 - q1;
    const lowFence = q1 - 1.5 * iqr;
    const highFence = q3 + 1.5 * iqr;
    const outliers = sorted.filter((v) => v < lowFence || v > highFence);
    const inliers = sorted.filter((v) => v >= lowFence && v <= highFence);

    let skewness = 0;
    let kurtosis = 0;
    if (stdDev > 0 && n >= 3) {
      const m3 = vals.reduce((acc, v) => acc + ((v - mean) / stdDev) ** 3, 0) / n;
      const m4 = vals.reduce((acc, v) => acc + ((v - mean) / stdDev) ** 4, 0) / n;
      skewness = m3;
      kurtosis = m4 - 3;
    }

    let distributionShape = 'Approximately Symmetric';
    if (skewness > 0.75) distributionShape = 'Right-Skewed (Positive)';
    else if (skewness < -0.75) distributionShape = 'Left-Skewed (Negative)';
    else if (kurtosis > 1.5) distributionShape = 'Heavy-Tailed (Leptokurtic)';

    const missingPct = rows.length > 0 ? ((rows.length - n) / rows.length) * 100 : 0;
    const cvPct = mean !== 0 ? (stdDev / Math.abs(mean)) * 100 : 0;

    descriptiveStats.push({
      column: col,
      n,
      missingPct: round(missingPct, 1),
      mean: round(mean, 3),
      median: round(median, 3),
      stdDev: round(stdDev, 3),
      variance: round(variance, 3),
      min: round(sorted[0], 3),
      q1: round(q1, 3),
      q3: round(q3, 3),
      iqr: round(iqr, 3),
      max: round(sorted[sorted.length - 1], 3),
      skewness: round(skewness, 3),
      kurtosis: round(kurtosis, 3),
      cvPct: round(cvPct, 1),
      outlierCount: outliers.length,
      outlierPct: round((outliers.length / n) * 100, 1),
      distributionShape,
    });

    numericBoxStats.push({
      group: col,
      n,
      mean: round(mean, 3),
      median: round(median, 3),
      stdDev: round(stdDev, 3),
      min: round(sorted[0], 3),
      whiskerLow: round(inliers[0] ?? sorted[0], 3),
      q1: round(q1, 3),
      q3: round(q3, 3),
      whiskerHigh: round(inliers[inliers.length - 1] ?? sorted[sorted.length - 1], 3),
      max: round(sorted[sorted.length - 1], 3),
      iqr: round(iqr, 3),
      outlierValues: outliers.slice(0, 12).map((v) => round(v, 3)),
    });
  }

  // Pairwise Correlations (Pearson + Spearman + p-value)
  const correlationPairs: CorrelationPairRow[] = [];
  const numCols = profile.numericalColumns.slice(0, 10);
  for (let i = 0; i < numCols.length; i++) {
    for (let j = i + 1; j < numCols.length; j++) {
      const xs: number[] = [];
      const ys: number[] = [];
      for (const row of rows) {
        const a = toNum(row[numCols[i]]);
        const b = toNum(row[numCols[j]]);
        if (a !== null && b !== null) {
          xs.push(a);
          ys.push(b);
        }
      }
      if (xs.length < 3) continue;
      const r = pearsonR(xs, ys);
      const rho = pearsonR(rankArray(xs), rankArray(ys));
      const denom = Math.max(1e-12, 1 - r * r);
      const tStat = r * Math.sqrt((xs.length - 2) / denom);
      const pVal = twoTailedTTestPValue(tStat, xs.length - 2);
      const absR = Math.abs(r);
      const strength =
        absR >= 0.7 ? 'Strong' : absR >= 0.4 ? 'Moderate' : absR >= 0.2 ? 'Weak' : 'Negligible';

      correlationPairs.push({
        colA: numCols[i],
        colB: numCols[j],
        pearsonR: round(r, 4),
        spearmanRho: round(rho, 4),
        tStatistic: round(tStat, 3),
        pValue: round(pVal, 5),
        n: xs.length,
        strength,
        significant: pVal < 0.05,
      });
    }
  }
  correlationPairs.sort((a, b) => Math.abs(b.pearsonR) - Math.abs(a.pearsonR));

  // Group-wise comparison + Hypothesis Testing
  const groupCol =
    (selectedGroupCol && profile.categoricalColumns.includes(selectedGroupCol) ? selectedGroupCol : null) ??
    profile.categoricalColumns.find((c) => {
      const cp = profile.columns.find((x) => x.name === c);
      return cp && cp.uniqueCount >= 2 && cp.uniqueCount <= 12;
    }) ??
    profile.categoricalColumns[0] ??
    null;

  const metricCol =
    (selectedMetricCol && profile.numericalColumns.includes(selectedMetricCol) ? selectedMetricCol : null) ??
    profile.numericalColumns[0] ??
    null;

  const groupComparisons: GroupBoxStat[] = [];
  const groupedValues = new Map<string, number[]>();

  if (groupCol && metricCol) {
    for (const r of rows) {
      const g = String(r[groupCol] ?? '').trim();
      const v = toNum(r[metricCol]);
      if (!g || v === null) continue;
      const list = groupedValues.get(g) ?? [];
      list.push(v);
      groupedValues.set(g, list);
    }

    const entries = Array.from(groupedValues.entries())
      .sort((a, b) => b[1].length - a[1].length)
      .slice(0, 10);

    for (const [grp, vals] of entries) {
      const sorted = [...vals].sort((a, b) => a - b);
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.length > 1 ? vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (vals.length - 1) : 0;
      const q1 = sortedQuantile(sorted, 0.25);
      const median = sortedQuantile(sorted, 0.5);
      const q3 = sortedQuantile(sorted, 0.75);
      const iqr = q3 - q1;
      const lowF = q1 - 1.5 * iqr;
      const highF = q3 + 1.5 * iqr;
      const inliers = sorted.filter((v) => v >= lowF && v <= highF);
      const outliers = sorted.filter((v) => v < lowF || v > highF);

      groupComparisons.push({
        group: grp,
        n: vals.length,
        mean: round(mean, 3),
        median: round(median, 3),
        stdDev: round(Math.sqrt(variance), 3),
        min: round(sorted[0], 3),
        whiskerLow: round(inliers[0] ?? sorted[0], 3),
        q1: round(q1, 3),
        q3: round(q3, 3),
        whiskerHigh: round(inliers[inliers.length - 1] ?? sorted[sorted.length - 1], 3),
        max: round(sorted[sorted.length - 1], 3),
        iqr: round(iqr, 3),
        outlierValues: outliers.slice(0, 8).map((v) => round(v, 3)),
      });
    }
  }

  const hypothesisTest = computeHypothesisTest(groupCol, metricCol, groupedValues);

  return {
    descriptiveStats,
    correlationPairs,
    groupColumn: groupCol,
    metricColumn: metricCol,
    groupComparisons,
    hypothesisTest,
    numericBoxStats,
  };
}

function computeHypothesisTest(
  groupCol: string | null,
  metricCol: string | null,
  groupedValues: Map<string, number[]>
): HypothesisTestResult {
  const validGroups = Array.from(groupedValues.entries()).filter(([, vals]) => vals.length >= 2);

  if (!groupCol || !metricCol || validGroups.length < 2) {
    return {
      applicable: false,
      testName: 'Group Comparison Hypothesis Test',
      groupColumn: groupCol || 'N/A',
      metricColumn: metricCol || 'N/A',
      statisticLabel: 'N/A',
      statisticValue: 0,
      dfLabel: 'N/A',
      pValue: 1,
      alpha: 0.05,
      significant: false,
      effectSizeLabel: 'N/A',
      effectSizeValue: 0,
      effectMagnitude: 'Insufficient data',
      explanation:
        'At least 2 groups with 2 or more numeric observations each are required to perform Welch t-test or One-Way ANOVA.',
    };
  }

  // Two groups: Welch's two-sample t-test
  if (validGroups.length === 2) {
    const [nameA, valsA] = validGroups[0];
    const [nameB, valsB] = validGroups[1];
    const n1 = valsA.length;
    const n2 = valsB.length;
    const m1 = valsA.reduce((a, b) => a + b, 0) / n1;
    const m2 = valsB.reduce((a, b) => a + b, 0) / n2;
    const v1 = valsA.reduce((acc, v) => acc + (v - m1) ** 2, 0) / (n1 - 1);
    const v2 = valsB.reduce((acc, v) => acc + (v - m2) ** 2, 0) / (n2 - 1);
    const se = Math.sqrt(v1 / n1 + v2 / n2);

    if (se <= 1e-12) {
      return {
        applicable: false,
        testName: "Welch's Two-Sample t-Test",
        groupColumn: groupCol,
        metricColumn: metricCol,
        statisticLabel: 't',
        statisticValue: 0,
        dfLabel: String(n1 + n2 - 2),
        pValue: 1,
        alpha: 0.05,
        significant: false,
        effectSizeLabel: "Cohen's d",
        effectSizeValue: 0,
        effectMagnitude: 'Zero variance',
        explanation: `Both '${nameA}' and '${nameB}' have zero within-group variance for ${metricCol}.`,
      };
    }

    const tStat = (m1 - m2) / se;
    const dfNum = (v1 / n1 + v2 / n2) ** 2;
    const dfDen = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1);
    const df = dfDen > 0 ? dfNum / dfDen : n1 + n2 - 2;
    const pValue = twoTailedTTestPValue(tStat, df);
    const pooledSd = Math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)) || 1;
    const cohenD = (m1 - m2) / pooledSd;
    const absD = Math.abs(cohenD);
    const mag = absD >= 0.8 ? 'Large' : absD >= 0.5 ? 'Medium' : absD >= 0.2 ? 'Small' : 'Negligible';
    const sig = pValue < 0.05;

    return {
      applicable: true,
      testName: "Welch's Two-Sample t-Test",
      groupColumn: groupCol,
      metricColumn: metricCol,
      statisticLabel: 't-statistic',
      statisticValue: round(tStat, 4),
      dfLabel: `df = ${round(df, 1)}`,
      pValue: round(pValue, 5),
      alpha: 0.05,
      significant: sig,
      effectSizeLabel: "Cohen's d",
      effectSizeValue: round(cohenD, 3),
      effectMagnitude: mag,
      explanation: sig
        ? `Statistically significant difference in mean ${metricCol} between '${nameA}' (${round(m1, 2)}) and '${nameB}' (${round(m2, 2)}) at α = 0.05 (p = ${pValue < 0.001 ? '< 0.001' : pValue.toFixed(4)}, ${mag.toLowerCase()} effect size).`
        : `No statistically significant difference in mean ${metricCol} between '${nameA}' (${round(m1, 2)}) and '${nameB}' (${round(m2, 2)}) at α = 0.05 (p = ${pValue.toFixed(4)}). Observed difference could reflect sampling variability.`,
    };
  }

  // 3+ groups: One-Way ANOVA F-test
  const groups = validGroups.slice(0, 12);
  const allVals = groups.flatMap(([, v]) => v);
  const grandN = allVals.length;
  const k = groups.length;
  const grandMean = allVals.reduce((a, b) => a + b, 0) / grandN;

  let ssBetween = 0;
  let ssWithin = 0;
  for (const [, vals] of groups) {
    const gMean = vals.reduce((a, b) => a + b, 0) / vals.length;
    ssBetween += vals.length * (gMean - grandMean) ** 2;
    for (const v of vals) {
      ssWithin += (v - gMean) ** 2;
    }
  }
  const df1 = k - 1;
  const df2 = grandN - k;
  const msBetween = ssBetween / df1;
  const msWithin = df2 > 0 ? ssWithin / df2 : 0;
  const fStat = msWithin > 1e-12 ? msBetween / msWithin : 0;
  const pValue = msWithin > 1e-12 ? fTestPValue(fStat, df1, df2) : 1;
  const ssTotal = ssBetween + ssWithin;
  const etaSq = ssTotal > 0 ? ssBetween / ssTotal : 0;
  const mag = etaSq >= 0.14 ? 'Large' : etaSq >= 0.06 ? 'Medium' : etaSq >= 0.01 ? 'Small' : 'Negligible';
  const sig = pValue < 0.05;

  return {
    applicable: true,
    testName: 'One-Way ANOVA (F-Test)',
    groupColumn: groupCol,
    metricColumn: metricCol,
    statisticLabel: 'F-statistic',
    statisticValue: round(fStat, 4),
    dfLabel: `df = (${df1}, ${df2})`,
    pValue: round(pValue, 5),
    alpha: 0.05,
    significant: sig,
    effectSizeLabel: 'Eta-squared (η²)',
    effectSizeValue: round(etaSq, 4),
    effectMagnitude: mag,
    explanation: sig
      ? `Statistically significant variation in mean ${metricCol} across ${k} '${groupCol}' groups (F = ${round(fStat, 2)}, p = ${pValue < 0.001 ? '< 0.001' : pValue.toFixed(4)}). Group membership explains ${(etaSq * 100).toFixed(1)}% of total variance (${mag.toLowerCase()} effect).`
      : `No statistically significant difference in mean ${metricCol} across the ${k} '${groupCol}' groups at α = 0.05 (F = ${round(fStat, 2)}, p = ${pValue.toFixed(4)}).`,
  };
}

// ---------------------------------------------------------------------------
// Enhancement 5: Intelligent Visualization Recommendations
// ---------------------------------------------------------------------------

export type ChartChoice =
  | 'bar'
  | 'horizontal_bar'
  | 'line'
  | 'pie'
  | 'histogram'
  | 'scatter'
  | 'box'
  | 'heatmap';

export interface VisualizationRecommendation {
  chartType: ChartChoice;
  title: string;
  xColumn: string;
  yColumn: string;
  suitabilityScore: number;
  rationale: string;
  avoidanceWarnings: string[];
}

export function recommendVisualizations(
  profile: DatasetProfile,
  rows: Record<string, string>[],
  analysis?: AnalysisResult
): VisualizationRecommendation[] {
  const recs: VisualizationRecommendation[] = [];
  const numCols = profile.numericalColumns;
  const catCols = profile.categoricalColumns;
  const dtCols = profile.datetimeColumns;

  // 1. Primary recommendation aligned with active analysis intent
  if (analysis && analysis.rows.length > 0) {
    const warnings: string[] = [];
    let primaryType: ChartChoice =
      analysis.recommendedChart === 'table' ? 'bar' : (analysis.recommendedChart as ChartChoice);

    if (analysis.rows.length > 7) {
      warnings.push(`Avoid Pie chart: ${analysis.rows.length} categories exceed the readable 7-slice limit.`);
    }
    const hasNeg = analysis.rows.some((r) => Number(r[analysis.yColumn]) < 0);
    if (hasNeg) {
      warnings.push('Avoid Pie chart: negative metric values cannot be represented accurately as part-of-whole slices.');
    }

    const rationaleMap: Record<ChartChoice, string> = {
      bar: `Vertical bars accurately compare aggregated ${analysis.yColumn} values across discrete ${analysis.xColumn} categories using a common zero baseline.`,
      horizontal_bar: `Horizontal bars rank ${analysis.xColumn} values cleanly without overlapping category labels, highlighting top-to-bottom gaps.`,
      line: `A line chart preserves chronological continuity along ${analysis.xColumn} to expose growth trends, seasonality, and inflection points.`,
      pie: `A donut/pie chart shows concise part-of-whole shares for ${analysis.rows.length} positive non-overlapping categories.`,
      histogram: `A histogram groups continuous ${analysis.xColumn} observations into equal-width bins to reveal skewness, modality, and spread.`,
      scatter: `A scatter plot displays every paired (${analysis.xColumn}, ${analysis.yColumn}) observation to expose linear/non-linear relationships and outliers.`,
      box: `Box plots compare medians, interquartile ranges (Q1–Q3), and statistical outliers across groups without hiding dispersion.`,
      heatmap: `A color-coded correlation matrix condenses all pairwise numerical relationships into a single scannable grid.`,
    };

    if (!rationaleMap[primaryType]) primaryType = 'bar';
    recs.push({
      chartType: primaryType,
      title: analysis.title,
      xColumn: analysis.xColumn,
      yColumn: analysis.yColumn,
      suitabilityScore: 96,
      rationale: rationaleMap[primaryType],
      avoidanceWarnings: warnings,
    });
  }

  // 2. Time-series line recommendation
  if (dtCols[0] && numCols[0]) {
    recs.push({
      chartType: 'line',
      title: `${numCols[0]} Trend Over ${dtCols[0]}`,
      xColumn: dtCols[0],
      yColumn: numCols[0],
      suitabilityScore: 92,
      rationale: `Detected datetime column '${dtCols[0]}' and numeric metric '${numCols[0]}' — line charts are optimal for detecting temporal increases, drops, and seasonality.`,
      avoidanceWarnings: ['Avoid unsorted bar charts for long time series; preserve chronological axis order.'],
    });
  }

  // 3. Box plot for group distribution & outliers
  if (catCols[0] && numCols[0]) {
    const cp = profile.columns.find((c) => c.name === catCols[0]);
    if (cp && cp.uniqueCount >= 2 && cp.uniqueCount <= 12) {
      recs.push({
        chartType: 'box',
        title: `Distribution & Outliers of ${numCols[0]} by ${catCols[0]}`,
        xColumn: catCols[0],
        yColumn: numCols[0],
        suitabilityScore: 90,
        rationale: `'${catCols[0]}' has ${cp.uniqueCount} clean categories and '${numCols[0]}' is continuous — box plots expose median shifts, IQR spread, and outliers hidden by simple averages.`,
        avoidanceWarnings: [],
      });
    }
  }

  // 4. Correlation matrix & scatter plot when >= 2 numerical columns
  if (numCols.length >= 2) {
    recs.push({
      chartType: 'heatmap',
      title: 'Feature Correlation Matrix',
      xColumn: numCols[0],
      yColumn: numCols[1],
      suitabilityScore: 88,
      rationale: `${numCols.length} numerical features detected — a correlation matrix quickly identifies collinear predictors and strong linear drivers.`,
      avoidanceWarnings: ['Remember correlation measures linear association and does not establish causation.'],
    });
    recs.push({
      chartType: 'scatter',
      title: `${numCols[0]} vs ${numCols[1]} Relationship`,
      xColumn: numCols[0],
      yColumn: numCols[1],
      suitabilityScore: 85,
      rationale: `Both '${numCols[0]}' and '${numCols[1]}' are continuous numerical fields — scatter plots reveal clusters, slopes, and bivariate anomalies.`,
      avoidanceWarnings: [],
    });
  }

  // 5. Histogram for primary numeric spread
  if (numCols[0]) {
    recs.push({
      chartType: 'histogram',
      title: `${numCols[0]} Frequency Distribution`,
      xColumn: numCols[0],
      yColumn: 'count',
      suitabilityScore: 82,
      rationale: `Shows the empirical frequency distribution of '${numCols[0]}' across ${rows.length} rows to detect skewness and multi-modal peaks.`,
      avoidanceWarnings: [],
    });
  }

  // Deduplicate by chartType keeping highest score
  const seen = new Set<string>();
  return recs.filter((r) => {
    const key = `${r.chartType}:${r.xColumn}:${r.yColumn}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

// ---------------------------------------------------------------------------
// Enhancement 6: Stronger AI Answer Validation
// ---------------------------------------------------------------------------

export interface AnswerValidationCheck {
  checkName: string;
  status: 'Verified' | 'Warning' | 'Unsupported';
  claimed: string;
  computed: string;
  delta: string;
  evidence: string;
}

export interface AiAnswerValidationReport {
  overallStatus: 'Verified' | 'Warning' | 'Unsupported';
  verifiedCount: number;
  warningCount: number;
  unsupportedCount: number;
  verifiedFacts: string[];
  unsupportedClaims: string[];
  aiInterpretations: string[];
  dataQualityFlags: string[];
  checks: AnswerValidationCheck[];
  referencedColumns: { column: string; exists: boolean }[];
}

function parseNumericToken(raw: string): number {
  return Number(raw.replace(/[$,%\s,]/g, ''));
}

function closeEnough(a: number, b: number, absTol = 0.05, relTol = 0.005): boolean {
  const diff = Math.abs(a - b);
  return diff <= Math.max(absTol, relTol * Math.max(Math.abs(a), Math.abs(b)));
}

export function validateAiAnswer(
  answerText: string,
  headers: string[],
  rows: Record<string, string>[],
  profile: DatasetProfile,
  analysis?: AnalysisResult
): AiAnswerValidationReport {
  const checks: AnswerValidationCheck[] = [];
  const verifiedFacts: string[] = [];
  const unsupportedClaims: string[] = [];
  const aiInterpretations: string[] = [];
  const dataQualityFlags: string[] = [];
  const referencedColumnsMap = new Map<string, boolean>();

  const colLookup = new Map<string, string>();
  for (const h of headers) {
    colLookup.set(h.toLowerCase(), h);
    colLookup.set(h.toLowerCase().replace(/_/g, ' '), h);
  }

  // 0. Check dataset sufficiency & missing data warnings
  if (rows.length === 0) {
    dataQualityFlags.push('Active dataset contains 0 rows — no numerical claims can be supported.');
  } else if (rows.length < 5) {
    dataQualityFlags.push(`Small sample size (n = ${rows.length} rows); statistical estimates carry high uncertainty.`);
  }
  for (const cp of profile.columns) {
    if (cp.missingPct >= 15) {
      dataQualityFlags.push(`Column '${cp.name}' has ${cp.missingPct}% missing values (${cp.missingCount} nulls).`);
    }
  }

  const cleanText = answerText.trim();
  if (!cleanText) {
    return {
      overallStatus: 'Warning',
      verifiedCount: 0,
      warningCount: 1,
      unsupportedCount: 0,
      verifiedFacts: [],
      unsupportedClaims: [],
      aiInterpretations: [],
      dataQualityFlags,
      checks: [
        {
          checkName: 'Answer Input',
          status: 'Warning',
          claimed: '(empty)',
          computed: 'N/A',
          delta: '—',
          evidence: 'Enter an AI-generated answer or analytical claim to verify against dataset ground truth.',
        },
      ],
      referencedColumns: [],
    };
  }

  // Split into sentences to distinguish verified numerical claims from qualitative AI interpretations
  const sentences = cleanText
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const statPatterns: {
    kind: 'sum' | 'mean' | 'median' | 'min' | 'max' | 'count';
    label: string;
    regex: RegExp;
  }[] = [
    {
      kind: 'sum',
      label: 'Total',
      regex: /\b(?:total|sum(?:\s+of)?)\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals|of|at|reached)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\b/gi,
    },
    {
      kind: 'mean',
      label: 'Average',
      regex: /\b(?:average|avg|mean(?:\s+of)?)\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals|of|at)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\b/gi,
    },
    {
      kind: 'median',
      label: 'Median',
      regex: /\bmedian(?:\s+of)?\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals|of|at)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\b/gi,
    },
    {
      kind: 'min',
      label: 'Minimum',
      regex: /\b(?:min|minimum|lowest)(?:\s+of)?\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals|of|at)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\b/gi,
    },
    {
      kind: 'max',
      label: 'Maximum',
      regex: /\b(?:max|maximum|highest)(?:\s+of)?\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals|of|at)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\b/gi,
    },
    {
      kind: 'count',
      label: 'Count',
      regex: /\b(?:count(?:\s+of)?|number\s+of)\s+([a-z][a-z0-9_\s]{1,30}?)\s+(?:is|was|=|equals)\s+(\d[\d,]*)\b/gi,
    },
  ];

  // Also detect explicit backtick/quoted column references like `revenue` or 'profit_margin'
  const explicitColRefs = cleanText.matchAll(/[`']([a-zA-Z][a-zA-Z0-9_]{2,40})[`']/g);
  const commonNonCols = new Set(['sum', 'mean', 'median', 'count', 'min', 'max', 'true', 'false', 'null', 'nan', 'verified', 'warning', 'unsupported']);
  for (const m of explicitColRefs) {
    const token = m[1];
    if (commonNonCols.has(token.toLowerCase())) continue;
    const matchedCol = colLookup.get(token.toLowerCase());
    if (matchedCol) {
      referencedColumnsMap.set(matchedCol, true);
    } else {
      // Check if it's a known categorical value rather than a nonexistent column
      const isCategoryVal = profile.columns.some((c) =>
        c.sampleValues.some((v) => v.toLowerCase() === token.toLowerCase())
      );
      if (!isCategoryVal) {
        referencedColumnsMap.set(token, false);
        checks.push({
          checkName: `Schema Column Audit (${token})`,
          status: 'Unsupported',
          claimed: token,
          computed: 'Not in schema',
          delta: 'Missing column',
          evidence: `Referenced identifier '${token}' does not exist in dataset columns (${headers.join(', ')}).`,
        });
        unsupportedClaims.push(`Referenced non-existent column '${token}'.`);
      }
    }
  }

  for (const sentence of sentences) {
    let sentenceHadNumericalCheck = false;

    for (const sp of statPatterns) {
      sp.regex.lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = sp.regex.exec(sentence)) !== null) {
        sentenceHadNumericalCheck = true;
        const rawCol = match[1].trim().replace(/\s+(value|values|amount|score)$/i, '');
        const claimedNum = parseNumericToken(match[2]);
        const resolvedCol =
          colLookup.get(rawCol.toLowerCase()) ??
          headers.find((h) => rawCol.toLowerCase().includes(h.toLowerCase()));

        if (!resolvedCol) {
          referencedColumnsMap.set(rawCol, false);
          checks.push({
            checkName: `${sp.label} Claim (${rawCol})`,
            status: 'Unsupported',
            claimed: `${rawCol} = ${claimedNum.toLocaleString()}`,
            computed: 'Column missing',
            delta: 'Invalid schema',
            evidence: `Column '${rawCol}' does not exist in ${profile.datasetName}.`,
          });
          unsupportedClaims.push(`Unsupported claim: '${rawCol}' is not a column in this dataset.`);
          continue;
        }

        referencedColumnsMap.set(resolvedCol, true);
        const vals = rows.map((r) => toNum(r[resolvedCol])).filter((v): v is number => v !== null);
        if (vals.length === 0) {
          checks.push({
            checkName: `${sp.label}(${resolvedCol})`,
            status: 'Unsupported',
            claimed: claimedNum.toLocaleString(),
            computed: 'No numeric values',
            delta: 'Empty data',
            evidence: `Column '${resolvedCol}' has no valid numeric values to support this claim.`,
          });
          unsupportedClaims.push(`Claimed ${sp.label.toLowerCase()} of ${resolvedCol} (${claimedNum}) lacks numeric observations.`);
          continue;
        }

        const sorted = [...vals].sort((a, b) => a - b);
        const computedVal =
          sp.kind === 'sum'
            ? vals.reduce((a, b) => a + b, 0)
            : sp.kind === 'mean'
            ? vals.reduce((a, b) => a + b, 0) / vals.length
            : sp.kind === 'median'
            ? sortedQuantile(sorted, 0.5)
            : sp.kind === 'min'
            ? sorted[0]
            : sp.kind === 'max'
            ? sorted[sorted.length - 1]
            : vals.length;

        const diff = Math.abs(claimedNum - computedVal);
        const ok = closeEnough(claimedNum, computedVal);

        if (ok) {
          const smallSample = vals.length < 5;
          checks.push({
            checkName: `${sp.label}(${resolvedCol})`,
            status: smallSample ? 'Warning' : 'Verified',
            claimed: round(claimedNum, 2).toLocaleString(),
            computed: round(computedVal, 2).toLocaleString(),
            delta: round(diff, 4).toString(),
            evidence: smallSample
              ? `Matches computed ${sp.label.toLowerCase()} (${round(computedVal, 2)}), but sample size is small (n = ${vals.length}).`
              : `Exact match against raw dataset computation across n = ${vals.length} valid rows.`,
          });
          verifiedFacts.push(
            `Verified ${sp.label.toLowerCase()} of ${resolvedCol} = ${round(computedVal, 2).toLocaleString()} (n = ${vals.length}).`
          );
        } else {
          checks.push({
            checkName: `${sp.label}(${resolvedCol})`,
            status: 'Unsupported',
            claimed: round(claimedNum, 2).toLocaleString(),
            computed: round(computedVal, 2).toLocaleString(),
            delta: `${claimedNum > computedVal ? '+' : '-'}${round(diff, 2).toLocaleString()}`,
            evidence: `Discrepancy detected: claimed ${round(claimedNum, 2).toLocaleString()}, actual computed ${sp.label.toLowerCase()} is ${round(computedVal, 2).toLocaleString()}.`,
          });
          unsupportedClaims.push(
            `Fabricated/mismatched ${sp.label.toLowerCase()} for ${resolvedCol}: claimed ${round(claimedNum, 2).toLocaleString()}, actual is ${round(computedVal, 2).toLocaleString()}.`
          );
        }
      }
    }

    // Correlation claim check: "r = 0.85" / "correlation between X and Y is 0.85"
    const corrMatch = sentence.match(
      /correlat(?:ion|ed)\s+between\s+([a-z0-9_]+)\s+and\s+([a-z0-9_]+).*?(?:is|=|of)\s*(-?\d+(?:\.\d+)?)/i
    );
    if (corrMatch) {
      sentenceHadNumericalCheck = true;
      const cA = colLookup.get(corrMatch[1].toLowerCase());
      const cB = colLookup.get(corrMatch[2].toLowerCase());
      const claimedR = Number(corrMatch[3]);
      if (!cA || !cB) {
        checks.push({
          checkName: `Correlation(${corrMatch[1]}, ${corrMatch[2]})`,
          status: 'Unsupported',
          claimed: String(claimedR),
          computed: 'Column missing',
          delta: 'Invalid schema',
          evidence: `One or both columns ('${corrMatch[1]}', '${corrMatch[2]}') are missing from the dataset.`,
        });
        unsupportedClaims.push(`Correlation references missing column(s): ${corrMatch[1]}, ${corrMatch[2]}.`);
      } else {
        referencedColumnsMap.set(cA, true);
        referencedColumnsMap.set(cB, true);
        const xs: number[] = [];
        const ys: number[] = [];
        for (const r of rows) {
          const a = toNum(r[cA]);
          const b = toNum(r[cB]);
          if (a !== null && b !== null) {
            xs.push(a);
            ys.push(b);
          }
        }
        const actualR = pearsonR(xs, ys);
        const ok = closeEnough(claimedR, actualR, 0.02, 0.02);
        checks.push({
          checkName: `Pearson r(${cA}, ${cB})`,
          status: ok ? 'Verified' : 'Unsupported',
          claimed: claimedR.toFixed(3),
          computed: actualR.toFixed(3),
          delta: Math.abs(claimedR - actualR).toFixed(3),
          evidence: ok
            ? `Verified Pearson correlation r = ${actualR.toFixed(3)} across ${xs.length} paired rows.`
            : `Claimed r = ${claimedR.toFixed(3)} does not match computed r = ${actualR.toFixed(3)}.`,
        });
        if (ok) verifiedFacts.push(`Verified Pearson r(${cA}, ${cB}) = ${actualR.toFixed(3)} (n = ${xs.length}).`);
        else unsupportedClaims.push(`Correlation mismatch: claimed r = ${claimedR.toFixed(3)}, actual r = ${actualR.toFixed(3)}.`);
      }
    }

    // Check against active analysis table numbers (e.g. group entity + value)
    if (!sentenceHadNumericalCheck && analysis && analysis.rows.length > 0) {
      const matchedRow = analysis.rows.find((row) => {
        const entity = String(row[analysis.xColumn] ?? '').trim();
        return entity.length >= 2 && new RegExp(`\\b${entity.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(sentence);
      });
      if (matchedRow) {
        const numsInSentence = Array.from(sentence.matchAll(/\$?(-?\d[\d,]*(?:\.\d+)?)(%)?/g)).map((m) => ({
          val: parseNumericToken(m[1]),
          isPct: Boolean(m[2]),
        }));
        const actualVal = Number(matchedRow[analysis.yColumn]);
        const actualPct = matchedRow.share_pct !== undefined ? Number(matchedRow.share_pct) : null;
        if (numsInSentence.length > 0 && Number.isFinite(actualVal)) {
          sentenceHadNumericalCheck = true;
          const entity = String(matchedRow[analysis.xColumn]);
          for (const item of numsInSentence) {
            if (item.isPct && actualPct !== null) {
              const ok = closeEnough(item.val, actualPct, 0.25, 0.02);
              checks.push({
                checkName: `Group Share (${entity})`,
                status: ok ? 'Verified' : 'Unsupported',
                claimed: `${item.val}%`,
                computed: `${actualPct}%`,
                delta: `${round(Math.abs(item.val - actualPct), 2)}%`,
                evidence: ok
                  ? `Share percentage for '${entity}' matches active computation (${actualPct}%).`
                  : `Claimed share ${item.val}% for '${entity}' contradicts computed share ${actualPct}%.`,
              });
              if (ok) verifiedFacts.push(`Verified '${entity}' accounts for ${actualPct}% share.`);
              else unsupportedClaims.push(`Mismatch for '${entity}' share: claimed ${item.val}%, computed ${actualPct}%.`);
            } else if (!item.isPct) {
              const ok = closeEnough(item.val, actualVal, 0.5, 0.01);
              // Ignore small integers like "top 5" or row counts if they match row count
              const matchesCount =
                matchedRow.record_count !== undefined && Number(matchedRow.record_count) === item.val;
              if (ok || matchesCount) {
                checks.push({
                  checkName: `Segment Value (${entity})`,
                  status: 'Verified',
                  claimed: item.val.toLocaleString(),
                  computed: (matchesCount ? Number(matchedRow.record_count) : actualVal).toLocaleString(),
                  delta: '0',
                  evidence: `Confirmed against computed table row for '${entity}'.`,
                });
                verifiedFacts.push(`Verified '${entity}' ${analysis.yColumn} = ${actualVal.toLocaleString()}.`);
              } else {
                checks.push({
                  checkName: `Segment Value (${entity})`,
                  status: 'Unsupported',
                  claimed: item.val.toLocaleString(),
                  computed: actualVal.toLocaleString(),
                  delta: round(Math.abs(item.val - actualVal), 2).toLocaleString(),
                  evidence: `Claimed value ${item.val.toLocaleString()} for '${entity}' does not match computed ${analysis.yColumn} (${actualVal.toLocaleString()}).`,
                });
                unsupportedClaims.push(
                  `Discrepancy for '${entity}': claimed ${item.val.toLocaleString()}, computed ${actualVal.toLocaleString()}.`
                );
              }
            }
          }
        }
      }
    }

    if (!sentenceHadNumericalCheck) {
      // Check if sentence contains unverified raw numbers without clear grounding
      const hasUnverifiedNumbers = /\$?\d[\d,]*(?:\.\d+)?%?/.test(sentence);
      if (hasUnverifiedNumbers) {
        checks.push({
          checkName: 'Unverified Numeric Statement',
          status: 'Warning',
          claimed: sentence.slice(0, 90),
          computed: 'Requires explicit column/metric mapping',
          delta: 'Unchecked',
          evidence:
            'Sentence contains numerical values that could not be mapped unambiguously to a dataset column and aggregation.',
        });
      }
      aiInterpretations.push(sentence);
    }
  }

  // Record verified columns mentioned in text
  for (const h of headers) {
    if (new RegExp(`\\b${h.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(cleanText)) {
      if (!referencedColumnsMap.has(h)) referencedColumnsMap.set(h, true);
    }
  }

  const verifiedCount = checks.filter((c) => c.status === 'Verified').length;
  const warningCount = checks.filter((c) => c.status === 'Warning').length;
  const unsupportedCount = checks.filter((c) => c.status === 'Unsupported').length;

  let overallStatus: 'Verified' | 'Warning' | 'Unsupported' = 'Verified';
  if (unsupportedCount > 0 || rows.length === 0) overallStatus = 'Unsupported';
  else if (warningCount > 0 || verifiedCount === 0 || dataQualityFlags.length > 0) overallStatus = 'Warning';

  return {
    overallStatus,
    verifiedCount,
    warningCount,
    unsupportedCount,
    verifiedFacts,
    unsupportedClaims,
    aiInterpretations,
    dataQualityFlags,
    checks,
    referencedColumns: Array.from(referencedColumnsMap.entries()).map(([column, exists]) => ({
      column,
      exists,
    })),
  };
}
