import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Brain,
  CheckCircle2,
  Lightbulb,
  MessageSquare,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sigma,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import type { AnalysisResult, DatasetProfile } from '../engine/smartpromptEngine';
import {
  executeNaturalLanguageQuery,
  generateBusinessInsights,
  generateExampleQuestions,
  recommendVisualizations,
  runAdvancedStatistics,
  validateAiAnswer,
  type AiAnswerValidationReport,
  type BusinessInsight,
  type ChartChoice,
  type NLQueryTurn,
  type VisualizationRecommendation,
} from '../engine/advancedAnalytics';
import {
  inspectPredictiveSuitability,
  runPredictiveModel,
  type PredictiveModelResult,
  type PredictiveTaskType,
} from '../engine/predictiveEngine';
import {
  requestAiBusinessNarrative,
  requestAiQueryPlan,
  requestAiResultExplanation,
  type AiNarrativeResponse,
} from '../engine/aiClient';
import { ActualVsPredictedChart, AnalysisChart, BoxPlotChart } from './Charts';

function statusBadgeStyle(status: 'Verified' | 'Warning' | 'Unsupported'): string {
  if (status === 'Verified') {
    return 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800';
  }
  if (status === 'Warning') {
    return 'bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800';
  }
  return 'bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300 border-red-200 dark:border-red-800';
}

function impactBadgeStyle(impact: 'High' | 'Medium' | 'Low'): string {
  if (impact === 'High') {
    return 'bg-indigo-50 dark:bg-indigo-950/50 text-indigo-700 dark:text-indigo-300 border-indigo-200 dark:border-indigo-800';
  }
  if (impact === 'Medium') {
    return 'bg-blue-50 dark:bg-blue-950/50 text-blue-800 dark:text-blue-300 border-blue-200 dark:border-blue-800';
  }
  return 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700';
}

// ---------------------------------------------------------------------------
// Enhancement 1: Natural Language Data Query Panel (with Follow-Up Context)
// ---------------------------------------------------------------------------

interface NLQueryPanelProps {
  headers: string[];
  rows: Record<string, string>[];
  profile: DatasetProfile;
  correlationMatrix: { columns: string[]; matrix: number[][] };
  onSyncAnalysis?: (analysis: AnalysisResult, question: string) => void;
}

export const NLQueryPanel: React.FC<NLQueryPanelProps> = ({
  headers,
  rows,
  profile,
  correlationMatrix,
  onSyncAnalysis,
}) => {
  const exampleQuestions = useMemo(() => generateExampleQuestions(profile), [profile]);
  const [question, setQuestion] = useState<string>('');
  const [turns, setTurns] = useState<NLQueryTurn[]>([]);
  const [loading, setLoading] = useState(false);

  // Reset conversation turns when dataset changes
  useEffect(() => {
    setTurns([]);
    setQuestion('');
  }, [profile.datasetName, rows.length]);

  const latestTurn = turns.length > 0 ? turns[turns.length - 1] : null;

  const handleAsk = async (rawQ?: string) => {
    const q = (rawQ ?? question).trim();
    if (!q || loading) return;
    setLoading(true);
    try {
      const contextSummary = turns.slice(-3).map((t) => ({
        question: t.question,
        intent: t.taskPlan.intent,
        metric: t.taskPlan.metrics[0] ?? '',
        groupBy: t.taskPlan.groupBy[0] ?? '',
        filters: t.taskPlan.filters.map((f) => `${f.column}=${f.value}`).join(', '),
      }));

      // Ask server-side Gemini planner (falls back gracefully when unavailable)
      const aiPlanResp = await requestAiQueryPlan(q, profile, contextSummary);
      const turn = executeNaturalLanguageQuery(q, headers, rows, profile, latestTurn, aiPlanResp);
      setTurns((prev) => [...prev, turn]);
      setQuestion('');
      onSyncAnalysis?.(turn.analysis, q);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <MessageSquare className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Natural Language Data Query (Multi-Turn)
            </h2>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
            Ask plain-English questions and follow-ups over <span className="font-mono">{profile.datasetName}</span>.
            All numerical results are computed deterministically from your dataset.
          </p>
        </div>
        {turns.length > 0 && (
          <button
            type="button"
            onClick={() => setTurns([])}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer self-start"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset Context ({turns.length})</span>
          </button>
        )}
      </div>

      {/* Quick schema-aware example questions */}
      <div className="flex flex-wrap gap-1.5">
        {exampleQuestions.map((ex) => (
          <button
            key={ex}
            type="button"
            onClick={() => handleAsk(ex)}
            disabled={loading}
            className="px-2.5 py-1 rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 hover:border-indigo-300 dark:hover:border-indigo-600 text-xs text-slate-700 dark:text-slate-300 transition-colors cursor-pointer disabled:opacity-50"
          >
            {ex}
          </button>
        ))}
      </div>

      {/* Input form */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void handleAsk();
        }}
        className="flex flex-col sm:flex-row gap-2"
      >
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={
            latestTurn
              ? `Ask a follow-up (e.g., "What about the lowest?" or "Show top 3 instead")...`
              : `Ask a question about ${profile.datasetName}...`
          }
          className="flex-1 px-3 py-2 text-sm border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-md bg-blue-900 dark:bg-indigo-600 text-white text-sm font-medium hover:bg-blue-950 dark:hover:bg-indigo-700 disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Play className="h-3.5 w-3.5" />
          <span>{loading ? 'Analyzing...' : 'Ask Dataset'}</span>
        </button>
      </form>

      {/* Active multi-turn thread */}
      {turns.length > 0 && (
        <div className="space-y-4 pt-2 border-t border-slate-100 dark:border-slate-800">
          {turns.slice(-3).map((turn, idx) => (
            <div
              key={turn.id}
              className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-800/30 p-4 space-y-3"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-slate-900 dark:text-white">
                      Q{turns.length - Math.min(3, turns.length) + idx + 1}: {turn.question}
                    </span>
                    {turn.isFollowUp && (
                      <span className="px-1.5 py-0.5 text-[10px] font-medium rounded border border-indigo-200 dark:border-indigo-800 bg-indigo-50 dark:bg-indigo-950/50 text-indigo-700 dark:text-indigo-300">
                        Follow-Up Context
                      </span>
                    )}
                    <span className="px-1.5 py-0.5 text-[10px] font-mono rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400">
                      {turn.plannedBy === 'gemini' ? 'Gemini Plan + Computed' : 'Deterministic Engine'}
                    </span>
                  </div>
                  <p className="text-sm font-medium text-blue-950 dark:text-indigo-200">{turn.answerHeadline}</p>
                  <p className="text-xs text-slate-600 dark:text-slate-400">{turn.interpretation}</p>
                </div>
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-xs font-semibold ${statusBadgeStyle(
                    turn.validation.overallStatus
                  )}`}
                >
                  <ShieldCheck className="h-3.5 w-3.5" />
                  {turn.validation.overallStatus}
                </span>
              </div>

              {/* Show chart & compact table for the most recent turn */}
              {idx === Math.min(3, turns.length) - 1 && (
                <div className="space-y-3 pt-2 border-t border-slate-200/70 dark:border-slate-700/70">
                  <div className="bg-white dark:bg-slate-900 rounded border border-slate-200 dark:border-slate-800 p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                        {turn.analysis.title}
                      </span>
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        Recommended: <strong className="font-mono">{turn.chartRecommendation.chartType}</strong> —{' '}
                        {turn.chartRecommendation.rationale}
                      </span>
                    </div>
                    <AnalysisChart
                      analysis={turn.analysis}
                      chartOverride={turn.chartRecommendation.chartType}
                      correlationMatrix={correlationMatrix}
                    />
                  </div>

                  {turn.analysis.rows.length > 0 && (
                    <div className="overflow-x-auto bg-white dark:bg-slate-900 rounded border border-slate-200 dark:border-slate-800">
                      <table className="w-full text-xs text-left">
                        <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                          <tr>
                            {turn.analysis.columns.map((col) => (
                              <th key={col} className="px-3 py-2 font-mono">
                                {col}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                          {turn.analysis.rows.slice(0, 8).map((r, ri) => (
                            <tr key={ri}>
                              {turn.analysis.columns.map((col) => {
                                const v = r[col];
                                return (
                                  <td
                                    key={col}
                                    className={`px-3 py-2 ${
                                      typeof v === 'number' ? 'font-mono num-tabular font-medium' : ''
                                    }`}
                                  >
                                    {typeof v === 'number'
                                      ? v.toLocaleString(undefined, { maximumFractionDigits: 2 })
                                      : String(v ?? '')}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Enhancement 2: Evidence-Backed Business Insights Panel
// ---------------------------------------------------------------------------

interface BusinessInsightsPanelProps {
  headers: string[];
  rows: Record<string, string>[];
  profile: DatasetProfile;
  compact?: boolean;
  onSendNarrativeToValidator?: (narrativeText: string) => void;
}

export const BusinessInsightsPanel: React.FC<BusinessInsightsPanelProps> = ({
  headers,
  rows,
  profile,
  compact = false,
  onSendNarrativeToValidator,
}) => {
  const insights: BusinessInsight[] = useMemo(
    () => generateBusinessInsights(headers, rows, profile),
    [headers, rows, profile]
  );

  const [aiResp, setAiResp] = useState<AiNarrativeResponse | null>(null);
  const [aiValidation, setAiValidation] = useState<AiAnswerValidationReport | null>(null);
  const [loadingAi, setLoadingAi] = useState(false);

  useEffect(() => {
    setAiResp(null);
    setAiValidation(null);
  }, [profile.datasetName, rows.length]);

  const handleGenerateAiSummary = async () => {
    setLoadingAi(true);
    try {
      const computedFacts = {
        dataset: profile.datasetName,
        rowCount: profile.rowCount,
        columnCount: profile.columnCount,
        insights: insights.map((ins) => ({
          category: ins.category,
          title: ins.title,
          finding: ins.finding,
          supportingMetrics: ins.supportingMetrics,
        })),
      };
      const resp = await requestAiBusinessNarrative(profile.datasetName, computedFacts);
      setAiResp(resp);
      if (resp.usedGemini && resp.narrative) {
        const combinedText = [
          resp.narrative.executiveSummary,
          ...resp.narrative.keyFindings,
          ...resp.narrative.recommendations,
        ].join(' ');
        setAiValidation(validateAiAnswer(combinedText, headers, rows, profile));
      }
    } finally {
      setLoadingAi(false);
    }
  };

  const visibleInsights = compact ? insights.slice(0, 3) : insights;

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Lightbulb className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              AI-Powered Business Insights
            </h2>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
            Automatically detected trends, segment gaps, correlations, and recommendations backed by computed values.
          </p>
        </div>
        {!compact && insights.length > 0 && (
          <button
            type="button"
            onClick={() => void handleGenerateAiSummary()}
            disabled={loadingAi}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-indigo-200 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/40 text-xs font-medium text-indigo-800 dark:text-indigo-300 hover:bg-indigo-100 dark:hover:bg-indigo-900/50 cursor-pointer disabled:opacity-50 self-start"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>{loadingAi ? 'Synthesizing...' : 'Generate Executive Narrative (AI)'}</span>
          </button>
        )}
      </div>

      {/* Optional Gemini narrative — clearly separated from verified computed cards */}
      {aiResp && (
        <div className="rounded-md border border-indigo-200 dark:border-indigo-800 bg-indigo-50/40 dark:bg-indigo-950/20 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-indigo-900 dark:text-indigo-300">
              <Sparkles className="h-3.5 w-3.5" />
              <span>
                {aiResp.usedGemini
                  ? 'AI Interpretation (Grounded in Computed Facts)'
                  : 'Local Evidence Summary (Server AI Not Configured)'}
              </span>
            </div>
            {aiValidation && (
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[11px] font-semibold ${statusBadgeStyle(
                  aiValidation.overallStatus
                )}`}
              >
                <ShieldCheck className="h-3 w-3" />
                Verified vs Dataset: {aiValidation.overallStatus}
              </span>
            )}
          </div>

          {aiResp.usedGemini && aiResp.narrative ? (
            <>
              <p className="text-xs text-slate-800 dark:text-slate-200 leading-relaxed">
                {aiResp.narrative.executiveSummary}
              </p>
              {aiResp.narrative.recommendations.length > 0 && (
                <ul className="space-y-1 text-xs text-slate-700 dark:text-slate-300 list-disc pl-4">
                  {aiResp.narrative.recommendations.map((rec, i) => (
                    <li key={i}>{rec}</li>
                  ))}
                </ul>
              )}
              {onSendNarrativeToValidator && (
                <button
                  type="button"
                  onClick={() =>
                    onSendNarrativeToValidator(
                      [aiResp.narrative!.executiveSummary, ...aiResp.narrative!.keyFindings].join(' ')
                    )
                  }
                  className="text-xs font-medium text-indigo-700 dark:text-indigo-400 hover:underline cursor-pointer"
                >
                  Inspect full claim verification in Self-Validation →
                </button>
              )}
            </>
          ) : (
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {aiResp.reason ||
                aiResp.detail ||
                'All deterministic business insights below are directly calculated from your dataset.'}
            </p>
          )}
        </div>
      )}

      {visibleInsights.length === 0 ? (
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Upload or select a dataset with numerical and categorical columns to compute business insights.
        </p>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {visibleInsights.map((ins) => (
            <div
              key={ins.id}
              className="rounded-md border border-slate-200 dark:border-slate-800 p-4 space-y-2.5 bg-slate-50/40 dark:bg-slate-800/20"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <span className="text-[11px] uppercase tracking-wide font-semibold text-slate-500 dark:text-slate-400">
                    {ins.category.replace('_', ' ')}
                  </span>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white mt-0.5">{ins.title}</h3>
                </div>
                <span className={`px-2 py-0.5 text-[11px] font-medium rounded border shrink-0 ${impactBadgeStyle(ins.impact)}`}>
                  {ins.impact} Impact
                </span>
              </div>

              <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{ins.finding}</p>

              {/* Supporting computed values */}
              <div className="flex flex-wrap gap-2 pt-1">
                {ins.supportingMetrics.map((m) => (
                  <div
                    key={m.label}
                    className="px-2 py-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11px]"
                  >
                    <span className="text-slate-500 dark:text-slate-400">{m.label}: </span>
                    <strong className="font-mono num-tabular text-slate-900 dark:text-slate-100">{m.value}</strong>
                  </div>
                ))}
              </div>

              <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/60 text-xs text-slate-700 dark:text-slate-300">
                <span className="font-semibold text-blue-900 dark:text-indigo-400">Actionable Recommendation: </span>
                {ins.recommendation}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Enhancement 3: Advanced Statistical Analysis View
// ---------------------------------------------------------------------------

interface StatisticsViewProps {
  rows: Record<string, string>[];
  profile: DatasetProfile;
  correlationMatrix: { columns: string[]; matrix: number[][] };
}

export const StatisticsView: React.FC<StatisticsViewProps> = ({ rows, profile, correlationMatrix }) => {
  const [groupCol, setGroupCol] = useState<string>(profile.categoricalColumns[0] ?? '');
  const [metricCol, setMetricCol] = useState<string>(profile.numericalColumns[0] ?? '');
  const [aiExplain, setAiExplain] = useState<string | null>(null);
  const [loadingExplain, setLoadingExplain] = useState(false);

  useEffect(() => {
    setGroupCol(profile.categoricalColumns[0] ?? '');
    setMetricCol(profile.numericalColumns[0] ?? '');
    setAiExplain(null);
  }, [profile.datasetName, profile.categoricalColumns, profile.numericalColumns]);

  const statsReport = useMemo(
    () => runAdvancedStatistics(rows, profile, groupCol || undefined, metricCol || undefined),
    [rows, profile, groupCol, metricCol]
  );

  const handleExplainStats = async () => {
    setLoadingExplain(true);
    try {
      const resp = await requestAiResultExplanation('Advanced Statistical Analysis', {
        dataset: profile.datasetName,
        hypothesisTest: statsReport.hypothesisTest,
        topCorrelations: statsReport.correlationPairs.slice(0, 5),
        descriptiveSummary: statsReport.descriptiveStats.slice(0, 5),
      });
      setAiExplain(
        resp.usedGemini && resp.explanation
          ? resp.explanation
          : statsReport.hypothesisTest.explanation
      );
    } finally {
      setLoadingExplain(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-white">Statistical Analysis</h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
            Descriptive distributions, skewness/kurtosis, IQR outliers, Pearson &amp; Spearman correlations, group comparisons, and hypothesis tests.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleExplainStats()}
          disabled={loadingExplain}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-indigo-200 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/40 text-xs font-medium text-indigo-800 dark:text-indigo-300 hover:bg-indigo-100 cursor-pointer self-start"
        >
          <Sparkles className="h-3.5 w-3.5" />
          <span>{loadingExplain ? 'Explaining...' : 'Explain Statistical Findings'}</span>
        </button>
      </div>

      {aiExplain && (
        <div className="rounded-md border border-indigo-200 dark:border-indigo-800 bg-indigo-50/40 dark:bg-indigo-950/20 p-4 text-xs text-slate-800 dark:text-slate-200 leading-relaxed">
          <div className="font-semibold text-indigo-900 dark:text-indigo-300 mb-1">Plain-Language Interpretation</div>
          {aiExplain}
        </div>
      )}

      {/* 1. Hypothesis Testing + Interactive Group Comparison */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Sigma className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Group Comparison &amp; Hypothesis Testing
              </h2>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
              Select a categorical grouping column and numerical metric to compute box-plot distributions and significance testing.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Group Column"
              value={groupCol}
              onChange={(e) => setGroupCol(e.target.value)}
              className="px-2.5 py-1.5 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800"
            >
              {profile.categoricalColumns.map((c) => (
                <option key={c} value={c}>
                  Group: {c}
                </option>
              ))}
            </select>
            <select
              aria-label="Metric Column"
              value={metricCol}
              onChange={(e) => setMetricCol(e.target.value)}
              className="px-2.5 py-1.5 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800"
            >
              {profile.numericalColumns.map((c) => (
                <option key={c} value={c}>
                  Metric: {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Hypothesis Test Summary Banner */}
        <div className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-900 dark:text-white">
              {statsReport.hypothesisTest.testName}
            </span>
            {statsReport.hypothesisTest.applicable && (
              <span
                className={`px-2 py-0.5 rounded border text-xs font-semibold ${
                  statsReport.hypothesisTest.significant
                    ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                {statsReport.hypothesisTest.significant
                  ? `Statistically Significant (p < ${statsReport.hypothesisTest.alpha})`
                  : `Not Significant (p >= ${statsReport.hypothesisTest.alpha})`}
              </span>
            )}
          </div>
          {statsReport.hypothesisTest.applicable && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
              <div>
                <div className="text-[11px] text-slate-500">{statsReport.hypothesisTest.statisticLabel}</div>
                <div className="text-sm font-mono font-semibold num-tabular">
                  {statsReport.hypothesisTest.statisticValue}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">p-value</div>
                <div className="text-sm font-mono font-semibold num-tabular">
                  {statsReport.hypothesisTest.pValue < 0.0001
                    ? '< 0.0001'
                    : statsReport.hypothesisTest.pValue.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">{statsReport.hypothesisTest.effectSizeLabel}</div>
                <div className="text-sm font-mono font-semibold num-tabular">
                  {statsReport.hypothesisTest.effectSizeValue} ({statsReport.hypothesisTest.effectMagnitude})
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Degrees of Freedom</div>
                <div className="text-sm font-mono font-semibold num-tabular">{statsReport.hypothesisTest.dfLabel}</div>
              </div>
            </div>
          )}
          <p className="text-xs text-slate-700 dark:text-slate-300 pt-1">{statsReport.hypothesisTest.explanation}</p>
        </div>

        {/* Interactive Box Plot */}
        {statsReport.groupComparisons.length > 0 && (
          <BoxPlotChart
            stats={statsReport.groupComparisons}
            xLabel={statsReport.groupColumn ?? 'Group'}
            yLabel={statsReport.metricColumn ?? 'Value'}
          />
        )}

        {/* Group Summary Table */}
        {statsReport.groupComparisons.length > 0 && (
          <div className="overflow-x-auto border-t border-slate-100 dark:border-slate-800 pt-3">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                <tr>
                  <th className="px-3 py-2">Group</th>
                  <th className="px-3 py-2 text-right">Count</th>
                  <th className="px-3 py-2 text-right">Mean</th>
                  <th className="px-3 py-2 text-right">Median</th>
                  <th className="px-3 py-2 text-right">Std Dev</th>
                  <th className="px-3 py-2 text-right">Q1 – Q3 (IQR)</th>
                  <th className="px-3 py-2 text-right">Outliers</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {statsReport.groupComparisons.map((g) => (
                  <tr key={g.group}>
                    <td className="px-3 py-2 font-medium text-slate-900 dark:text-slate-100">{g.group}</td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">{g.n}</td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">{g.mean.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">{g.median.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">{g.stdDev.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">
                      {g.q1.toLocaleString()} – {g.q3.toLocaleString()} ({g.iqr.toLocaleString()})
                    </td>
                    <td className="px-3 py-2 text-right font-mono num-tabular">{g.outlierValues.length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* 2. Descriptive Statistics & Outlier Table */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Descriptive Statistics, Distribution Shape &amp; IQR Outliers
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
              <tr>
                <th className="px-3 py-2.5">Column</th>
                <th className="px-3 py-2.5 text-right">n</th>
                <th className="px-3 py-2.5 text-right">Mean</th>
                <th className="px-3 py-2.5 text-right">Median</th>
                <th className="px-3 py-2.5 text-right">Std Dev</th>
                <th className="px-3 py-2.5 text-right">IQR</th>
                <th className="px-3 py-2.5 text-right">Skew</th>
                <th className="px-3 py-2.5 text-right">Kurtosis</th>
                <th className="px-3 py-2.5 text-right">CV%</th>
                <th className="px-3 py-2.5 text-right">Outliers</th>
                <th className="px-3 py-2.5">Distribution</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {statsReport.descriptiveStats.map((d) => (
                <tr key={d.column} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="px-3 py-2.5 font-mono font-medium text-slate-900 dark:text-slate-100">{d.column}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.n}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.mean.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.median.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.stdDev.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.iqr.toLocaleString()}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.skewness}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.kurtosis}</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">{d.cvPct}%</td>
                  <td className="px-3 py-2.5 text-right font-mono num-tabular">
                    {d.outlierCount} ({d.outlierPct}%)
                  </td>
                  <td className="px-3 py-2.5 text-slate-600 dark:text-slate-400">{d.distributionShape}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Correlation Pairs & Heatmap */}
      {statsReport.correlationPairs.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Feature Relationships (Pearson r &amp; Spearman ρ)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                  <tr>
                    <th className="px-3 py-2">Variable Pair</th>
                    <th className="px-3 py-2 text-right">Pearson r</th>
                    <th className="px-3 py-2 text-right">Spearman ρ</th>
                    <th className="px-3 py-2 text-right">p-value</th>
                    <th className="px-3 py-2">Strength</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {statsReport.correlationPairs.slice(0, 10).map((p) => (
                    <tr key={`${p.colA}:${p.colB}`}>
                      <td className="px-3 py-2 font-mono text-slate-900 dark:text-slate-100">
                        {p.colA} × {p.colB}
                      </td>
                      <td className="px-3 py-2 text-right font-mono num-tabular font-semibold">{p.pearsonR}</td>
                      <td className="px-3 py-2 text-right font-mono num-tabular">{p.spearmanRho}</td>
                      <td className="px-3 py-2 text-right font-mono num-tabular">
                        {p.pValue < 0.0001 ? '< 0.0001' : p.pValue.toFixed(4)}
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`font-medium ${
                            p.significant
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-slate-500 dark:text-slate-400'
                          }`}
                        >
                          {p.strength} {p.significant ? '(sig.)' : '(n.s.)'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white mb-3">Correlation Matrix Heatmap</h2>
            <AnalysisChart
              analysis={{
                intent: 'correlation',
                title: 'Correlation Matrix',
                summaryText: '',
                kpis: [],
                columns: correlationMatrix.columns,
                rows: [{ x: 1 }],
                xColumn: correlationMatrix.columns[0] ?? '',
                yColumn: correlationMatrix.columns[1] ?? '',
                recommendedChart: 'heatmap',
                evidence: { rowCountAnalyzed: rows.length },
                warnings: [],
              }}
              chartOverride="heatmap"
              correlationMatrix={correlationMatrix}
            />
          </div>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Enhancement 4: Predictive Analytics & Forecasting View
// ---------------------------------------------------------------------------

interface PredictiveViewProps {
  rows: Record<string, string>[];
  profile: DatasetProfile;
}

export const PredictiveView: React.FC<PredictiveViewProps> = ({ rows, profile }) => {
  const suitability = useMemo(() => inspectPredictiveSuitability(rows, profile), [rows, profile]);

  const [taskType, setTaskType] = useState<PredictiveTaskType>(suitability.recommendedTask ?? 'regression');
  const [targetColumn, setTargetColumn] = useState<string>(suitability.recommendedTarget ?? '');
  const [dateColumn, setDateColumn] = useState<string>(suitability.recommendedDateColumn ?? '');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [forecastHorizon, setForecastHorizon] = useState<number>(3);
  const [result, setResult] = useState<PredictiveModelResult | null>(null);
  const [aiExplain, setAiExplain] = useState<string | null>(null);
  const [loadingExplain, setLoadingExplain] = useState(false);

  // Sync defaults when dataset or task changes
  useEffect(() => {
    const nextTask = suitability.recommendedTask ?? 'regression';
    setTaskType(nextTask);
    const defaultTarget =
      nextTask === 'regression'
        ? suitability.regressionCandidates[0]?.column ?? ''
        : nextTask === 'classification'
        ? suitability.classificationCandidates[0]?.column ?? ''
        : suitability.forecastingCandidates[0]?.targetColumn ?? '';
    setTargetColumn(defaultTarget);
    setDateColumn(suitability.recommendedDateColumn ?? profile.datetimeColumns[0] ?? '');
    setSelectedFeatures(
      profile.columns
        .map((c) => c.name)
        .filter((c) => c !== defaultTarget && !profile.datetimeColumns.includes(c) && !/(^id$|_id$)/i.test(c))
    );
    setResult(null);
    setAiExplain(null);
  }, [profile.datasetName, rows.length, suitability, profile.columns, profile.datetimeColumns]);

  const availableTargets =
    taskType === 'regression'
      ? suitability.regressionCandidates.map((c) => c.column)
      : taskType === 'classification'
      ? suitability.classificationCandidates.map((c) => c.column)
      : Array.from(new Set(suitability.forecastingCandidates.map((c) => c.targetColumn)));

  const candidateFeatures = profile.columns
    .map((c) => c.name)
    .filter((c) => c !== targetColumn && !profile.datetimeColumns.includes(c) && !/(^id$|_id$)/i.test(c));

  const handleSwitchTask = (next: PredictiveTaskType) => {
    setTaskType(next);
    const targets =
      next === 'regression'
        ? suitability.regressionCandidates.map((c) => c.column)
        : next === 'classification'
        ? suitability.classificationCandidates.map((c) => c.column)
        : Array.from(new Set(suitability.forecastingCandidates.map((c) => c.targetColumn)));
    const nextTarget = targets[0] ?? '';
    setTargetColumn(nextTarget);
    setSelectedFeatures(
      profile.columns
        .map((c) => c.name)
        .filter((c) => c !== nextTarget && !profile.datetimeColumns.includes(c) && !/(^id$|_id$)/i.test(c))
    );
    setResult(null);
    setAiExplain(null);
  };

  const handleTrain = () => {
    const modelRes = runPredictiveModel(rows, profile, {
      taskType,
      targetColumn,
      featureColumns: selectedFeatures.length > 0 ? selectedFeatures : candidateFeatures,
      dateColumn: dateColumn || undefined,
      forecastHorizon,
    });
    setResult(modelRes);
    setAiExplain(null);
  };

  const handleExplainModel = async () => {
    if (!result || !result.canTrain) return;
    setLoadingExplain(true);
    try {
      const resp = await requestAiResultExplanation(`${result.taskType} model (${result.modelName})`, {
        targetColumn: result.targetColumn,
        features: result.selectedFeatures,
        trainSamples: result.trainSamples,
        testSamples: result.testSamples,
        metrics: result.metrics,
        topFeatures: result.featureImportance.slice(0, 5),
      });
      setAiExplain(resp.usedGemini && resp.explanation ? resp.explanation : result.summary);
    } finally {
      setLoadingExplain(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-900 dark:text-white">Predictive Analytics &amp; Forecasting</h1>
        <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
          Safeguarded regression, classification, and time-series forecasting with holdout evaluation metrics and actual-vs-predicted diagnostics.
        </p>
      </div>

      {/* Automatic Suitability Summary */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Brain className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-white">
              Automatic Target &amp; Dataset Suitability Check
            </span>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 font-mono">
              Regression targets: {suitability.regressionCandidates.length}
            </span>
            <span className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 font-mono">
              Classification targets: {suitability.classificationCandidates.length}
            </span>
            <span className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 font-mono">
              Forecast series: {suitability.forecastingCandidates.length}
            </span>
          </div>
        </div>
        {suitability.warnings.length > 0 && (
          <div className="space-y-1">
            {suitability.warnings.map((w, i) => (
              <div key={i} className="flex items-start gap-2 text-xs text-amber-700 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Model Configuration Bar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          {(
            [
              { id: 'regression', label: 'Regression (MAE / RMSE / R²)' },
              { id: 'classification', label: 'Classification (Accuracy / F1)' },
              { id: 'forecasting', label: 'Time-Series Forecasting' },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => handleSwitchTask(t.id)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer ${
                taskType === t.id
                  ? 'bg-blue-900 dark:bg-indigo-600 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
              Target Variable
            </label>
            <select
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800"
            >
              {availableTargets.length === 0 ? (
                <option value="">No suitable target detected</option>
              ) : (
                availableTargets.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))
              )}
            </select>
          </div>

          {taskType === 'forecasting' ? (
            <>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Date / Time Column
                </label>
                <select
                  value={dateColumn}
                  onChange={(e) => setDateColumn(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800"
                >
                  {profile.datetimeColumns.length === 0 ? (
                    <option value="">No datetime column detected</option>
                  ) : (
                    profile.datetimeColumns.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))
                  )}
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  Forecast Horizon (Periods)
                </label>
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={forecastHorizon}
                  onChange={(e) => setForecastHorizon(Math.max(1, Math.min(12, Number(e.target.value) || 3)))}
                  className="w-full px-3 py-2 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800"
                />
              </div>
            </>
          ) : (
            <div className="md:col-span-2">
              <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Predictor Features ({selectedFeatures.length} selected)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {candidateFeatures.map((feat) => {
                  const active = selectedFeatures.includes(feat);
                  return (
                    <button
                      key={feat}
                      type="button"
                      onClick={() =>
                        setSelectedFeatures((prev) =>
                          prev.includes(feat) ? prev.filter((f) => f !== feat) : [...prev, feat]
                        )
                      }
                      className={`px-2.5 py-1 rounded text-xs font-mono border cursor-pointer ${
                        active
                          ? 'bg-indigo-50 dark:bg-indigo-950/60 border-indigo-300 dark:border-indigo-700 text-indigo-800 dark:text-indigo-200'
                          : 'bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-500'
                      }`}
                    >
                      {feat}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handleTrain}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-blue-900 dark:bg-indigo-600 text-white text-sm font-medium hover:bg-blue-950 cursor-pointer"
          >
            <TrendingUp className="h-4 w-4" />
            <span>Train &amp; Evaluate Model</span>
          </button>
          {result?.canTrain && (
            <button
              type="button"
              onClick={() => void handleExplainModel()}
              disabled={loadingExplain}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md border border-indigo-200 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/40 text-xs font-medium text-indigo-800 dark:text-indigo-300 hover:bg-indigo-100 cursor-pointer"
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>{loadingExplain ? 'Explaining...' : 'Explain Model Results'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Refusal Guardrail Card */}
      {result && !result.canTrain && (
        <div className="rounded-md border border-amber-200 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/30 p-5 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h3 className="text-sm font-semibold text-amber-900 dark:text-amber-200">
              Model Training Prevented (Dataset Guardrail)
            </h3>
            <p className="text-xs text-amber-800 dark:text-amber-300">{result.refusalReason || result.summary}</p>
          </div>
        </div>
      )}

      {/* Trained Model Evaluation Output */}
      {result && result.canTrain && (
        <div className="space-y-5">
          {/* Metric Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {result.metrics.map((m) => (
              <div
                key={m.label}
                className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4"
              >
                <div className="text-xs text-slate-500 dark:text-slate-400">{m.label}</div>
                <div className="text-xl font-semibold font-mono num-tabular text-slate-900 dark:text-white mt-1">
                  {m.value}
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{m.description}</div>
              </div>
            ))}
          </div>

          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4 text-xs text-slate-700 dark:text-slate-300 space-y-1">
            <div className="font-semibold text-slate-900 dark:text-white">
              {result.modelName} · Train: {result.trainSamples} · Holdout Test: {result.testSamples}
            </div>
            <p>{aiExplain ?? result.summary}</p>
          </div>

          {/* Chart / Confusion Matrix + Feature Importance */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                {result.taskType === 'classification'
                  ? 'Confusion Matrix (Holdout Test Set)'
                  : result.taskType === 'forecasting'
                  ? `Historical Fit & ${forecastHorizon}-Period Forecast`
                  : `Actual vs Predicted (${result.targetColumn})`}
              </h2>

              {result.taskType === 'classification' && result.confusionMatrix ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-center border border-slate-200 dark:border-slate-700">
                    <thead className="bg-slate-50 dark:bg-slate-800/70">
                      <tr>
                        <th className="px-3 py-2 text-left border-b border-r border-slate-200 dark:border-slate-700">
                          Actual \ Predicted
                        </th>
                        {result.confusionMatrix.labels.map((lbl) => (
                          <th key={lbl} className="px-3 py-2 border-b border-slate-200 dark:border-slate-700 font-mono">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {result.confusionMatrix.labels.map((rowLbl, ri) => (
                        <tr key={rowLbl}>
                          <td className="px-3 py-2 text-left font-mono font-semibold border-r border-slate-200 dark:border-slate-700 bg-slate-50/50 dark:bg-slate-800/40">
                            {rowLbl}
                          </td>
                          {result.confusionMatrix!.matrix[ri].map((cnt, ci) => (
                            <td
                              key={ci}
                              className={`px-3 py-2 font-mono num-tabular ${
                                ri === ci
                                  ? 'bg-emerald-50 dark:bg-emerald-950/40 font-semibold text-emerald-800 dark:text-emerald-300'
                                  : cnt > 0
                                  ? 'bg-red-50/60 dark:bg-red-950/30 text-red-700 dark:text-red-300'
                                  : 'text-slate-400'
                              }`}
                            >
                              {cnt}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <ActualVsPredictedChart
                  points={result.actualVsPredicted}
                  mode={result.taskType === 'forecasting' ? 'forecasting' : 'regression'}
                  targetLabel={result.targetColumn}
                />
              )}
            </div>

            <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Feature Importance</h2>
              <div className="space-y-2.5">
                {result.featureImportance.slice(0, 8).map((fi) => (
                  <div key={fi.feature} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-700 dark:text-slate-300 truncate pr-2">{fi.feature}</span>
                      <span className="font-mono num-tabular text-slate-600 dark:text-slate-400">
                        {fi.importance.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                      <div
                        className="h-full rounded bg-indigo-600 dark:bg-indigo-500"
                        style={{ width: `${Math.max(4, Math.min(100, fi.importance))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Actual vs Predicted Sample Table */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Actual vs. Predicted Comparison Table
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                  <tr>
                    <th className="px-4 py-2">Observation / Period</th>
                    <th className="px-4 py-2 text-right">Actual</th>
                    <th className="px-4 py-2 text-right">Predicted</th>
                    <th className="px-4 py-2 text-right">
                      {result.taskType === 'forecasting' ? '95% Confidence Range' : 'Residual / Match'}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {result.actualVsPredicted.slice(-15).map((pt) => (
                    <tr key={`${pt.index}-${pt.label}`}>
                      <td className="px-4 py-2 font-mono">
                        {pt.label}
                        {pt.isForecast && (
                          <span className="ml-2 px-1.5 py-0.5 text-[10px] rounded bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300">
                            Forecast
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2 text-right font-mono num-tabular">
                        {pt.actual === null ? '—' : typeof pt.actual === 'number' ? pt.actual.toLocaleString() : pt.actual}
                      </td>
                      <td className="px-4 py-2 text-right font-mono num-tabular font-semibold">
                        {typeof pt.predicted === 'number' ? pt.predicted.toLocaleString() : pt.predicted}
                      </td>
                      <td className="px-4 py-2 text-right font-mono num-tabular text-slate-600 dark:text-slate-400">
                        {result.taskType === 'forecasting'
                          ? pt.lowerBound !== undefined && pt.upperBound !== undefined
                            ? `${pt.lowerBound.toLocaleString()} – ${pt.upperBound.toLocaleString()}`
                            : 'Historical'
                          : result.taskType === 'classification'
                          ? pt.actual === pt.predicted
                            ? 'Correct'
                            : 'Mismatch'
                          : pt.residual !== undefined
                          ? pt.residual.toLocaleString()
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Enhancement 5: Intelligent Visualization Recommendations Panel
// ---------------------------------------------------------------------------

interface VisualizationRecommendationsPanelProps {
  profile: DatasetProfile;
  rows: Record<string, string>[];
  analysis: AnalysisResult;
  activeChart: string;
  onSelectChart: (chart: ChartChoice) => void;
}

export const VisualizationRecommendationsPanel: React.FC<VisualizationRecommendationsPanelProps> = ({
  profile,
  rows,
  analysis,
  activeChart,
  onSelectChart,
}) => {
  const recommendations: VisualizationRecommendation[] = useMemo(
    () => recommendVisualizations(profile, rows, analysis),
    [profile, rows, analysis]
  );

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-3">
      <div className="flex items-center gap-2">
        <BarChart3 className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
          Intelligent Chart Recommendations &amp; Suitability Rationale
        </h2>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {recommendations.map((rec) => {
          const selected = activeChart === rec.chartType;
          return (
            <button
              key={`${rec.chartType}-${rec.xColumn}-${rec.yColumn}`}
              type="button"
              onClick={() => onSelectChart(rec.chartType)}
              className={`text-left rounded-md border p-3.5 space-y-2 transition-colors cursor-pointer ${
                selected
                  ? 'border-indigo-500 bg-indigo-50/40 dark:bg-indigo-950/30'
                  : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-900 dark:text-white">{rec.title}</span>
                <span className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 font-mono text-[10px] text-slate-700 dark:text-slate-300">
                  {rec.chartType} · {rec.suitabilityScore}%
                </span>
              </div>
              <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-relaxed">{rec.rationale}</p>
              {rec.avoidanceWarnings.length > 0 && (
                <div className="text-[11px] text-amber-700 dark:text-amber-400 flex items-start gap-1.5 pt-1 border-t border-slate-100 dark:border-slate-800">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                  <span>{rec.avoidanceWarnings[0]}</span>
                </div>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Enhancement 6: Stronger AI Answer Validation Panel
// ---------------------------------------------------------------------------

interface AiAnswerValidationPanelProps {
  headers: string[];
  rows: Record<string, string>[];
  profile: DatasetProfile;
  analysis: AnalysisResult;
  initialText?: string;
}

export const AiAnswerValidationPanel: React.FC<AiAnswerValidationPanelProps> = ({
  headers,
  rows,
  profile,
  analysis,
  initialText = '',
}) => {
  const sampleValidPrompt = useMemo(() => {
    const col = profile.numericalColumns[0] ?? 'value';
    const cp = profile.columns.find((c) => c.name === col);
    const meanStr = cp?.mean !== undefined ? cp.mean.toFixed(2) : '0';
    return `The average ${col} across ${profile.rowCount} rows is ${meanStr}. Management should prioritize top-performing segments next quarter.`;
  }, [profile]);

  const [answerText, setAnswerText] = useState<string>(initialText || sampleValidPrompt);
  const [report, setReport] = useState<AiAnswerValidationReport | null>(() =>
    validateAiAnswer(initialText || sampleValidPrompt, headers, rows, profile, analysis)
  );

  useEffect(() => {
    if (initialText) {
      setAnswerText(initialText);
      setReport(validateAiAnswer(initialText, headers, rows, profile, analysis));
    }
  }, [initialText, headers, rows, profile, analysis]);

  const handleValidate = () => {
    if (!answerText.trim()) return;
    setReport(validateAiAnswer(answerText, headers, rows, profile, analysis));
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              AI Answer Fact-Checker &amp; Fabrication Detector
            </h2>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
            Verify any AI-generated narrative against deterministic dataset calculations, validate schema columns, and separate verified facts from AI interpretations.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            const fabricated = `Total ${profile.numericalColumns[0] ?? 'revenue'} is 99999999 and nonexistent_margin rose 45%. This indicates strong expansion.`;
            setAnswerText(fabricated);
            setReport(validateAiAnswer(fabricated, headers, rows, profile, analysis));
          }}
          className="text-xs font-medium text-indigo-700 dark:text-indigo-400 hover:underline cursor-pointer self-start"
        >
          Test fabricated claim example
        </button>
      </div>

      <div className="space-y-2">
        <textarea
          rows={3}
          value={answerText}
          onChange={(e) => setAnswerText(e.target.value)}
          placeholder="Paste an AI-generated summary or insight to validate against actual dataset values..."
          className="w-full px-3 py-2 text-xs border border-slate-300 dark:border-slate-700 rounded-md bg-white dark:bg-slate-800 text-slate-900 dark:text-slate-100"
        />
        <button
          type="button"
          onClick={handleValidate}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-blue-900 dark:bg-indigo-600 text-white text-xs font-medium hover:bg-blue-950 cursor-pointer"
        >
          <ShieldCheck className="h-3.5 w-3.5" />
          <span>Validate AI Answer Against Dataset</span>
        </button>
      </div>

      {report && (
        <div className="space-y-4 pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded border text-xs font-semibold ${statusBadgeStyle(report.overallStatus)}`}
            >
              Verdict: {report.overallStatus}
            </span>
            <span className="text-xs text-slate-600 dark:text-slate-400 font-mono">
              Verified: {report.verifiedCount} · Warnings: {report.warningCount} · Unsupported: {report.unsupportedCount}
            </span>
          </div>

          {report.referencedColumns.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-slate-500">Referenced columns:</span>
              {report.referencedColumns.map((rc) => (
                <span
                  key={rc.column}
                  className={`px-2 py-0.5 rounded border font-mono text-[11px] ${
                    rc.exists
                      ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800'
                      : 'bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300 border-red-200 dark:border-red-800'
                  }`}
                >
                  {rc.column} {rc.exists ? '✓' : '✗ missing'}
                </span>
              ))}
            </div>
          )}

          {report.dataQualityFlags.length > 0 && (
            <div className="rounded border border-amber-200 dark:border-amber-800 bg-amber-50/60 dark:bg-amber-950/30 p-3 space-y-1 text-xs text-amber-800 dark:text-amber-300">
              {report.dataQualityFlags.map((flag, i) => (
                <div key={i} className="flex items-start gap-2">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                  <span>{flag}</span>
                </div>
              ))}
            </div>
          )}

          {/* Explicit separation of Verified Facts, Unsupported Claims, and AI Interpretations */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="rounded border border-emerald-200 dark:border-emerald-800/70 bg-emerald-50/30 dark:bg-emerald-950/20 p-3.5 space-y-2">
              <h3 className="text-xs font-semibold text-emerald-800 dark:text-emerald-300">
                Verified Computed Facts ({report.verifiedFacts.length})
              </h3>
              {report.verifiedFacts.length > 0 ? (
                <ul className="space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
                  {report.verifiedFacts.map((f, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0 mt-0.5" />
                      <span>{f}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No verified numerical statements detected.</p>
              )}
            </div>

            <div className="rounded border border-red-200 dark:border-red-800/70 bg-red-50/30 dark:bg-red-950/20 p-3.5 space-y-2">
              <h3 className="text-xs font-semibold text-red-800 dark:text-red-300">
                Unsupported / Fabricated Claims ({report.unsupportedClaims.length})
              </h3>
              {report.unsupportedClaims.length > 0 ? (
                <ul className="space-y-1.5 text-xs text-red-700 dark:text-red-300">
                  {report.unsupportedClaims.map((u, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <AlertTriangle className="h-3.5 w-3.5 text-red-600 shrink-0 mt-0.5" />
                      <span>{u}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No unsupported or fabricated claims detected.</p>
              )}
            </div>

            <div className="rounded border border-indigo-200 dark:border-indigo-800/70 bg-indigo-50/30 dark:bg-indigo-950/20 p-3.5 space-y-2">
              <h3 className="text-xs font-semibold text-indigo-800 dark:text-indigo-300">
                AI Interpretations ({report.aiInterpretations.length})
              </h3>
              {report.aiInterpretations.length > 0 ? (
                <ul className="space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
                  {report.aiInterpretations.map((interp, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <Sparkles className="h-3.5 w-3.5 text-indigo-600 shrink-0 mt-0.5" />
                      <span>{interp}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No qualitative AI commentary detected.</p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
