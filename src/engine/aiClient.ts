/**
 * Client-side bridge to server-side Gemini API endpoints (`/api/ai/*`).
 * Never imports `@google/genai` or handles API keys in the browser.
 * Only sends schema metadata and computed numerical summaries — never raw datasets.
 */

import type { DatasetProfile } from './smartpromptEngine';

export interface AiServiceStatus {
  geminiConfigured: boolean;
  model: string | null;
  mode: 'online_gemini' | 'local_deterministic';
}

export interface AiQueryPlanResponse {
  usedGemini: boolean;
  model?: string;
  reason?: string;
  error?: string;
  detail?: string;
  plan?: {
    intent: string;
    metricColumn: string;
    secondaryMetricColumn: string;
    groupByColumn: string;
    timeColumn: string;
    aggregation: 'sum' | 'mean' | 'median' | 'count' | 'min' | 'max';
    sortOrder: 'asc' | 'desc';
    topN: number | null;
    filterColumn: string;
    filterValue: string;
    interpretation: string;
    recommendedChart: string;
    chartReason: string;
  };
}

export interface AiNarrativeResponse {
  usedGemini: boolean;
  model?: string;
  reason?: string;
  error?: string;
  detail?: string;
  narrative?: {
    executiveSummary: string;
    keyFindings: string[];
    recommendations: string[];
    caveats: string[];
  };
}

export interface AiExplanationResponse {
  usedGemini: boolean;
  model?: string;
  reason?: string;
  error?: string;
  detail?: string;
  explanation?: string;
  takeaways?: string[];
  nextSteps?: string[];
}

async function postJson<T>(url: string, body: Record<string, unknown>, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const data = (await resp.json().catch(() => ({}))) as T;
    return data;
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchAiStatus(): Promise<AiServiceStatus> {
  try {
    const resp = await fetch('/api/ai/status');
    if (!resp.ok) {
      return { geminiConfigured: false, model: null, mode: 'local_deterministic' };
    }
    return (await resp.json()) as AiServiceStatus;
  } catch {
    return { geminiConfigured: false, model: null, mode: 'local_deterministic' };
  }
}

export async function requestAiQueryPlan(
  question: string,
  profile: DatasetProfile,
  conversationContext: { question: string; intent: string; metric: string; groupBy: string; filters: string }[]
): Promise<AiQueryPlanResponse> {
  const sampleCategories: Record<string, string[]> = {};
  for (const col of profile.columns) {
    if (col.semanticType === 'categorical' || col.semanticType === 'boolean') {
      sampleCategories[col.name] = col.sampleValues.slice(0, 8);
    }
  }

  try {
    return await postJson<AiQueryPlanResponse>('/api/ai/nl-query-plan', {
      question,
      datasetName: profile.datasetName,
      columns: profile.columns.map((c) => c.name),
      numericalColumns: profile.numericalColumns,
      categoricalColumns: profile.categoricalColumns,
      datetimeColumns: profile.datetimeColumns,
      sampleCategories,
      conversationContext,
    });
  } catch (err) {
    return {
      usedGemini: false,
      detail: err instanceof Error ? err.message : 'Unable to contact AI planner endpoint.',
    };
  }
}

export async function requestAiBusinessNarrative(
  datasetName: string,
  computedFacts: Record<string, unknown>,
  questionContext?: string
): Promise<AiNarrativeResponse> {
  try {
    return await postJson<AiNarrativeResponse>('/api/ai/explain-insights', {
      datasetName,
      computedFacts,
      questionContext: questionContext || '',
    });
  } catch (err) {
    return {
      usedGemini: false,
      detail: err instanceof Error ? err.message : 'Unable to contact AI insight endpoint.',
    };
  }
}

export async function requestAiResultExplanation(
  topic: string,
  payload: Record<string, unknown>
): Promise<AiExplanationResponse> {
  try {
    return await postJson<AiExplanationResponse>('/api/ai/explain-result', {
      topic,
      payload,
    });
  } catch (err) {
    return {
      usedGemini: false,
      detail: err instanceof Error ? err.message : 'Unable to contact AI explanation endpoint.',
    };
  }
}
