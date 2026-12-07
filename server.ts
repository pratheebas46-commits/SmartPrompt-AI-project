import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = 'gemini-4-hydrogen';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function sanitizeString(value: unknown, maxLen = 1500): string {
  if (typeof value !== 'string') return '';
  return value.trim().slice(0, maxLen);
}

function sanitizeStringArray(value: unknown, maxItems = 40, maxLen = 120): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
    .slice(0, maxItems)
    .map((v) => v.trim().slice(0, maxLen));
}

function formatGeminiError(err: unknown): { status: number; code: string; message: string } {
  const msg = err instanceof Error ? err.message : String(err);
  if (msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED') || msg.includes('403')) {
    return {
      status: 403,
      code: 'GEMINI_AUTH_ERROR',
      message: 'Gemini API key was rejected. Check your key in Settings > Secrets.',
    };
  }
  if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
    return {
      status: 429,
      code: 'GEMINI_QUOTA_EXCEEDED',
      message: 'Gemini API quota reached. Using deterministic local analytics until quota resets.',
    };
  }
  return {
    status: 502,
    code: 'GEMINI_UPSTREAM_ERROR',
    message: `Gemini API request failed: ${msg.slice(0, 240)}`,
  };
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  // Health & AI availability status (never exposes key value)
  app.get('/api/ai/status', (_req: Request, res: Response) => {
    const configured = getGeminiClient() !== null;
    res.json({
      geminiConfigured: configured,
      model: configured ? MODEL_NAME : null,
      mode: configured ? 'online_gemini' : 'local_deterministic',
    });
  });

  // Enhancement 1: Natural Language Query -> Safe Structured Analytical Plan
  app.post('/api/ai/nl-query-plan', async (req: Request, res: Response) => {
    const question = sanitizeString(req.body?.question, 600);
    const datasetName = sanitizeString(req.body?.datasetName || 'dataset', 120);
    const columns = sanitizeStringArray(req.body?.columns, 80, 120);
    const numericalColumns = sanitizeStringArray(req.body?.numericalColumns, 60, 120);
    const categoricalColumns = sanitizeStringArray(req.body?.categoricalColumns, 60, 120);
    const datetimeColumns = sanitizeStringArray(req.body?.datetimeColumns, 30, 120);
    const sampleCategories =
      req.body?.sampleCategories && typeof req.body.sampleCategories === 'object'
        ? req.body.sampleCategories
        : {};
    const conversationContext = Array.isArray(req.body?.conversationContext)
      ? req.body.conversationContext.slice(-5)
      : [];

    if (!question || columns.length === 0) {
      res.status(400).json({ error: 'Both question and dataset schema columns are required.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.json({
        usedGemini: false,
        reason: 'GEMINI_API_KEY not configured; falling back to local deterministic query planner.',
      });
      return;
    }

    try {
      const schemaSummary = {
        datasetName,
        allColumns: columns,
        numericalColumns,
        categoricalColumns,
        datetimeColumns,
        sampleCategories,
      };

      const prompt = [
        'Convert the user analytical question into a safe structured query plan.',
        'STRICT RULES:',
        '1. ONLY reference column names that exist verbatim in allColumns.',
        '2. Never invent column names, SQL, or Python code.',
        '3. If the question is a follow-up (e.g., "what about average?", "filter to North", "show bottom 3"), inherit missing fields from conversationContext.',
        '4. Allowed intents: ranking, comparison, trend_analysis, aggregation, correlation, distribution_analysis, anomaly_analysis, filtering, missing_value_analysis, dataset_summary.',
        '5. Allowed aggregations: sum, mean, median, count, min, max.',
        '',
        `Schema: ${JSON.stringify(schemaSummary)}`,
        `Previous conversation turns: ${JSON.stringify(conversationContext)}`,
        `User question: ${question}`,
      ].join('\n');

      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
        config: {
          systemInstruction:
            'You are a schema-grounded analytical query planner. Return strictly valid JSON matching the schema. Never invent columns or numbers.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              intent: { type: Type.STRING },
              metricColumn: { type: Type.STRING },
              secondaryMetricColumn: { type: Type.STRING },
              groupByColumn: { type: Type.STRING },
              timeColumn: { type: Type.STRING },
              aggregation: { type: Type.STRING },
              sortOrder: { type: Type.STRING },
              topN: { type: Type.INTEGER },
              filterColumn: { type: Type.STRING },
              filterValue: { type: Type.STRING },
              interpretation: { type: Type.STRING },
              recommendedChart: { type: Type.STRING },
              chartReason: { type: Type.STRING },
            },
            required: ['intent', 'aggregation', 'sortOrder', 'interpretation'],
          },
        },
      });

      const raw = (response.text ?? '{}').trim();
      const parsed = JSON.parse(raw) as Record<string, unknown>;

      // Enforce strict schema allowlist on server before returning
      const allowedCols = new Set(columns);
      const allowedIntents = new Set([
        'ranking',
        'comparison',
        'trend_analysis',
        'aggregation',
        'correlation',
        'distribution_analysis',
        'anomaly_analysis',
        'filtering',
        'missing_value_analysis',
        'dataset_summary',
      ]);
      const allowedAggs = new Set(['sum', 'mean', 'median', 'count', 'min', 'max']);

      const cleanPlan = {
        intent: allowedIntents.has(String(parsed.intent)) ? String(parsed.intent) : 'aggregation',
        metricColumn: allowedCols.has(String(parsed.metricColumn)) ? String(parsed.metricColumn) : '',
        secondaryMetricColumn: allowedCols.has(String(parsed.secondaryMetricColumn))
          ? String(parsed.secondaryMetricColumn)
          : '',
        groupByColumn: allowedCols.has(String(parsed.groupByColumn)) ? String(parsed.groupByColumn) : '',
        timeColumn: allowedCols.has(String(parsed.timeColumn)) ? String(parsed.timeColumn) : '',
        aggregation: allowedAggs.has(String(parsed.aggregation)) ? String(parsed.aggregation) : 'sum',
        sortOrder: String(parsed.sortOrder) === 'asc' ? 'asc' : 'desc',
        topN:
          typeof parsed.topN === 'number' && Number.isFinite(parsed.topN) && parsed.topN > 0
            ? Math.min(50, Math.floor(parsed.topN))
            : null,
        filterColumn: allowedCols.has(String(parsed.filterColumn)) ? String(parsed.filterColumn) : '',
        filterValue: sanitizeString(parsed.filterValue, 120),
        interpretation: sanitizeString(parsed.interpretation, 400),
        recommendedChart: sanitizeString(parsed.recommendedChart, 40),
        chartReason: sanitizeString(parsed.chartReason, 300),
      };

      res.json({
        usedGemini: true,
        model: MODEL_NAME,
        plan: cleanPlan,
      });
    } catch (err) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({
        usedGemini: false,
        error: formatted.code,
        detail: formatted.message,
      });
    }
  });

  // Enhancement 2: Grounded Business Insights & Executive Recommendations
  app.post('/api/ai/explain-insights', async (req: Request, res: Response) => {
    const datasetName = sanitizeString(req.body?.datasetName || 'dataset', 120);
    const computedFacts = req.body?.computedFacts;
    const questionContext = sanitizeString(req.body?.questionContext || '', 400);

    if (!computedFacts || typeof computedFacts !== 'object') {
      res.status(400).json({ error: 'computedFacts object is required.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.json({
        usedGemini: false,
        reason: 'GEMINI_API_KEY not configured; using deterministic local insight summaries.',
      });
      return;
    }

    try {
      const prompt = [
        `Dataset: ${datasetName}`,
        questionContext ? `Active analytical question: ${questionContext}` : '',
        'Computed statistical facts (SOURCE OF TRUTH — DO NOT INVENT OR ALTER ANY NUMBER):',
        JSON.stringify(computedFacts).slice(0, 8000),
        '',
        'Generate a concise executive narrative, 3 key business findings citing exact computed numbers, and 3 actionable recommendations grounded strictly in these computed facts.',
      ]
        .filter(Boolean)
        .join('\n');

      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
        config: {
          systemInstruction:
            'You are a senior data analyst. Explain computed statistics in clear business language. NEVER invent numbers, percentages, or columns that are not present in the provided computedFacts JSON.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              executiveSummary: { type: Type.STRING },
              keyFindings: { type: Type.ARRAY, items: { type: Type.STRING } },
              recommendations: { type: Type.ARRAY, items: { type: Type.STRING } },
              caveats: { type: Type.ARRAY, items: { type: Type.STRING } },
            },
            required: ['executiveSummary', 'keyFindings', 'recommendations'],
          },
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim()) as Record<string, unknown>;
      res.json({
        usedGemini: true,
        model: MODEL_NAME,
        narrative: {
          executiveSummary: sanitizeString(parsed.executiveSummary, 1000),
          keyFindings: sanitizeStringArray(parsed.keyFindings, 6, 350),
          recommendations: sanitizeStringArray(parsed.recommendations, 6, 350),
          caveats: sanitizeStringArray(parsed.caveats, 4, 300),
        },
      });
    } catch (err) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({
        usedGemini: false,
        error: formatted.code,
        detail: formatted.message,
      });
    }
  });

  // Enhancement 3, 4 & 5: Explain Statistical / ML / Visualization Outputs Grounded in Exact Metrics
  app.post('/api/ai/explain-result', async (req: Request, res: Response) => {
    const topic = sanitizeString(req.body?.topic || 'analysis', 60);
    const payload = req.body?.payload;

    if (!payload || typeof payload !== 'object') {
      res.status(400).json({ error: 'payload object is required.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.json({
        usedGemini: false,
        reason: 'GEMINI_API_KEY not configured; using deterministic local explanation.',
      });
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Topic: ${topic}\nComputed results JSON:\n${JSON.stringify(payload).slice(0, 7000)}\n\nExplain what these computed metrics mean in plain business and data-science language, highlight key drivers, and note limitations. Cite ONLY numbers present in the JSON.`,
        config: {
          systemInstruction:
            'You are an evidence-driven AI/ML analyst. Explain computed statistical, machine learning, or visualization results concisely and accurately without inventing numbers or claiming causation.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              explanation: { type: Type.STRING },
              takeaways: { type: Type.ARRAY, items: { type: Type.STRING } },
              nextSteps: { type: Type.ARRAY, items: { type: Type.STRING } },
            },
            required: ['explanation', 'takeaways'],
          },
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim()) as Record<string, unknown>;
      res.json({
        usedGemini: true,
        model: MODEL_NAME,
        explanation: sanitizeString(parsed.explanation, 1000),
        takeaways: sanitizeStringArray(parsed.takeaways, 6, 300),
        nextSteps: sanitizeStringArray(parsed.nextSteps, 5, 280),
      });
    } catch (err) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({
        usedGemini: false,
        error: formatted.code,
        detail: formatted.message,
      });
    }
  });

  const isProduction = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (fs.existsSync(distDir)) {
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SmartPrompt AI server listening on http://0.0.0.0:${PORT}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start SmartPrompt AI server:', err);
  process.exit(1);
});
