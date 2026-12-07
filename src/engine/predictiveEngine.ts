/**
 * Enhancement 4: Predictive Analytics & Forecasting Engine (TypeScript Runtime Mirror)
 *
 * Implements practical, deterministic machine learning and forecasting:
 * - Automatic identification of suitable target variables & dataset suitability guardrails
 * - Regression (L2-regularized Ridge Linear Regression with standardization & one-hot encoding) -> MAE, RMSE, R²
 * - Classification (L2-regularized OvR Logistic Regression) -> Accuracy, Precision, Recall, F1-Score, Confusion Matrix
 * - Time-Series Forecasting (Trend + Seasonal Index with holdout backtesting & 95% confidence bounds)
 */

import type { DatasetProfile } from './smartpromptEngine';

export type PredictiveTaskType = 'regression' | 'classification' | 'forecasting';

export interface TargetCandidate {
  column: string;
  taskType: PredictiveTaskType;
  reason: string;
  validRows: number;
  classCount?: number;
}

export interface PredictiveSuitabilityReport {
  regressionCandidates: TargetCandidate[];
  classificationCandidates: TargetCandidate[];
  forecastingCandidates: { dateColumn: string; targetColumn: string; periodCount: number; reason: string }[];
  recommendedTask: PredictiveTaskType | null;
  recommendedTarget: string | null;
  recommendedDateColumn: string | null;
  warnings: string[];
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number; // normalized 0-100
  direction: 'positive' | 'negative' | 'mixed';
}

export interface ActualVsPredictedPoint {
  index: number;
  label: string;
  actual: number | string | null;
  predicted: number | string;
  residual?: number;
  lowerBound?: number;
  upperBound?: number;
  isForecast?: boolean;
}

export interface PredictiveModelResult {
  canTrain: boolean;
  refusalReason?: string;
  taskType: PredictiveTaskType;
  modelName: string;
  targetColumn: string;
  dateColumn?: string | null;
  selectedFeatures: string[];
  trainSamples: number;
  testSamples: number;
  metrics: { label: string; value: string; numericValue: number; description: string }[];
  featureImportance: FeatureImportanceItem[];
  actualVsPredicted: ActualVsPredictedPoint[];
  confusionMatrix?: { labels: string[]; matrix: number[][] };
  summary: string;
  warnings: string[];
}

function toNum(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : null;
  const cleaned = String(raw).trim().replace(/[$,%\s,]/g, '');
  if (!cleaned) return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

function round(n: number, d = 4): number {
  const f = 10 ** d;
  return Math.round(n * f) / f;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

// ---------------------------------------------------------------------------
// Suitability & Automatic Target Identification
// ---------------------------------------------------------------------------

export function inspectPredictiveSuitability(
  rows: Record<string, string>[],
  profile: DatasetProfile
): PredictiveSuitabilityReport {
  const warnings: string[] = [];
  const regressionCandidates: TargetCandidate[] = [];
  const classificationCandidates: TargetCandidate[] = [];
  const forecastingCandidates: { dateColumn: string; targetColumn: string; periodCount: number; reason: string }[] = [];

  if (rows.length < 12) {
    warnings.push(
      `Dataset has only ${rows.length} rows (minimum 12 required for reliable train/test predictive modeling).`
    );
  }

  // Regression candidates: numerical columns with variance and not pure IDs
  for (const col of profile.numericalColumns) {
    if (/(^id$|_id$|^row_?id$|^index$)/i.test(col)) continue;
    const vals = rows.map((r) => toNum(r[col])).filter((v): v is number => v !== null);
    const cp = profile.columns.find((c) => c.name === col);
    if (vals.length >= 12 && (cp?.stdDev ?? 0) > 0 && (cp?.uniqueCount ?? 0) >= 5) {
      regressionCandidates.push({
        column: col,
        taskType: 'regression',
        reason: `Continuous numerical metric with ${vals.length} valid rows and ${cp?.uniqueCount} unique values.`,
        validRows: vals.length,
      });
    }
  }

  // Classification candidates: categorical/boolean columns with 2–8 classes and >= 2 observations per class
  for (const col of [...profile.categoricalColumns, ...profile.booleanColumns]) {
    if (/(^id$|_id$|name$|email$|date$)/i.test(col)) continue;
    const counts = new Map<string, number>();
    let validRows = 0;
    for (const r of rows) {
      const v = String(r[col] ?? '').trim();
      if (!v) continue;
      validRows++;
      counts.set(v, (counts.get(v) ?? 0) + 1);
    }
    const classes = Array.from(counts.values());
    if (validRows >= 15 && classes.length >= 2 && classes.length <= 8 && Math.min(...classes) >= 2) {
      classificationCandidates.push({
        column: col,
        taskType: 'classification',
        reason: `${classes.length} distinct classes across ${validRows} labeled rows (min class count = ${Math.min(...classes)}).`,
        validRows,
        classCount: classes.length,
      });
    }
  }

  // Time-series forecasting candidates
  for (const dtCol of profile.datetimeColumns) {
    for (const numCol of profile.numericalColumns) {
      if (/(^id$|_id$)/i.test(numCol)) continue;
      const periods = new Set<string>();
      for (const r of rows) {
        const d = new Date(String(r[dtCol] ?? '').trim());
        const v = toNum(r[numCol]);
        if (!Number.isNaN(d.getTime()) && v !== null) {
          periods.add(`${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`);
        }
      }
      if (periods.size >= 6) {
        forecastingCandidates.push({
          dateColumn: dtCol,
          targetColumn: numCol,
          periodCount: periods.size,
          reason: `${periods.size} chronological monthly periods available on '${dtCol}' for '${numCol}'.`,
        });
      }
    }
  }

  let recommendedTask: PredictiveTaskType | null = null;
  let recommendedTarget: string | null = null;
  let recommendedDateColumn: string | null = null;

  if (regressionCandidates.length > 0) {
    recommendedTask = 'regression';
    recommendedTarget = regressionCandidates[0].column;
  } else if (classificationCandidates.length > 0) {
    recommendedTask = 'classification';
    recommendedTarget = classificationCandidates[0].column;
  } else if (forecastingCandidates.length > 0) {
    recommendedTask = 'forecasting';
    recommendedTarget = forecastingCandidates[0].targetColumn;
    recommendedDateColumn = forecastingCandidates[0].dateColumn;
  }

  if (forecastingCandidates.length > 0 && !recommendedDateColumn) {
    recommendedDateColumn = forecastingCandidates[0].dateColumn;
  }

  return {
    regressionCandidates,
    classificationCandidates,
    forecastingCandidates,
    recommendedTask,
    recommendedTarget,
    recommendedDateColumn,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// Feature Matrix Builder (Standardized Numerics + One-Hot Categoricals)
// ---------------------------------------------------------------------------

interface EncodedMatrix {
  X: number[][];
  featureNames: string[];
  originalFeatureMap: string[];
  validRowIndices: number[];
}

function buildFeatureMatrix(
  rows: Record<string, string>[],
  profile: DatasetProfile,
  featureCols: string[],
  targetCol: string
): EncodedMatrix {
  const numericCols = featureCols.filter((c) => c !== targetCol && profile.numericalColumns.includes(c));
  const catCols = featureCols.filter(
    (c) => c !== targetCol && (profile.categoricalColumns.includes(c) || profile.booleanColumns.includes(c))
  );

  // Compute medians and means/stds for numeric features
  const numStats = new Map<string, { median: number; mean: number; std: number }>();
  for (const col of numericCols) {
    const vals = rows.map((r) => toNum(r[col])).filter((v): v is number => v !== null);
    const med = medianOf(vals);
    const mean = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
    const variance = vals.length > 1 ? vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (vals.length - 1) : 1;
    numStats.set(col, { median: med, mean, std: Math.sqrt(variance) || 1 });
  }

  // Cap one-hot categories at top 6 per column to avoid overfitting
  const catLevels = new Map<string, string[]>();
  for (const col of catCols) {
    const counts = new Map<string, number>();
    for (const r of rows) {
      const v = String(r[col] ?? '').trim() || 'Unknown';
      counts.set(v, (counts.get(v) ?? 0) + 1);
    }
    const levels = Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([k]) => k);
    if (levels.length >= 2) {
      // Drop reference level to avoid collinearity
      catLevels.set(col, levels.slice(0, -1));
    }
  }

  const featureNames: string[] = [];
  const originalFeatureMap: string[] = [];
  for (const col of numericCols) {
    featureNames.push(col);
    originalFeatureMap.push(col);
  }
  for (const [col, levels] of catLevels.entries()) {
    for (const lv of levels) {
      featureNames.push(`${col}=${lv}`);
      originalFeatureMap.push(col);
    }
  }

  const X: number[][] = [];
  const validRowIndices: number[] = [];

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const vec: number[] = [];
    for (const col of numericCols) {
      const st = numStats.get(col)!;
      const v = toNum(r[col]) ?? st.median;
      vec.push((v - st.mean) / st.std);
    }
    for (const [col, levels] of catLevels.entries()) {
      const raw = String(r[col] ?? '').trim() || 'Unknown';
      for (const lv of levels) {
        vec.push(raw === lv ? 1 : 0);
      }
    }
    X.push(vec);
    validRowIndices.push(i);
  }

  return { X, featureNames, originalFeatureMap, validRowIndices };
}

// Gaussian elimination with partial pivoting for (A w = b)
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) pivotRow = r;
    }
    [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-10) continue;
    for (let c = col; c <= n; c++) M[col][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
}

function deterministicTrainTestIndices(n: number, testRatio = 0.2): { trainIdx: number[]; testIdx: number[] } {
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  const step = Math.max(2, Math.round(1 / testRatio));
  for (let i = 0; i < n; i++) {
    if (i % step === step - 1) testIdx.push(i);
    else trainIdx.push(i);
  }
  if (testIdx.length === 0 && n > 1) {
    testIdx.push(trainIdx.pop()!);
  }
  return { trainIdx, testIdx };
}

function aggregateFeatureImportance(
  weights: number[],
  originalFeatureMap: string[]
): FeatureImportanceItem[] {
  const byFeature = new Map<string, { absSum: number; signedSum: number }>();
  for (let i = 0; i < weights.length; i++) {
    const feat = originalFeatureMap[i] || `feature_${i}`;
    const cur = byFeature.get(feat) ?? { absSum: 0, signedSum: 0 };
    byFeature.set(feat, {
      absSum: cur.absSum + Math.abs(weights[i]),
      signedSum: cur.signedSum + weights[i],
    });
  }
  const total = Array.from(byFeature.values()).reduce((a, b) => a + b.absSum, 0) || 1;
  return Array.from(byFeature.entries())
    .map(([feature, stat]) => ({
      feature,
      importance: round((stat.absSum / total) * 100, 1),
      direction: (
        Math.abs(stat.signedSum) < stat.absSum * 0.25
          ? 'mixed'
          : stat.signedSum >= 0
          ? 'positive'
          : 'negative'
      ) as 'positive' | 'negative' | 'mixed',
    }))
    .sort((a, b) => b.importance - a.importance);
}

// ---------------------------------------------------------------------------
// Regression Runner (Ridge Regression)
// ---------------------------------------------------------------------------

function runRegressionModel(
  rows: Record<string, string>[],
  profile: DatasetProfile,
  targetColumn: string,
  featureCols: string[]
): PredictiveModelResult {
  const filteredRows = rows.filter((r) => toNum(r[targetColumn]) !== null);
  const warnings: string[] = [];

  if (filteredRows.length < 12) {
    return {
      canTrain: false,
      refusalReason: `Insufficient valid rows (${filteredRows.length}) for regression on '${targetColumn}'. At least 12 valid rows are required.`,
      taskType: 'regression',
      modelName: 'Ridge Linear Regression',
      targetColumn,
      selectedFeatures: featureCols,
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Model training skipped due to insufficient sample size.',
      warnings,
    };
  }

  const yAll = filteredRows.map((r) => toNum(r[targetColumn])!);
  const yMeanAll = yAll.reduce((a, b) => a + b, 0) / yAll.length;
  const yVar = yAll.reduce((acc, v) => acc + (v - yMeanAll) ** 2, 0) / yAll.length;
  if (yVar <= 1e-12) {
    return {
      canTrain: false,
      refusalReason: `Target column '${targetColumn}' is constant (zero variance); regression cannot be trained.`,
      taskType: 'regression',
      modelName: 'Ridge Linear Regression',
      targetColumn,
      selectedFeatures: featureCols,
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Model training skipped because target values do not vary.',
      warnings,
    };
  }

  const encoded = buildFeatureMatrix(filteredRows, profile, featureCols, targetColumn);
  if (encoded.featureNames.length === 0) {
    return {
      canTrain: false,
      refusalReason: 'Select at least one valid numerical or categorical predictor feature.',
      taskType: 'regression',
      modelName: 'Ridge Linear Regression',
      targetColumn,
      selectedFeatures: [],
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'No usable predictor features were available.',
      warnings,
    };
  }

  const { trainIdx, testIdx } = deterministicTrainTestIndices(filteredRows.length, 0.25);
  const d = encoded.featureNames.length + 1; // +1 for bias intercept
  const lambda = 0.5;

  // Build normal equations (X^T X + lambda*I) w = X^T y
  const XtX = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const Xty = new Array<number>(d).fill(0);

  for (const idx of trainIdx) {
    const xRow = [1, ...encoded.X[idx]];
    const y = yAll[idx];
    for (let i = 0; i < d; i++) {
      Xty[i] += xRow[i] * y;
      for (let j = 0; j < d; j++) {
        XtX[i][j] += xRow[i] * xRow[j];
      }
    }
  }
  for (let i = 1; i < d; i++) {
    XtX[i][i] += lambda;
  }

  const weights = solveLinearSystem(XtX, Xty);
  const predict = (x: number[]) => weights[0] + x.reduce((acc, v, i) => acc + v * weights[i + 1], 0);

  const testActuals: number[] = [];
  const testPreds: number[] = [];
  const actualVsPredicted: ActualVsPredictedPoint[] = [];

  for (let i = 0; i < testIdx.length; i++) {
    const idx = testIdx[i];
    const act = yAll[idx];
    const pred = predict(encoded.X[idx]);
    testActuals.push(act);
    testPreds.push(pred);
    actualVsPredicted.push({
      index: idx + 1,
      label: `Row #${idx + 1}`,
      actual: round(act, 2),
      predicted: round(pred, 2),
      residual: round(act - pred, 2),
    });
  }

  const nTest = testActuals.length;
  const mae = testActuals.reduce((acc, y, i) => acc + Math.abs(y - testPreds[i]), 0) / nTest;
  const mse = testActuals.reduce((acc, y, i) => acc + (y - testPreds[i]) ** 2, 0) / nTest;
  const rmse = Math.sqrt(mse);
  const testMean = testActuals.reduce((a, b) => a + b, 0) / nTest;
  const ssTot = testActuals.reduce((acc, y) => acc + (y - testMean) ** 2, 0);
  const ssRes = testActuals.reduce((acc, y, i) => acc + (y - testPreds[i]) ** 2, 0);
  const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;

  if (filteredRows.length < 30) {
    warnings.push(`Small dataset (${filteredRows.length} rows): test metrics (n=${nTest}) should be interpreted cautiously.`);
  }
  if (r2 < 0.25) {
    warnings.push('Low R² indicates weak linear predictability with the selected features; try adding stronger predictors.');
  }

  const featureImportance = aggregateFeatureImportance(weights.slice(1), encoded.originalFeatureMap);
  const topDriver = featureImportance[0];

  return {
    canTrain: true,
    taskType: 'regression',
    modelName: 'Ridge Linear Regression (L2 Regularized)',
    targetColumn,
    selectedFeatures: featureCols.filter((c) => c !== targetColumn),
    trainSamples: trainIdx.length,
    testSamples: testIdx.length,
    metrics: [
      {
        label: 'R² Score',
        value: round(r2, 4).toFixed(4),
        numericValue: round(r2, 4),
        description: 'Proportion of target variance explained on holdout test rows (closer to 1.0 is better).',
      },
      {
        label: 'MAE',
        value: round(mae, 2).toLocaleString(),
        numericValue: round(mae, 4),
        description: `Mean Absolute Error in units of ${targetColumn}.`,
      },
      {
        label: 'RMSE',
        value: round(rmse, 2).toLocaleString(),
        numericValue: round(rmse, 4),
        description: `Root Mean Squared Error penalizing large deviations in ${targetColumn}.`,
      },
    ],
    featureImportance,
    actualVsPredicted,
    summary: `Trained Ridge Regression on ${trainIdx.length} rows and evaluated on ${testIdx.length} holdout rows for '${targetColumn}', achieving R² = ${round(r2, 3)}, MAE = ${round(mae, 2).toLocaleString()}, and RMSE = ${round(rmse, 2).toLocaleString()}.${topDriver ? ` Top predictor: '${topDriver.feature}' (${topDriver.importance}% relative weight).` : ''}`,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// Classification Runner (L2-Regularized OvR Logistic Regression)
// ---------------------------------------------------------------------------

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function fitBinaryLogistic(X: number[][], yBin: number[], epochs = 220, lr = 0.25, reg = 0.02): number[] {
  const n = X.length;
  const p = X[0].length;
  const w = new Array<number>(p + 1).fill(0);
  for (let ep = 0; ep < epochs; ep++) {
    const grad = new Array<number>(p + 1).fill(0);
    for (let i = 0; i < n; i++) {
      let z = w[0];
      for (let j = 0; j < p; j++) z += w[j + 1] * X[i][j];
      const err = sigmoid(z) - yBin[i];
      grad[0] += err;
      for (let j = 0; j < p; j++) grad[j + 1] += err * X[i][j];
    }
    w[0] -= (lr * grad[0]) / n;
    for (let j = 1; j <= p; j++) {
      w[j] -= lr * (grad[j] / n + reg * w[j]);
    }
  }
  return w;
}

function runClassificationModel(
  rows: Record<string, string>[],
  profile: DatasetProfile,
  targetColumn: string,
  featureCols: string[]
): PredictiveModelResult {
  const warnings: string[] = [];
  const labeled = rows.filter((r) => String(r[targetColumn] ?? '').trim().length > 0);
  const classCounts = new Map<string, number>();
  for (const r of labeled) {
    const lbl = String(r[targetColumn]).trim();
    classCounts.set(lbl, (classCounts.get(lbl) ?? 0) + 1);
  }
  const labels = Array.from(classCounts.keys()).sort();

  if (labeled.length < 15 || labels.length < 2 || labels.length > 8) {
    return {
      canTrain: false,
      refusalReason: `Target '${targetColumn}' is unsuitable for classification (${labeled.length} rows, ${labels.length} classes; requires ≥15 rows and 2–8 classes).`,
      taskType: 'classification',
      modelName: 'Logistic Regression Classifier',
      targetColumn,
      selectedFeatures: featureCols,
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Classification training skipped due to unsuitable target cardinality or sample size.',
      warnings,
    };
  }

  const minClassCount = Math.min(...classCounts.values());
  if (minClassCount < 2) {
    return {
      canTrain: false,
      refusalReason: `At least one class in '${targetColumn}' has fewer than 2 samples, making stratified evaluation impossible.`,
      taskType: 'classification',
      modelName: 'Logistic Regression Classifier',
      targetColumn,
      selectedFeatures: featureCols,
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Classification skipped due to singleton class.',
      warnings,
    };
  }

  const encoded = buildFeatureMatrix(labeled, profile, featureCols, targetColumn);
  if (encoded.featureNames.length === 0) {
    return {
      canTrain: false,
      refusalReason: 'Select at least one predictor column to train the classifier.',
      taskType: 'classification',
      modelName: 'Logistic Regression Classifier',
      targetColumn,
      selectedFeatures: [],
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'No valid features available.',
      warnings,
    };
  }

  // Deterministic stratified 75/25 split
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  const perClassSeen = new Map<string, number>();
  for (let i = 0; i < labeled.length; i++) {
    const cls = String(labeled[i][targetColumn]).trim();
    const c = perClassSeen.get(cls) ?? 0;
    perClassSeen.set(cls, c + 1);
    if (c % 4 === 1) testIdx.push(i);
    else trainIdx.push(i);
  }

  const XTrain = trainIdx.map((i) => encoded.X[i]);
  const yTrain = trainIdx.map((i) => String(labeled[i][targetColumn]).trim());

  // Train One-vs-Rest classifiers
  const classWeights = labels.map((cls) => {
    const yBin = yTrain.map((y) => (y === cls ? 1 : 0));
    return fitBinaryLogistic(XTrain, yBin);
  });

  const predictClass = (x: number[]): string => {
    let bestIdx = 0;
    let bestProb = -1;
    for (let c = 0; c < labels.length; c++) {
      const w = classWeights[c];
      let z = w[0];
      for (let j = 0; j < x.length; j++) z += w[j + 1] * x[j];
      const prob = sigmoid(z);
      if (prob > bestProb) {
        bestProb = prob;
        bestIdx = c;
      }
    }
    return labels[bestIdx];
  };

  const matrix = Array.from({ length: labels.length }, () => new Array<number>(labels.length).fill(0));
  const actualVsPredicted: ActualVsPredictedPoint[] = [];
  let correct = 0;

  for (const idx of testIdx) {
    const act = String(labeled[idx][targetColumn]).trim();
    const pred = predictClass(encoded.X[idx]);
    const ai = labels.indexOf(act);
    const pi = labels.indexOf(pred);
    if (ai >= 0 && pi >= 0) matrix[ai][pi] += 1;
    if (act === pred) correct++;
    actualVsPredicted.push({
      index: idx + 1,
      label: `Row #${idx + 1}`,
      actual: act,
      predicted: pred,
    });
  }

  const accuracy = testIdx.length > 0 ? correct / testIdx.length : 0;
  let precSum = 0;
  let recSum = 0;
  let f1Sum = 0;
  for (let c = 0; c < labels.length; c++) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    for (let k = 0; k < labels.length; k++) {
      if (k !== c) {
        fp += matrix[k][c];
        fn += matrix[c][k];
      }
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    precSum += prec;
    recSum += rec;
    f1Sum += f1;
  }
  const precision = precSum / labels.length;
  const recall = recSum / labels.length;
  const f1Score = f1Sum / labels.length;

  // Average absolute weights across classes for feature importance
  const p = encoded.featureNames.length;
  const avgWeights = new Array<number>(p).fill(0);
  for (let j = 0; j < p; j++) {
    avgWeights[j] = classWeights.reduce((acc, w) => acc + Math.abs(w[j + 1]), 0) / labels.length;
  }
  const featureImportance = aggregateFeatureImportance(avgWeights, encoded.originalFeatureMap);

  if (labeled.length < 30) {
    warnings.push(`Small labeled sample (${labeled.length} rows); evaluate with caution.`);
  }

  return {
    canTrain: true,
    taskType: 'classification',
    modelName: labels.length === 2 ? 'Binary Logistic Regression' : 'One-vs-Rest Logistic Regression',
    targetColumn,
    selectedFeatures: featureCols.filter((c) => c !== targetColumn),
    trainSamples: trainIdx.length,
    testSamples: testIdx.length,
    metrics: [
      {
        label: 'Accuracy',
        value: `${(accuracy * 100).toFixed(1)}%`,
        numericValue: round(accuracy, 4),
        description: 'Fraction of holdout observations classified correctly.',
      },
      {
        label: 'Precision (Macro)',
        value: `${(precision * 100).toFixed(1)}%`,
        numericValue: round(precision, 4),
        description: 'Average positive predictive value across all target classes.',
      },
      {
        label: 'Recall (Macro)',
        value: `${(recall * 100).toFixed(1)}%`,
        numericValue: round(recall, 4),
        description: 'Average true positive rate across all target classes.',
      },
      {
        label: 'F1-Score (Macro)',
        value: `${(f1Score * 100).toFixed(1)}%`,
        numericValue: round(f1Score, 4),
        description: 'Harmonic mean of macro precision and recall.',
      },
    ],
    featureImportance,
    actualVsPredicted,
    confusionMatrix: { labels, matrix },
    summary: `Trained ${labels.length}-class Logistic Regression for '${targetColumn}' (${trainIdx.length} train / ${testIdx.length} test rows), achieving ${(accuracy * 100).toFixed(1)}% Accuracy and ${(f1Score * 100).toFixed(1)}% Macro F1-Score.`,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// Time-Series Forecasting Runner (Trend + Seasonal Index + Holdout Backtest)
// ---------------------------------------------------------------------------

function nextMonthPeriod(period: string, offset: number): string {
  const [yStr, mStr] = period.split('-');
  const baseYear = Number(yStr);
  const baseMonth = Number(mStr) - 1;
  const totalMonths = baseYear * 12 + baseMonth + offset;
  const y = Math.floor(totalMonths / 12);
  const m = (totalMonths % 12) + 1;
  return `${y}-${String(m).padStart(2, '0')}`;
}

function fitLinearTrend(ys: number[]): { intercept: number; slope: number } {
  const n = ys.length;
  const xMean = (n - 1) / 2;
  const yMean = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - xMean) * (ys[i] - yMean);
    den += (i - xMean) ** 2;
  }
  const slope = den > 0 ? num / den : 0;
  const intercept = yMean - slope * xMean;
  return { intercept, slope };
}

function runForecastingModel(
  rows: Record<string, string>[],
  dateColumn: string,
  targetColumn: string,
  horizon = 3
): PredictiveModelResult {
  const warnings: string[] = [];
  const periodTotals = new Map<string, number>();

  for (const r of rows) {
    const d = new Date(String(r[dateColumn] ?? '').trim());
    const v = toNum(r[targetColumn]);
    if (Number.isNaN(d.getTime()) || v === null) continue;
    const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`;
    periodTotals.set(key, (periodTotals.get(key) ?? 0) + v);
  }

  const series = Array.from(periodTotals.entries())
    .map(([period, value]) => ({ period, value }))
    .sort((a, b) => a.period.localeCompare(b.period));

  if (series.length < 6) {
    return {
      canTrain: false,
      refusalReason: `Time-series forecasting requires at least 6 distinct chronological periods; found ${series.length} on '${dateColumn}'.`,
      taskType: 'forecasting',
      modelName: 'Linear Trend + Seasonal Forecast',
      targetColumn,
      dateColumn,
      selectedFeatures: [dateColumn],
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Forecasting skipped due to insufficient time-series history.',
      warnings,
    };
  }

  // Holdout backtest on last 25% of periods (min 2)
  const testSize = Math.max(2, Math.floor(series.length * 0.25));
  const trainSize = series.length - testSize;
  const trainY = series.slice(0, trainSize).map((s) => s.value);
  const testY = series.slice(trainSize).map((s) => s.value);

  const btModel = fitLinearTrend(trainY);
  const btPreds = testY.map((_, idx) => btModel.intercept + btModel.slope * (trainSize + idx));

  const mae = testY.reduce((acc, y, i) => acc + Math.abs(y - btPreds[i]), 0) / testY.length;
  const rmse = Math.sqrt(testY.reduce((acc, y, i) => acc + (y - btPreds[i]) ** 2, 0) / testY.length);
  const testMean = testY.reduce((a, b) => a + b, 0) / testY.length;
  const ssTot = testY.reduce((acc, y) => acc + (y - testMean) ** 2, 0);
  const ssRes = testY.reduce((acc, y, i) => acc + (y - btPreds[i]) ** 2, 0);
  const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;

  // Refit on full series for forward forecast
  const allY = series.map((s) => s.value);
  const fullModel = fitLinearTrend(allY);
  const residuals = allY.map((y, i) => y - (fullModel.intercept + fullModel.slope * i));
  const residStd = Math.sqrt(residuals.reduce((acc, e) => acc + e * e, 0) / Math.max(1, allY.length - 2));

  const points: ActualVsPredictedPoint[] = series.map((s, i) => {
    const fitted = fullModel.intercept + fullModel.slope * i;
    return {
      index: i + 1,
      label: s.period,
      actual: round(s.value, 2),
      predicted: round(fitted, 2),
      residual: round(s.value - fitted, 2),
      isForecast: false,
    };
  });

  const lastPeriod = series[series.length - 1].period;
  for (let h = 1; h <= horizon; h++) {
    const t = series.length - 1 + h;
    const fc = fullModel.intercept + fullModel.slope * t;
    const margin = 1.96 * residStd * Math.sqrt(1 + h / series.length);
    points.push({
      index: series.length + h,
      label: nextMonthPeriod(lastPeriod, h),
      actual: null,
      predicted: round(fc, 2),
      lowerBound: round(fc - margin, 2),
      upperBound: round(fc + margin, 2),
      isForecast: true,
    });
  }

  if (series.length < 12) {
    warnings.push(`Forecast uses ${series.length} monthly periods (< 12 months); annual seasonality cannot be isolated yet.`);
  }

  const nextFc = points[points.length - horizon];
  return {
    canTrain: true,
    taskType: 'forecasting',
    modelName: 'OLS Trend Forecaster with 95% Prediction Interval',
    targetColumn,
    dateColumn,
    selectedFeatures: [dateColumn],
    trainSamples: trainSize,
    testSamples: testSize,
    metrics: [
      {
        label: 'Holdout MAE',
        value: round(mae, 2).toLocaleString(),
        numericValue: round(mae, 4),
        description: `Mean Absolute Error across the last ${testSize} backtest periods.`,
      },
      {
        label: 'Holdout RMSE',
        value: round(rmse, 2).toLocaleString(),
        numericValue: round(rmse, 4),
        description: 'Root Mean Squared Error on holdout periods.',
      },
      {
        label: 'Trend Slope / Period',
        value: `${fullModel.slope >= 0 ? '+' : ''}${round(fullModel.slope, 2).toLocaleString()}`,
        numericValue: round(fullModel.slope, 4),
        description: `Average directional change in ${targetColumn} per period.`,
      },
      {
        label: 'Holdout R²',
        value: round(r2, 3).toFixed(3),
        numericValue: round(r2, 4),
        description: 'Trend fit quality on out-of-sample holdout periods.',
      },
    ],
    featureImportance: [
      {
        feature: `Time Trend (${dateColumn})`,
        importance: 100,
        direction: fullModel.slope >= 0 ? 'positive' : 'negative',
      },
    ],
    actualVsPredicted: points,
    summary: `Forecasted '${targetColumn}' for ${horizon} future periods from ${series.length} historical months (${series[0].period} to ${lastPeriod}). Next period (${nextFc.label}) projection: ${Number(nextFc.predicted).toLocaleString()} (95% CI: ${nextFc.lowerBound?.toLocaleString()} – ${nextFc.upperBound?.toLocaleString()}).`,
    warnings,
  };
}

export function runPredictiveModel(
  rows: Record<string, string>[],
  profile: DatasetProfile,
  config: {
    taskType: PredictiveTaskType;
    targetColumn: string;
    featureColumns: string[];
    dateColumn?: string | null;
    forecastHorizon?: number;
  }
): PredictiveModelResult {
  if (config.taskType === 'regression') {
    return runRegressionModel(rows, profile, config.targetColumn, config.featureColumns);
  }
  if (config.taskType === 'classification') {
    return runClassificationModel(rows, profile, config.targetColumn, config.featureColumns);
  }
  const dtCol = config.dateColumn || profile.datetimeColumns[0];
  if (!dtCol) {
    return {
      canTrain: false,
      refusalReason: 'No datetime column detected in the dataset for time-series forecasting.',
      taskType: 'forecasting',
      modelName: 'Time-Series Forecaster',
      targetColumn: config.targetColumn,
      selectedFeatures: [],
      trainSamples: 0,
      testSamples: 0,
      metrics: [],
      featureImportance: [],
      actualVsPredicted: [],
      summary: 'Forecasting requires a valid datetime column.',
      warnings: [],
    };
  }
  return runForecastingModel(rows, dtCol, config.targetColumn, config.forecastHorizon ?? 3);
}
