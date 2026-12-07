"""Automated analysis, anomaly detection, self-validation, and report export routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from backend.routes.dependencies import get_analytics_service
from backend.schemas.requests import (
    AdvancedStatisticsRequest,
    AnalysisRunRequest,
    AnalysisValidateRequest,
    AnomalyDetectRequest,
    BusinessInsightsRequest,
    NaturalLanguageQueryRequest,
    PredictiveModelRequest,
    PredictiveSuitabilityRequest,
    ReportExportRequest,
    ValidateAiAnswerRequest,
    VisualizationRecommendRequest,
)
from backend.schemas.responses import (
    AdvancedStatisticsResponse,
    AnalysisRunResponse,
    AnalysisValidateResponse,
    AnomalyDetectResponse,
    BusinessInsightsResponse,
    NaturalLanguageQueryResponse,
    PredictiveModelResponse,
    PredictiveSuitabilityResponse,
    ValidateAiAnswerResponse,
    VisualizationRecommendResponse,
)
from backend.services.analytics_service import AnalyticsService

router = APIRouter(tags=["Analysis, Validation & Reports"])


@router.post(
    "/api/analysis/run",
    response_model=AnalysisRunResponse,
    summary="Optimize prompt, execute deterministic analysis, validate, visualize, and save history",
)
def run_analysis_endpoint(
    payload: AnalysisRunRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalysisRunResponse:
    """Execute Modules 4, 6, 8, 9, optional 7, 10, and 11 in one backend pipeline call."""
    result = service.run_full_analysis(payload)
    return AnalysisRunResponse(**result)


@router.post(
    "/api/anomaly/detect",
    response_model=AnomalyDetectResponse,
    summary="Detect numerical anomalies using Scikit-learn Isolation Forest",
)
def detect_anomalies_endpoint(
    payload: AnomalyDetectRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnomalyDetectResponse:
    """Run Module 7 Isolation Forest anomaly detection and Module 9 scatter plot generation."""
    result = service.run_anomaly_detection(payload)
    return AnomalyDetectResponse(**result)


@router.post(
    "/api/analysis/validate",
    response_model=AnalysisValidateResponse,
    summary="Cross-validate analytical results or claims against raw dataset calculations",
)
def validate_analysis_endpoint(
    payload: AnalysisValidateRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalysisValidateResponse:
    """Run Module 8 evidence-based self-validation on results or explicit claims."""
    result = service.validate_results_or_claims(payload)
    return AnalysisValidateResponse(**result)


@router.post(
    "/api/report/export",
    summary="Generate downloadable CSV or PDF analytical report",
)
def export_report_endpoint(
    payload: ReportExportRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> Response:
    """Build and stream Module 11 CSV or ReportLab PDF report bytes."""
    content, media_type, filename = service.export_report(payload)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post(
    "/api/analysis/nl-query",
    response_model=NaturalLanguageQueryResponse,
    summary="Execute natural-language analytical query with follow-up context",
)
def nl_query_endpoint(
    payload: NaturalLanguageQueryRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> NaturalLanguageQueryResponse:
    return NaturalLanguageQueryResponse(**service.run_nl_query(payload))


@router.post(
    "/api/analysis/insights",
    response_model=BusinessInsightsResponse,
    summary="Generate evidence-grounded business insights and actionable recommendations",
)
def business_insights_endpoint(
    payload: BusinessInsightsRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> BusinessInsightsResponse:
    return BusinessInsightsResponse(**service.run_business_insights(payload))


@router.post(
    "/api/analysis/statistics",
    response_model=AdvancedStatisticsResponse,
    summary="Run descriptive statistics, correlations, group comparisons, and hypothesis tests",
)
def advanced_statistics_endpoint(
    payload: AdvancedStatisticsRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> AdvancedStatisticsResponse:
    return AdvancedStatisticsResponse(**service.run_statistics(payload))


@router.post(
    "/api/ml/suitability",
    response_model=PredictiveSuitabilityResponse,
    summary="Inspect dataset suitability for regression, classification, and forecasting",
)
def ml_suitability_endpoint(
    payload: PredictiveSuitabilityRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> PredictiveSuitabilityResponse:
    return PredictiveSuitabilityResponse(**service.check_ml_suitability(payload))


@router.post(
    "/api/ml/predict",
    response_model=PredictiveModelResponse,
    summary="Train and evaluate Scikit-learn regression, classification, or forecasting model",
)
def ml_predict_endpoint(
    payload: PredictiveModelRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> PredictiveModelResponse:
    return PredictiveModelResponse(**service.run_predictive_model(payload))


@router.post(
    "/api/visualization/recommend",
    response_model=VisualizationRecommendResponse,
    summary="Recommend suitable Plotly visualizations with rationale and anti-misleading guidance",
)
def visualization_recommend_endpoint(
    payload: VisualizationRecommendRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> VisualizationRecommendResponse:
    return VisualizationRecommendResponse(**service.recommend_dataset_visualizations(payload))


@router.post(
    "/api/analysis/validate-answer",
    response_model=ValidateAiAnswerResponse,
    summary="Verify AI-generated narrative answers against actual dataset computations",
)
def validate_ai_answer_endpoint(
    payload: ValidateAiAnswerRequest,
    service: AnalyticsService = Depends(get_analytics_service),
) -> ValidateAiAnswerResponse:
    return ValidateAiAnswerResponse(**service.validate_ai_text_answer(payload))

