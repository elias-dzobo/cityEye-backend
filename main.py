from datetime import datetime
import logging
import time
from uuid import uuid4
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.ai_client import AIIntegrationError, analyze_issue_with_ai, create_text_embedding
from app.config import get_settings
from app.models import (
    ClusterResponse,
    DashboardStatsResponse,
    DepartmentIssuesResponse,
    FeedResponse,
    ReportCreatePayload,
    SubmitReportResponse,
    UpdateIssueStatusPayload,
)
from app.services import (
    average_embeddings,
    calculate_priority,
    cosine_similarity,
    haversine_distance_meters,
    max_severity,
    normalize_ai_analysis,
    normalize_cluster_row,
    normalize_report_row,
    normalize_status,
    now_utc,
)
from app.supabase_client import get_supabase_client

settings = get_settings()
supabase = get_supabase_client()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("civic-api")

app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.app_cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid4())
    start = time.perf_counter()
    client_host = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "-")
    content_type = request.headers.get("content-type", "-")

    logger.info(
        "request.start id=%s method=%s path=%s query=%s client=%s ua=%s content_type=%s",
        request_id,
        request.method,
        request.url.path,
        request.url.query,
        client_host,
        user_agent,
        content_type,
    )

    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.exception(
            "request.error id=%s method=%s path=%s duration_ms=%.2f error=%s",
            request_id,
            request.method,
            request.url.path,
            duration_ms,
            exc,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": request_id},
        )

    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "request.end id=%s method=%s path=%s status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    response.headers["x-request-id"] = request_id
    return response


@app.get("/health")
def health_check() -> dict[str, str]:
    logger.info("health_check")
    return {"status": "ok", "service": settings.app_name}


def _upload_report_image(file: UploadFile, content: bytes) -> str:
    file_ext = file.filename.split(".")[-1] if file.filename and "." in file.filename else "jpg"
    object_path = f"reports/{uuid4()}.{file_ext}"

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    supabase.storage.from_(settings.supabase_bucket).upload(
        object_path,
        content,
        file_options={"content-type": file.content_type or "application/octet-stream"},
    )
    return supabase.storage.from_(settings.supabase_bucket).get_public_url(object_path)


def _extract_storage_object_path(url: str) -> str | None:
    parsed = urlparse(url)
    marker = f"/storage/v1/object/public/{settings.supabase_bucket}/"
    index = parsed.path.find(marker)
    if index < 0:
        return None
    object_path = parsed.path[index + len(marker) :].strip("/")
    return object_path or None


def _to_accessible_image_url(image_url: str | None) -> str | None:
    if not image_url:
        return None

    object_path = _extract_storage_object_path(image_url)
    if not object_path:
        return image_url

    try:
        signed = supabase.storage.from_(settings.supabase_bucket).create_signed_url(
            object_path, 60 * 60
        )
        signed_url = signed.get("signedURL") or signed.get("signedUrl")
        return signed_url or image_url
    except Exception:
        logger.warning("failed_to_sign_image_url object_path=%s", object_path)
        return image_url


def _hydrate_cluster_image(cluster: dict) -> dict:
    image_url = cluster.get("latest_image_url")

    if not image_url:
        latest_report = (
            supabase.table("reports")
            .select("image_url")
            .eq("cluster_id", cluster["id"])
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        rows = latest_report.data or []
        if rows:
            image_url = rows[0].get("image_url")

    cluster["latest_image_url"] = _to_accessible_image_url(image_url)
    return cluster


def _find_duplicate_cluster(
    latitude: float, longitude: float, incoming_embedding: list[float]
) -> dict | None:
    result = (
        supabase.table("issue_clusters")
        .select("*")
        .neq("status", "Resolved")
        .execute()
    )

    clusters = result.data or []
    if not clusters:
        return None

    best_match = None
    best_score = -1.0
    for cluster in clusters:
        distance = haversine_distance_meters(
            latitude,
            longitude,
            float(cluster["latitude"]),
            float(cluster["longitude"]),
        )
        if distance > settings.duplicate_radius_meters:
            continue
        cluster_embedding = cluster.get("embedding")
        if not cluster_embedding:
            continue
        score = cosine_similarity(incoming_embedding, cluster_embedding)
        if score >= settings.duplicate_embedding_threshold and score > best_score:
            best_score = score
            best_match = cluster
    return best_match


def _update_cluster_with_duplicate(
    cluster: dict, analysis: dict, image_url: str | None, embedding: list[float]
) -> dict:
    report_count = int(cluster["report_count"]) + 1
    severity = max_severity(cluster["severity"], analysis["severity"])
    priority = calculate_priority(report_count, severity)
    merged_embedding = average_embeddings(cluster.get("embedding"), embedding, report_count)

    payload = {
        "report_count": report_count,
        "severity": severity,
        "priority": priority,
        "summary": analysis["summary"] or cluster.get("summary"),
        "latest_image_url": image_url or cluster.get("latest_image_url"),
        "visual_signature": analysis["visual_signature"],
        "embedding": merged_embedding,
        "updated_at": now_utc(),
    }

    updated = (
        supabase.table("issue_clusters")
        .update(payload)
        .eq("id", cluster["id"])
        .execute()
    )
    if not updated.data:
        raise HTTPException(status_code=500, detail="Failed to update duplicate issue cluster.")
    return updated.data[0]


def _create_new_cluster(
    analysis: dict, latitude: float, longitude: float, image_url: str | None, embedding: list[float]
) -> dict:
    created = (
        supabase.table("issue_clusters")
        .insert(
            {
                "issue_type": analysis["issue_type"],
                "summary": analysis["summary"],
                "severity": analysis["severity"],
                "priority": calculate_priority(1, analysis["severity"]),
                "department": analysis["department"],
                "latitude": latitude,
                "longitude": longitude,
                "status": "Open",
                "report_count": 1,
                "latest_image_url": image_url,
                "visual_signature": analysis["visual_signature"],
                "embedding": embedding,
            }
        )
        .execute()
    )
    if not created.data:
        raise HTTPException(status_code=500, detail="Failed to create issue cluster.")
    return created.data[0]


def _create_report(
    cluster_id: str,
    payload: ReportCreatePayload,
    analysis: dict,
    image_url: str | None,
    embedding: list[float],
    status: str = "Open",
) -> dict:
    created = (
        supabase.table("reports")
        .insert(
            {
                "cluster_id": cluster_id,
                "image_url": image_url,
                "description": payload.description,
                "latitude": payload.location.latitude,
                "longitude": payload.location.longitude,
                "issue_type": analysis["issue_type"],
                "severity": analysis["severity"],
                "department": analysis["department"],
                "status": status,
                "visual_signature": analysis["visual_signature"],
                "embedding": embedding,
            }
        )
        .execute()
    )
    if not created.data:
        raise HTTPException(status_code=500, detail="Failed to create report.")
    return created.data[0]


@app.post("/report", response_model=SubmitReportResponse)
def submit_report(
    payload: str = Form(default=""),
    image: UploadFile | None = File(default=None),
):
    logger.info("submit_report.start has_image=%s payload_size=%s", image is not None, len(payload or ""))
    if not payload:
        raise HTTPException(status_code=400, detail="Request form field 'payload' is required.")

    try:
        parsed = ReportCreatePayload.model_validate_json(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid payload JSON: {exc}") from exc

    image_url = parsed.image_url
    image_bytes: bytes | None = None
    image_mime_type: str | None = None
    if image is not None:
        image_bytes = image.file.read()
        image_mime_type = image.content_type
        image_url = _upload_report_image(image, image_bytes)

    try:
        analysis = analyze_issue_with_ai(
            description=parsed.description,
            image_url=image_url,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
        )
        analysis = normalize_ai_analysis(analysis)
        semantic_text = " | ".join(
            [
                analysis["issue_type"],
                analysis["summary"],
                analysis["visual_signature"],
                parsed.description or "",
            ]
        )
        embedding = create_text_embedding(semantic_text)
    except AIIntegrationError as exc:
        logger.error("submit_report.ai_error detail=%s", exc)
        raise HTTPException(status_code=502, detail=f"AI integration failed: {exc}") from exc

    duplicate_cluster = _find_duplicate_cluster(
        parsed.location.latitude, parsed.location.longitude, embedding
    )

    duplicate = duplicate_cluster is not None
    if duplicate and duplicate_cluster:
        cluster_row = _update_cluster_with_duplicate(
            duplicate_cluster, analysis, image_url, embedding
        )
    else:
        cluster_row = _create_new_cluster(
            analysis, parsed.location.latitude, parsed.location.longitude, image_url, embedding
        )

    report_row = _create_report(
        cluster_id=cluster_row["id"],
        payload=parsed,
        analysis=analysis,
        image_url=image_url,
        embedding=embedding,
        status=cluster_row["status"],
    )

    logger.info(
        "submit_report.success report_id=%s cluster_id=%s duplicate=%s",
        report_row["id"],
        cluster_row["id"],
        duplicate,
    )
    return SubmitReportResponse(
        report=normalize_report_row(report_row),
        cluster=normalize_cluster_row(_hydrate_cluster_image(cluster_row)),
        duplicate=duplicate,
    )


@app.get("/feed", response_model=FeedResponse)
def get_feed(limit: int = 50):
    rows = (
        supabase.table("issue_clusters")
        .select("*")
        .order("updated_at", desc=True)
        .limit(limit)
        .execute()
    ).data or []

    priority_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    rows.sort(
        key=lambda item: (
            priority_rank.get(item.get("priority", "medium"), 2),
            -int(item.get("report_count", 0)),
            item.get("updated_at", ""),
        )
    )
    response = FeedResponse(
        issues=[normalize_cluster_row(_hydrate_cluster_image(row)) for row in rows]
    )
    logger.info("get_feed.success limit=%s count=%s", limit, len(response.issues))
    return response


@app.get("/department/{department_name}", response_model=DepartmentIssuesResponse)
def get_department_issues(department_name: str):
    rows = (
        supabase.table("issue_clusters")
        .select("*")
        .ilike("department", department_name)
        .order("updated_at", desc=True)
        .execute()
    ).data or []
    response = DepartmentIssuesResponse(
        department=department_name,
        issues=[normalize_cluster_row(_hydrate_cluster_image(row)) for row in rows],
    )
    logger.info("get_department_issues.success department=%s count=%s", department_name, len(response.issues))
    return response


@app.get("/issues", response_model=list[ClusterResponse])
def list_issues(
    severity: str | None = None,
    status: str | None = None,
    department: str | None = None,
    limit: int = 100,
):
    query = supabase.table("issue_clusters").select("*").order("updated_at", desc=True).limit(limit)
    if severity:
        query = query.eq("severity", severity.lower())
    if status:
        query = query.eq("status", normalize_status(status))
    if department:
        query = query.ilike("department", department)

    rows = query.execute().data or []
    response = [normalize_cluster_row(_hydrate_cluster_image(row)) for row in rows]
    logger.info(
        "list_issues.success severity=%s status=%s department=%s limit=%s count=%s",
        severity,
        status,
        department,
        limit,
        len(response),
    )
    return response


@app.get("/issue/{issue_id}", response_model=ClusterResponse)
def get_issue(issue_id: str):
    result = supabase.table("issue_clusters").select("*").eq("id", issue_id).limit(1).execute()
    rows = result.data or []
    if not rows:
        raise HTTPException(status_code=404, detail="Issue not found.")
    response = normalize_cluster_row(_hydrate_cluster_image(rows[0]))
    logger.info("get_issue.success issue_id=%s", issue_id)
    return response


@app.patch("/issue/{issue_id}", response_model=ClusterResponse)
def update_issue_status(issue_id: str, payload: UpdateIssueStatusPayload):
    updated_cluster = (
        supabase.table("issue_clusters")
        .update({"status": payload.status.value, "updated_at": now_utc()})
        .eq("id", issue_id)
        .execute()
    )
    if not updated_cluster.data:
        raise HTTPException(status_code=404, detail="Issue not found.")

    supabase.table("reports").update({"status": payload.status.value}).eq("cluster_id", issue_id).execute()
    response = normalize_cluster_row(_hydrate_cluster_image(updated_cluster.data[0]))
    logger.info("update_issue_status.success issue_id=%s status=%s", issue_id, payload.status.value)
    return response


@app.get("/stats", response_model=DashboardStatsResponse)
def get_dashboard_stats():
    clusters = supabase.table("issue_clusters").select("status,severity,report_count").execute().data or []
    reports = supabase.table("reports").select("id", count="exact").limit(1).execute()

    open_issues = 0
    in_progress_issues = 0
    resolved_issues = 0
    critical_issues = 0
    hotspots = 0

    for row in clusters:
        status = row.get("status")
        severity = row.get("severity")
        report_count = int(row.get("report_count", 0))

        if status == "Open":
            open_issues += 1
        elif status == "In Progress":
            in_progress_issues += 1
        elif status == "Resolved":
            resolved_issues += 1

        if severity == "critical":
            critical_issues += 1
        if report_count >= 5:
            hotspots += 1

    response = DashboardStatsResponse(
        open_issues=open_issues,
        in_progress_issues=in_progress_issues,
        resolved_issues=resolved_issues,
        critical_issues=critical_issues,
        hotspots=hotspots,
        total_reports=reports.count or 0,
    )
    logger.info(
        "get_dashboard_stats.success open=%s in_progress=%s resolved=%s critical=%s hotspots=%s total_reports=%s",
        response.open_issues,
        response.in_progress_issues,
        response.resolved_issues,
        response.critical_issues,
        response.hotspots,
        response.total_reports,
    )
    return response


@app.get("/")
def root() -> dict[str, str]:
    response = {
        "name": settings.app_name,
        "status": "running",
        "docs": "/docs",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    logger.info("root.success")
    return response
