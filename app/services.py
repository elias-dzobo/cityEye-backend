import math
from datetime import datetime, timezone
from typing import Any

from .models import IssueStatus, Severity

SEVERITY_ORDER = {
    Severity.low.value: 0,
    Severity.medium.value: 1,
    Severity.high.value: 2,
    Severity.critical.value: 3,
}

VALID_ISSUE_TYPES = {
    "pothole",
    "water leak",
    "broken streetlight",
    "garbage overflow",
    "fallen tree",
    "road damage",
    "vandalism",
    "other",
}

VALID_DEPARTMENTS = {"Roads", "Water", "Electricity", "Sanitation", "Parks", "Public Safety"}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def haversine_distance_meters(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    radius = 6_371_000.0
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    d_lat = lat2_rad - lat1_rad
    d_lon = lon2_rad - lon1_rad

    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(d_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return radius * c


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return -1.0
    return dot / (norm_a * norm_b)


def average_embeddings(current: list[float] | None, incoming: list[float], count: int) -> list[float]:
    if not current:
        return incoming
    if len(current) != len(incoming):
        return incoming
    previous_count = max(count - 1, 1)
    return [
        ((current[i] * previous_count) + incoming[i]) / count
        for i in range(len(incoming))
    ]


def normalize_ai_analysis(analysis: dict[str, str]) -> dict[str, str]:
    issue_type = analysis.get("issue_type", "other").strip().lower()
    severity = analysis.get("severity", Severity.medium.value).strip().lower()
    department = analysis.get("department", "Public Safety").strip()
    summary = analysis.get("summary", "").strip()[:280]
    visual_signature = analysis.get("visual_signature", "").strip()[:200]

    if issue_type not in VALID_ISSUE_TYPES:
        issue_type = "other"
    if severity not in SEVERITY_ORDER:
        severity = Severity.medium.value
    if department not in VALID_DEPARTMENTS:
        department = "Public Safety"
    if not summary:
        summary = "Infrastructure issue reported by community member."
    if not visual_signature:
        visual_signature = "General infrastructure issue evidence."

    return {
        "issue_type": issue_type,
        "severity": severity,
        "department": department,
        "summary": summary,
        "visual_signature": visual_signature,
    }


def calculate_priority(report_count: int, severity: str) -> str:
    if report_count >= 5:
        return "critical"
    if report_count >= 3:
        return "high"
    if severity == Severity.critical.value:
        return "high"
    return "medium"


def max_severity(current: str, incoming: str) -> str:
    return current if SEVERITY_ORDER[current] >= SEVERITY_ORDER[incoming] else incoming


def normalize_cluster_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "cluster_id": row["id"],
        "issue_type": row["issue_type"],
        "summary": row.get("summary") or "",
        "severity": row["severity"],
        "priority": row["priority"],
        "department": row["department"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "report_count": row["report_count"],
        "status": row["status"],
        "latest_image_url": row.get("latest_image_url"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def normalize_report_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_id": row["id"],
        "cluster_id": row["cluster_id"],
        "image_url": row.get("image_url"),
        "description": row.get("description"),
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "issue_type": row["issue_type"],
        "severity": row["severity"],
        "department": row["department"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def normalize_status(value: str) -> str:
    valid = {item.value for item in IssueStatus}
    if value in valid:
        return value
    return IssueStatus.open.value

