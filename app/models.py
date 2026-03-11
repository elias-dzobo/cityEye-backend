from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class IssueStatus(str, Enum):
    open = "Open"
    in_progress = "In Progress"
    resolved = "Resolved"


class LocationPayload(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class ReportCreatePayload(BaseModel):
    description: Optional[str] = None
    location: LocationPayload
    image_url: Optional[str] = None


class ClusterResponse(BaseModel):
    cluster_id: UUID
    issue_type: str
    summary: str
    severity: Severity
    priority: str
    department: str
    latitude: float
    longitude: float
    report_count: int
    status: IssueStatus
    latest_image_url: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ReportResponse(BaseModel):
    report_id: UUID
    cluster_id: UUID
    image_url: Optional[str] = None
    description: Optional[str] = None
    latitude: float
    longitude: float
    issue_type: str
    severity: Severity
    department: str
    status: IssueStatus
    created_at: datetime


class SubmitReportResponse(BaseModel):
    report: ReportResponse
    cluster: ClusterResponse
    duplicate: bool


class UpdateIssueStatusPayload(BaseModel):
    status: IssueStatus


class FeedResponse(BaseModel):
    issues: list[ClusterResponse]


class DepartmentIssuesResponse(BaseModel):
    department: str
    issues: list[ClusterResponse]


class DashboardStatsResponse(BaseModel):
    open_issues: int
    in_progress_issues: int
    resolved_issues: int
    critical_issues: int
    hotspots: int
    total_reports: int

