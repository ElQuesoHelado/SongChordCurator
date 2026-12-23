"""Generic multi-format song ingestion package for Songcurator."""

from .bulk import (
    BulkReport,
    BulkSongOutcome,
    BulkSongPlan,
    discover_bulk_plans,
    ingest_bulk,
    render_bulk_report,
)
from .contract import (
    ExtractedDocument,
    ExtractionResult,
    IngestError,
    IngestIssue,
    IngestOptions,
    LineDraft,
    SectionDraft,
    SourceExtraction,
    SourceMeta,
    slugify,
)
from .pipeline import (
    IngestSummary,
    add_sources_to_song,
    classify_input,
    doctor_status,
    ingest_song,
)
from .reconcile import ReconciledDraft, reconcile_extractions

__all__ = [
    "BulkReport",
    "BulkSongOutcome",
    "BulkSongPlan",
    "ExtractedDocument",
    "ExtractionResult",
    "IngestError",
    "IngestIssue",
    "IngestOptions",
    "IngestSummary",
    "LineDraft",
    "ReconciledDraft",
    "SectionDraft",
    "SourceExtraction",
    "SourceMeta",
    "add_sources_to_song",
    "classify_input",
    "discover_bulk_plans",
    "doctor_status",
    "ingest_bulk",
    "ingest_song",
    "reconcile_extractions",
    "render_bulk_report",
    "slugify",
]
