"""Generic multi-format song ingestion package for Songcurator."""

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
    "doctor_status",
    "ingest_song",
    "reconcile_extractions",
    "slugify",
]
