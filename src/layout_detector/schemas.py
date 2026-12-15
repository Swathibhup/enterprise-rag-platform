from typing import List, Optional, Dict, Any
from pydantic import BaseModel


# ==========================================
# Bounding Box
# ==========================================

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


# ==========================================
# Generic Element
# ==========================================

class DocumentElement(BaseModel):
    element_id: str
    type: str
    bbox: BoundingBox
    text: Optional[str] = None
    confidence: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


# ==========================================
# Layout Page
# ==========================================

class PageLayout(BaseModel):
    page: int
    elements: List[DocumentElement]


# ==========================================
# Layout Detection Output
# ==========================================

class LayoutDetectionOutput(BaseModel):
    document_name: str
    total_pages: int
    pages: List[PageLayout]


# ==========================================
# Table Models
# ==========================================

class TableCell(BaseModel):
    row: int
    column: int
    text: str


class TableElement(BaseModel):
    table_id: str
    page: int
    bbox: BoundingBox
    table_type: str
    headers: List[str]
    rows: List[List[str]]
    confidence: Optional[float] = None


# ==========================================
# Figure Models
# ==========================================

class FigureElement(BaseModel):
    figure_id: str
    page: int
    bbox: BoundingBox
    image_path: str
    caption: Optional[str] = None
    confidence: Optional[float] = None


# ==========================================
# Chart Models
# ==========================================

class ChartElement(BaseModel):
    chart_id: str
    page: int
    bbox: BoundingBox
    chart_type: str
    confidence: Optional[float] = None


# ==========================================
# OCR Models
# ==========================================

class OCRTextBlock(BaseModel):
    block_id: str
    page: int
    bbox: BoundingBox
    text: str
    confidence: float


# ==========================================
# Semantic Models
# ==========================================

class SemanticElement(BaseModel):
    element_id: str
    page: int
    source_type: str
    original_text: str
    semantic_meaning: str


# ==========================================
# Chunk Models
# ==========================================

class SemanticChunk(BaseModel):
    chunk_id: str
    page: int
    chunk_type: str
    content: str
    metadata: Dict[str, Any]


# ==========================================
# Unified Document
# ==========================================

class UnifiedDocument(BaseModel):
    document_name: str

    layout_pages: List[PageLayout] = []

    tables: List[TableElement] = []

    figures: List[FigureElement] = []

    charts: List[ChartElement] = []

    semantic_chunks: List[SemanticChunk] = []


# ==========================================
# Page Classification
# ==========================================

class PageClassification(BaseModel):
    page: int
    page_type: List[str]


class PageClassificationOutput(BaseModel):
    document_name: str
    pages: List[PageClassification]