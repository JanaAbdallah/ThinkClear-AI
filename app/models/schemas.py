from pydantic import BaseModel
from typing import List, Optional, Dict

class TextProcessRequest(BaseModel):
    text: str

class TextProcessResponse(BaseModel):
    cleanText: str
    keywords: List[str]
    category: str
    subcategory: str
    theme: str
    icon: str
    insight: str

class CategorizeRequest(BaseModel):
    text: str

class CategorizeResponse(BaseModel):
    category: str
    subcategory: str
    confidence: float

class VisualizeRequest(BaseModel):
    text: str
    keywords: List[str]

class VisualizeResponse(BaseModel):
    nodes: List[Dict]
    edges: List[Dict]