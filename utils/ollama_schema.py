from typing import Literal
from pydantic import BaseModel, Field

class ImageDescription(BaseModel):
    Analysis: str  # Analysis of the image
    Rule: str      # The distinguishing rule derived from the analysis
    TestImage: str = Field(alias="Test Image")  # Test image details with alias
    Conclusion: Literal['cat_1', 'cat_0']  # Binary classification conclusion

    class Config:
        populate_by_name = True
    
class WinogroundDescription(BaseModel):
    analysis: str  # Analysis of the image
    category: Literal['cat_1', 'cat_0']  # Binary classification conclusion