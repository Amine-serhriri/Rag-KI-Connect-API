from pydantic import BaseModel, Field, field_validator
from enum import Enum
from datetime import datetime

class ModelName(str, Enum):
    QWEN_QWEN3_8_27B = "mistralai-mistral-small-4-119b-2603"

   

class QueryInput(BaseModel):
    question: str
    session_id: str | None = Field(default=None)
    model: ModelName = Field(default=ModelName.QWEN_QWEN3_8_27B)
    

 

class QueryResponse(BaseModel):
    answer: str
    session_id: str
    model: ModelName

class DocumentInfo(BaseModel):
    id: int
    filename: str
    upload_timestamp: datetime

class DeleteFileRequest(BaseModel):
    file_id: int
